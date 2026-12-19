"""Low-RAM continuation of the Overnight CHG Suite (Suite B CHAOS, B3 Cross-Modality, B4 Joint, Suite C GUIDER, + 3-seed Full-200 confirmation).

Loads already-completed Suite A and Suite B [ISIC] from outputs/overnight_chg_suite/results.json
and runs without caching frozen embeddings (uses < 4 GB RAM).
"""

import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tools.run_overnight_chg_suite import (
    build_model,
    evaluate_guider_rules,
    evaluate_model,
    load_samples_fast,
    paired_bootstrap_ci,
    reset_all_gates,
    save_json,
    train_chg_config,
)


def state_from_gate_values(gate_values_dict):
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in gate_values_dict.items()}


def flatten_200(state_dict):
    vecs, names = [], []
    enc = state_dict["image_encoder.encoder_head_gates"].detach().cpu().numpy()
    for l in range(enc.shape[0]):
        for h in range(enc.shape[1]):
            vecs.append(float(enc[l, h]))
            names.append(f"enc.L{l}.H{h}")
    for k in sorted(state_dict.keys()):
        if "head_gates" in k and "encoder" not in k:
            arr = state_dict[k].detach().cpu().numpy().reshape(-1)
            short = k.replace("mask_decoder.transformer.", "dec.").replace(".head_gates", "")
            for h, val in enumerate(arr):
                vecs.append(float(val))
                names.append(f"{short}.H{h}")
    return np.array(vecs, dtype=np.float64), names


def main():
    t_start = time.time()
    device = "cuda:0"
    torch.set_num_threads(4)
    out_dir = REPO / "outputs" / "overnight_chg_suite"
    results_path = out_dir / "results.json"
    report = json.loads(results_path.read_text(encoding="utf-8"))

    pretrain_path = REPO.parent / "SegMoTE-assets" / "checkpoints" / "segmote.pth"
    isic_train_manifest = REPO / "outputs" / "chg_isic_expanded" / "data" / "ISIC_combined" / "dataset.json"
    isic_test_manifest = REPO.parent / "SegMoTE-assets" / "dataset" / "ISIC2016" / "dataset.json"
    chaos_manifest = REPO / "outputs" / "datasets" / "CHAOS_MRI_liver" / "dataset.json"

    print("Loading SegMoTE model...", flush=True)
    model = build_model(pretrain_path, device)

    print("Loading ISIC and CHAOS MRI datasets (low-RAM mode, no embedding cache)...", flush=True)
    isic_comb = json.loads(isic_train_manifest.read_text(encoding="utf-8"))
    isic_test_j = json.loads(isic_test_manifest.read_text(encoding="utf-8"))
    chaos_j = json.loads(chaos_manifest.read_text(encoding="utf-8"))

    chaos_val_cases = set(report["meta"]["chaos_val_cases"])
    chaos_tr_entries = [e for e in chaos_j["training"] if e["case"] not in chaos_val_cases]
    chaos_va_entries = [e for e in chaos_j["training"] if e["case"] in chaos_val_cases]
    chaos_te_entries = chaos_j["validation"]

    isic_train = load_samples_fast(isic_comb["training"], isic_train_manifest.parent, keep_ori_label=False)
    isic_val = load_samples_fast(isic_comb["validation"], isic_train_manifest.parent, keep_ori_label=True)
    isic_test = load_samples_fast(isic_test_j["test"], isic_test_manifest.parent, keep_ori_label=True)

    chaos_train = load_samples_fast(chaos_tr_entries, chaos_manifest.parent, keep_ori_label=False)
    chaos_val = load_samples_fast(chaos_va_entries, chaos_manifest.parent, keep_ori_label=True)
    chaos_test = load_samples_fast(chaos_te_entries, chaos_manifest.parent, keep_ori_label=True)

    # Recompute baseline per-image dice & guider caches quickly (no embeddings stored!)
    print("\nCollecting baseline per-image Dice & GUIDER caches...", flush=True)
    reset_all_gates(model)
    base_per_img = {}
    base_gcache = {}
    for mod_name, va_s, te_s in (("ISIC", isic_val, isic_test), ("CHAOS_MRI", chaos_val, chaos_test)):
        base_per_img[mod_name] = {}
        for ptype in ("gt_bbox", "noisy_bbox", "point_1"):
            ev, gcache = evaluate_model(
                model, te_s, device, prompt_type=ptype, use_cached_emb=False,
                collect_guider=(ptype == "gt_bbox"), batch_size=8,
            )
            base_per_img[mod_name][ptype] = ev["per_image_dice"]
            if ptype == "gt_bbox":
                _, vgc = evaluate_model(
                    model, va_s, device, prompt_type="gt_bbox", use_cached_emb=False,
                    collect_guider=True, batch_size=8,
                )
                base_gcache[mod_name] = (vgc, gcache)
            print(f"  [BASE] {mod_name:9s} {ptype:10s}: Dice={ev['dice']:.6f} IoU={ev['iou']:.6f}", flush=True)

    def _eval_full_all_prompts(mod_name, te_s, soft_temp=None):
        res = {}
        for ptype in ("gt_bbox", "noisy_bbox", "point_1"):
            ev, _ = evaluate_model(
                model, te_s, device, prompt_type=ptype, use_cached_emb=False,
                soft_routing_temp=soft_temp, batch_size=8,
            )
            ci = paired_bootstrap_ci(ev["per_image_dice"], base_per_img[mod_name][ptype])
            res[ptype] = {"dice": ev["dice"], "iou": ev["iou"], "vs_base": ci}
        return res

    saved_ckpts = {}
    mod_static_200_states = {
        "ISIC": state_from_gate_values(report["suite_b_full_model_200"]["ISIC"]["full200_static"]["train"]["gate_values"])
    }
    saved_ckpts["suiteB_ISIC_full200_static"] = mod_static_200_states["ISIC"]

    # =========================================================================
    # B2: Suite B on CHAOS_MRI
    # =========================================================================
    print("\n=== B2: Suite B on CHAOS_MRI (ViT Encoder 144 + Decoder 56 = 200 Heads) ===", flush=True)
    report["suite_b_full_model_200"]["CHAOS_MRI"] = {}

    t0 = time.time()
    fit_enc = train_chg_config(
        model, chaos_train, chaos_val, device,
        encoder_gates=True, encoder_dynamic=False,
        decoder_scope=None, soft_routing_temp=0.05,
        lr_encoder=0.005, epochs=5, batch_size=4, max_steps_per_epoch=120, seed=42,
    )
    saved_ckpts["suiteB_CHAOS_MRI_enc144"] = fit_enc.pop("state_dict")
    ev_enc_h = _eval_full_all_prompts("CHAOS_MRI", chaos_test, soft_temp=None)
    ev_enc_s = _eval_full_all_prompts("CHAOS_MRI", chaos_test, soft_temp=0.05)
    report["suite_b_full_model_200"]["CHAOS_MRI"]["enc144_static"] = {
        "train": fit_enc, "test_hard": ev_enc_h, "test_soft": ev_enc_s,
    }
    print(
        f"  enc144_static   ({time.time()-t0:5.1f}s) | "
        f"gt={ev_enc_h['gt_bbox']['dice']:.4f} ({ev_enc_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
        f"noisy={ev_enc_h['noisy_bbox']['dice']:.4f} ({ev_enc_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) "
        f"pt1={ev_enc_h['point_1']['dice']:.4f} ({ev_enc_h['point_1']['vs_base']['delta_pp']:+.2f}pp)",
        flush=True,
    )

    t0 = time.time()
    fit_200 = train_chg_config(
        model, chaos_train, chaos_val, device,
        encoder_gates=True, encoder_dynamic=False,
        decoder_scope="decoder_all_56", decoder_dynamic=False,
        soft_routing_temp=0.05,
        lr_encoder=0.005, lr_decoder=0.008, epochs=6, batch_size=4, max_steps_per_epoch=120, seed=42,
    )
    st_chaos_200 = fit_200.pop("state_dict")
    mod_static_200_states["CHAOS_MRI"] = st_chaos_200
    saved_ckpts["suiteB_CHAOS_MRI_full200_static"] = st_chaos_200
    ev_200_h = _eval_full_all_prompts("CHAOS_MRI", chaos_test, soft_temp=None)
    ev_200_s = _eval_full_all_prompts("CHAOS_MRI", chaos_test, soft_temp=0.05)
    report["suite_b_full_model_200"]["CHAOS_MRI"]["full200_static"] = {
        "train": fit_200, "test_hard": ev_200_h, "test_soft": ev_200_s,
    }
    print(
        f"  full200_static  ({time.time()-t0:5.1f}s) | "
        f"gt={ev_200_h['gt_bbox']['dice']:.4f} ({ev_200_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp, "
        f"CI [{ev_200_h['gt_bbox']['vs_base']['ci95_pp'][0]:+.2f}, {ev_200_h['gt_bbox']['vs_base']['ci95_pp'][1]:+.2f}]) "
        f"soft={ev_200_s['gt_bbox']['dice']:.4f} ({ev_200_s['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
        f"noisy={ev_200_h['noisy_bbox']['dice']:.4f} ({ev_200_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
        f"pt1={ev_200_h['point_1']['dice']:.4f} ({ev_200_h['point_1']['vs_base']['delta_pp']:+.2f}pp)",
        flush=True,
    )

    for branch_name, reg_val in (("G+", 0.02), ("G-", -0.02)):
        fit_c = train_chg_config(
            model, chaos_train, chaos_val, device,
            encoder_gates=True, encoder_dynamic=False,
            decoder_scope="decoder_all_56", decoder_dynamic=False,
            soft_routing_temp=0.05, regularization=reg_val,
            lr_encoder=0.005, lr_decoder=0.008, epochs=4, batch_size=4, max_steps_per_epoch=100, seed=42,
        )
        saved_ckpts[f"suiteB_CHAOS_MRI_causal_{branch_name}"] = fit_c.pop("state_dict")
        ev_c = _eval_full_all_prompts("CHAOS_MRI", chaos_test, soft_temp=None)
        report["suite_b_full_model_200"]["CHAOS_MRI"][f"causal_{branch_name}"] = {
            "train": fit_c, "test_hard": ev_c,
        }
        print(
            f"  causal_{branch_name:2s}       | val={fit_c['best_val_dice']:.4f} "
            f"gt={ev_c['gt_bbox']['dice']:.4f} ({ev_c['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
            f"gate_mean={fit_c['history'][fit_c['best_epoch']-1]['gate_mean']:.3f}",
            flush=True,
        )

    t0 = time.time()
    fit_dyn = train_chg_config(
        model, chaos_train, chaos_val, device,
        encoder_gates=True, encoder_dynamic=True,
        decoder_scope="decoder_all_56", decoder_dynamic=True,
        soft_routing_temp=0.05,
        lr_encoder=0.004, lr_decoder=0.006, lr_gen=0.001,
        epochs=6, batch_size=4, max_steps_per_epoch=120, seed=42,
        init_state=st_chaos_200, prompt_mix=True,
    )
    saved_ckpts["suiteB_CHAOS_MRI_full200_dynamic"] = fit_dyn.pop("state_dict")
    ev_dyn_h = _eval_full_all_prompts("CHAOS_MRI", chaos_test, soft_temp=None)
    ev_dyn_s = _eval_full_all_prompts("CHAOS_MRI", chaos_test, soft_temp=0.05)
    report["suite_b_full_model_200"]["CHAOS_MRI"]["full200_dynamic"] = {
        "train": fit_dyn, "test_hard": ev_dyn_h, "test_soft": ev_dyn_s,
    }
    print(
        f"  full200_dynamic ({time.time()-t0:5.1f}s) | "
        f"gt={ev_dyn_h['gt_bbox']['dice']:.4f} ({ev_dyn_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
        f"soft={ev_dyn_s['gt_bbox']['dice']:.4f} ({ev_dyn_s['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
        f"noisy={ev_dyn_h['noisy_bbox']['dice']:.4f} ({ev_dyn_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
        f"pt1={ev_dyn_h['point_1']['dice']:.4f} ({ev_dyn_h['point_1']['vs_base']['delta_pp']:+.2f}pp)",
        flush=True,
    )
    save_json(results_path, report)
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # B3: Cross-Modality Conflict Test & Head Correlation Analysis
    # =========================================================================
    print("\n=== B3: Cross-Modality Conflict Test (ISIC <-> CHAOS MRI) ===", flush=True)
    cross_res = {}
    reset_all_gates(model)
    model.image_encoder.enable_head_gates(dynamic=False)
    model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_56", dynamic=False)

    for src_mod, tgt_mod, tgt_s in (
        ("ISIC", "CHAOS_MRI", chaos_test),
        ("CHAOS_MRI", "ISIC", isic_test),
    ):
        model.load_state_dict(mod_static_200_states[src_mod], strict=False)
        ev_cross = _eval_full_all_prompts(tgt_mod, tgt_s, soft_temp=None)
        cross_res[f"{src_mod}_to_{tgt_mod}"] = ev_cross
        print(
            f"  Transfer {src_mod:9s} -> {tgt_mod:9s} | "
            f"gt={ev_cross['gt_bbox']['dice']:.4f} ({ev_cross['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
            f"noisy={ev_cross['noisy_bbox']['dice']:.4f} ({ev_cross['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
            f"pt1={ev_cross['point_1']['dice']:.4f} ({ev_cross['point_1']['vs_base']['delta_pp']:+.2f}pp)",
            flush=True,
        )

    v_isic, h_names = flatten_200(mod_static_200_states["ISIC"])
    v_chaos, _ = flatten_200(mod_static_200_states["CHAOS_MRI"])
    corr_all = float(np.corrcoef(v_isic, v_chaos)[0, 1])
    corr_enc = float(np.corrcoef(v_isic[:144], v_chaos[:144])[0, 1])
    corr_dec = float(np.corrcoef(v_isic[144:], v_chaos[144:])[0, 1])
    diffs = np.abs(v_isic - v_chaos)
    top_idx = np.argsort(diffs)[::-1][:15]
    top_conflicts = [
        {"head": h_names[i], "isic_gate": round(float(v_isic[i]), 3), "chaos_gate": round(float(v_chaos[i]), 3),
         "abs_diff": round(float(diffs[i]), 3)}
        for i in top_idx
    ]
    cross_res["head_profile_comparison"] = {
        "pearson_r_all_200": corr_all,
        "pearson_r_enc_144": corr_enc,
        "pearson_r_dec_56": corr_dec,
        "isic_mean_gate": float(v_isic.mean()),
        "chaos_mean_gate": float(v_chaos.mean()),
        "top_conflicting_heads": top_conflicts,
    }
    report["suite_b_full_model_200"]["cross_modality_conflict"] = cross_res
    print(f"  200-head correlation ISIC vs CHAOS: all={corr_all:.3f}, enc144={corr_enc:.3f}, dec56={corr_dec:.3f}", flush=True)
    save_json(results_path, report)

    # =========================================================================
    # B4: Unified Multimodal Joint CHG (Static 200 vs Dynamic 200)
    # =========================================================================
    print("\n=== B4: Unified Multimodal Joint CHG (ISIC + CHAOS MRI) ===", flush=True)
    joint_train = list(isic_train) + list(chaos_train) * 3
    joint_val = list(isic_val) + list(chaos_val)
    joint_res = {}

    for mode_name, is_dyn in (("joint_static_200", False), ("joint_dynamic_200", True)):
        t0 = time.time()
        fit_j = train_chg_config(
            model, joint_train, joint_val, device,
            encoder_gates=True, encoder_dynamic=is_dyn,
            decoder_scope="decoder_all_56", decoder_dynamic=is_dyn,
            soft_routing_temp=0.05,
            lr_encoder=0.004, lr_decoder=0.006, lr_gen=0.001,
            epochs=6, batch_size=4, max_steps_per_epoch=160, seed=42,
            prompt_mix=True,
        )
        saved_ckpts[f"suiteB_{mode_name}"] = fit_j.pop("state_dict")
        ev_isic_h = _eval_full_all_prompts("ISIC", isic_test, soft_temp=None)
        ev_isic_s = _eval_full_all_prompts("ISIC", isic_test, soft_temp=0.05)
        ev_chaos_h = _eval_full_all_prompts("CHAOS_MRI", chaos_test, soft_temp=None)
        ev_chaos_s = _eval_full_all_prompts("CHAOS_MRI", chaos_test, soft_temp=0.05)
        joint_res[mode_name] = {
            "train": fit_j,
            "ISIC_hard": ev_isic_h, "ISIC_soft": ev_isic_s,
            "CHAOS_MRI_hard": ev_chaos_h, "CHAOS_MRI_soft": ev_chaos_s,
        }
        print(
            f"  {mode_name:18s} ({time.time()-t0:5.1f}s, params={fit_j['num_total_params']}) | "
            f"ISIC gt={ev_isic_h['gt_bbox']['dice']:.4f} ({ev_isic_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
            f"noisy={ev_isic_h['noisy_bbox']['dice']:.4f} ({ev_isic_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) "
            f"pt1={ev_isic_h['point_1']['dice']:.4f} ({ev_isic_h['point_1']['vs_base']['delta_pp']:+.2f}pp) | "
            f"CHAOS gt={ev_chaos_h['gt_bbox']['dice']:.4f} ({ev_chaos_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
            f"noisy={ev_chaos_h['noisy_bbox']['dice']:.4f} ({ev_chaos_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) "
            f"pt1={ev_chaos_h['point_1']['dice']:.4f} ({ev_chaos_h['point_1']['vs_base']['delta_pp']:+.2f}pp)",
            flush=True,
        )
    report["suite_b_full_model_200"]["unified_multimodal_joint"] = joint_res
    save_json(results_path, report)
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # B5: 3-Seed Reproducibility Confirmation for ISIC Full-200 Static CHG
    # =========================================================================
    print("\n=== B5: 3-Seed Reproducibility Check for ISIC Full-200 Static CHG ===", flush=True)
    seed_confirm = {
        "seed42": {
            "hard": report["suite_b_full_model_200"]["ISIC"]["full200_static"]["test_hard"]["gt_bbox"],
            "soft": report["suite_b_full_model_200"]["ISIC"]["full200_static"]["test_soft"]["gt_bbox"],
        }
    }
    for s in (7, 123):
        t0 = time.time()
        fit_s = train_chg_config(
            model, isic_train, isic_val, device,
            encoder_gates=True, encoder_dynamic=False,
            decoder_scope="decoder_all_56", decoder_dynamic=False,
            soft_routing_temp=0.05,
            lr_encoder=0.005, lr_decoder=0.008, epochs=6, batch_size=4, max_steps_per_epoch=120, seed=s,
        )
        saved_ckpts[f"suiteB_ISIC_full200_static_seed{s}"] = fit_s.pop("state_dict")
        ev_h = _eval_full_all_prompts("ISIC", isic_test, soft_temp=None)
        ev_s = _eval_full_all_prompts("ISIC", isic_test, soft_temp=0.05)
        seed_confirm[f"seed{s}"] = {"hard": ev_h["gt_bbox"], "soft": ev_s["gt_bbox"]}
        print(
            f"  ISIC full200 seed={s:3d} ({time.time()-t0:5.1f}s) | "
            f"hard={ev_h['gt_bbox']['dice']:.4f} ({ev_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp, "
            f"CI [{ev_h['gt_bbox']['vs_base']['ci95_pp'][0]:+.2f}, {ev_h['gt_bbox']['vs_base']['ci95_pp'][1]:+.2f}]) | "
            f"soft={ev_s['gt_bbox']['dice']:.4f} ({ev_s['gt_bbox']['vs_base']['delta_pp']:+.2f}pp)",
            flush=True,
        )
    hard_vals = [seed_confirm[f"seed{s}"]["hard"]["dice"] for s in (42, 7, 123)]
    soft_vals = [seed_confirm[f"seed{s}"]["soft"]["dice"] for s in (42, 7, 123)]
    seed_confirm["mean_hard_dice"] = float(np.mean(hard_vals))
    seed_confirm["std_hard_dice"] = float(np.std(hard_vals))
    seed_confirm["mean_soft_dice"] = float(np.mean(soft_vals))
    seed_confirm["std_soft_dice"] = float(np.std(soft_vals))
    report["suite_b_full_model_200"]["isic_full200_3seed_confirmation"] = seed_confirm
    print(
        f"  >> 3-SEED ISIC FULL-200: hard={seed_confirm['mean_hard_dice']:.4f}±{seed_confirm['std_hard_dice']:.4f} | "
        f"soft={seed_confirm['mean_soft_dice']:.4f}±{seed_confirm['std_soft_dice']:.4f}",
        flush=True,
    )
    save_json(results_path, report)

    # =========================================================================
    # SUITE C: CHG x GUIDER Synergy & Calibration / Failure Detection AUROC
    # =========================================================================
    print("\n=== SUITE C: CHG x GUIDER Synergy & Reliability Metrics ===", flush=True)
    for mod_name, va_s, te_s in (("ISIC", isic_val, isic_test), ("CHAOS_MRI", chaos_val, chaos_test)):
        report["suite_c_guider_synergy"][mod_name] = {}
        val_gc, test_gc = base_gcache[mod_name]
        base_g = evaluate_guider_rules(val_gc, test_gc)
        report["suite_c_guider_synergy"][mod_name]["baseline"] = base_g
        print(
            f"  [SYNERGY] {mod_name:9s} BASELINE        | hard={base_g['hard_router']['dice']:.4f} "
            f"dir_raw={base_g['dirichlet_raw']['dice']:.4f} "
            f"dir_cal={base_g['dirichlet_calibrated']['dice']:.4f} "
            f"unc_fb={base_g['uncertainty_gated_fallback']['dice']:.4f} "
            f"(AUROC={base_g['hard_router']['failure_auroc']:.3f}, ECE={base_g['dirichlet_raw']['ece']:.4f})",
            flush=True,
        )

        # Full-200 static CHG + GUIDER
        reset_all_gates(model)
        model.image_encoder.enable_head_gates(dynamic=False)
        model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_56", dynamic=False)
        model.load_state_dict(mod_static_200_states[mod_name], strict=False)
        _, vgc200 = evaluate_model(model, va_s, device, prompt_type="gt_bbox", use_cached_emb=False, collect_guider=True)
        _, tgc200 = evaluate_model(model, te_s, device, prompt_type="gt_bbox", use_cached_emb=False, collect_guider=True)
        g200 = evaluate_guider_rules(vgc200, tgc200)
        report["suite_c_guider_synergy"][mod_name]["full200_static"] = g200
        print(
            f"  [SYNERGY] {mod_name:9s} FULL200_STATIC  | hard={g200['hard_router']['dice']:.4f} "
            f"dir_raw={g200['dirichlet_raw']['dice']:.4f} "
            f"dir_cal={g200['dirichlet_calibrated']['dice']:.4f} "
            f"unc_fb={g200['uncertainty_gated_fallback']['dice']:.4f} "
            f"(AUROC={g200['hard_router']['failure_auroc']:.3f}, ECE={g200['dirichlet_raw']['ece']:.4f})",
            flush=True,
        )

        # Joint-dynamic-200 CHG + GUIDER
        reset_all_gates(model)
        model.image_encoder.enable_head_gates(dynamic=True)
        model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_56", dynamic=True)
        model.load_state_dict(saved_ckpts["suiteB_joint_dynamic_200"], strict=False)
        _, vgcjd = evaluate_model(model, va_s, device, prompt_type="gt_bbox", use_cached_emb=False, collect_guider=True)
        _, tgcjd = evaluate_model(model, te_s, device, prompt_type="gt_bbox", use_cached_emb=False, collect_guider=True)
        gjd = evaluate_guider_rules(vgcjd, tgcjd)
        report["suite_c_guider_synergy"][mod_name]["joint_dynamic_200"] = gjd
        print(
            f"  [SYNERGY] {mod_name:9s} JOINT_DYN_200   | hard={gjd['hard_router']['dice']:.4f} "
            f"dir_raw={gjd['dirichlet_raw']['dice']:.4f} "
            f"dir_cal={gjd['dirichlet_calibrated']['dice']:.4f} "
            f"unc_fb={gjd['uncertainty_gated_fallback']['dice']:.4f} "
            f"(AUROC={gjd['hard_router']['failure_auroc']:.3f}, ECE={gjd['dirichlet_raw']['ece']:.4f})",
            flush=True,
        )

    save_json(results_path, report)
    torch.save(saved_ckpts, out_dir / "checkpoints_part2.pth")
    print(f"\nPART 2 COMPLETED in {(time.time() - t_start)/60:.1f} min! Saved to {results_path}", flush=True)


if __name__ == "__main__":
    main()
