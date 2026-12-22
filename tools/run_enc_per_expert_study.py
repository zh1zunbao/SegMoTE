"""Controlled Study: ViT-144 Encoder Gating + Per-Expert Decoder Gating & ModalityCHGBank-PE272.

Tests the hypothesis:
  "Encoder按模态分工 (ViT-144) + Decoder按专家分工 (Per-Expert 4x8)"
in a strictly apples-to-apples comparison against existing Full-200 (enc144 + dec_all_56)
and ModalityCHGBank-200 in outputs/multimodal_5mod_study/results.json.

Stages:
  --stage single --modality <MOD>   : Run Part A for one modality (resumable per model)
  --stage bank_and_analysis         : Run Part B (ModalityCHGBank-PE272), Part C (Expert Specialization),
                                      and Part D (Comparison Table vs Full-200 & Bank-200)
  --stage all                       : Run Part A for all 5 modalities, then Parts B, C, D
"""

import argparse
import faulthandler
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chg_bank import ModalityCHGBank
from tools.run_5modality_chg_study import (
    MODALITIES,
    eval_all_prompts,
    evaluate_bank_on_split,
    load_modality_splits,
)
from tools.run_overnight_chg_suite import (
    build_model,
    evaluate_guider_rules,
    evaluate_model,
    make_prompt_dict,
    normalize_batch,
    paired_bootstrap_ci,
    per_image_dice_loss,
    reset_all_gates,
    save_json,
    train_chg_config,
)

OUT_DIR = REPO / "outputs" / "enc_per_expert_study"
SINGLE_DIR = OUT_DIR / "single"
EXISTING_5MOD_JSON = REPO / "outputs" / "multimodal_5mod_study" / "results.json"

PROMPTS = ("gt_bbox", "noisy_bbox", "point_1")

DEC_PE128_SPECS = (
    ("dec.L0.self", False),
    ("dec.L0.t2i", True),
    ("dec.L0.i2t", False),
    ("dec.L1.self", False),
    ("dec.L1.t2i", True),
    ("dec.L1.i2t", False),
    ("dec.final.t2i", True),
)

DEC_PE96_SPECS = (
    ("dec.L0.t2i", True),
    ("dec.L1.t2i", True),
    ("dec.final.t2i", True),
)


def canonical_vector_from_model(model, dec_scope: str) -> tuple[np.ndarray, list[str]]:
    """Extract canonical gate vector in exact hook order: 144 encoder + decoder gates."""
    vecs, names = [], []
    enc = model.image_encoder.encoder_head_gates.detach().cpu().numpy()  # [12, 12]
    for l in range(enc.shape[0]):
        for h in range(enc.shape[1]):
            vecs.append(float(enc[l, h]))
            names.append(f"enc.L{l}.H{h}")

    specs = DEC_PE128_SPECS if dec_scope == "decoder_all_pe_128" else DEC_PE96_SPECS
    mods = model.mask_decoder.transformer._gated_attention_modules
    assert len(mods) == len(specs), f"Expected {len(specs)} decoder modules, got {len(mods)}"
    for (prefix, is_pe), mod in zip(specs, mods):
        arr = mod.head_gates.detach().cpu().numpy()
        if is_pe:
            assert arr.shape == (4, 8), f"{prefix} expected (4, 8), got {arr.shape}"
            for e in range(4):
                for h in range(8):
                    vecs.append(float(arr[e, h]))
                    names.append(f"{prefix}.E{e}.H{h}")
        else:
            assert arr.shape == (8,), f"{prefix} expected (8,), got {arr.shape}"
            for h in range(8):
                vecs.append(float(arr[h]))
                names.append(f"{prefix}.H{h}")
    return np.array(vecs, dtype=np.float32), names


def load_272_vector_into_model(model, vec_272: np.ndarray):
    reset_all_gates(model)
    model.image_encoder.enable_head_gates(dynamic=False)
    model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_pe_128", dynamic=False)
    t = torch.tensor(vec_272, dtype=torch.float32, device=model.device)
    with torch.no_grad():
        model.image_encoder.encoder_head_gates.copy_(t[:144].view(12, 12))
        offset = 144
        for mod in model.mask_decoder.transformer._gated_attention_modules:
            n = mod.head_gates.numel()
            mod.head_gates.copy_(t[offset:offset + n].view_as(mod.head_gates))
            offset += n
        assert offset == 272, f"Expected offset 272, got {offset}"


def extract_pe_layers_from_272(vec_272: np.ndarray) -> dict[str, np.ndarray]:
    """Slice L0.t2i, L1.t2i, final.t2i (each [4, 8]) from canonical 272-dim vector."""
    v = np.asarray(vec_272, dtype=np.float64)
    assert v.shape == (272,), f"Expected 272, got {v.shape}"
    return {
        "L0.t2i": v[152:184].reshape(4, 8),
        "L1.t2i": v[200:232].reshape(4, 8),
        "final.t2i": v[240:272].reshape(4, 8),
    }


def extract_pe_layers_from_240(vec_240: np.ndarray) -> dict[str, np.ndarray]:
    """Slice L0.t2i, L1.t2i, final.t2i (each [4, 8]) from canonical 240-dim vector."""
    v = np.asarray(vec_240, dtype=np.float64)
    assert v.shape == (240,), f"Expected 240, got {v.shape}"
    return {
        "L0.t2i": v[144:176].reshape(4, 8),
        "L1.t2i": v[176:208].reshape(4, 8),
        "final.t2i": v[208:240].reshape(4, 8),
    }


def analyze_expert_specialization(pe_vecs_by_mod: dict[str, dict[str, np.ndarray]]) -> dict:
    """Compute pairwise L1, max divergence, pairwise Pearson r, and top diverging heads."""
    per_mod = {}
    layers = ("L0.t2i", "L1.t2i", "final.t2i")
    global_head_ranges = {f"{ly}.H{h}": [] for ly in layers for h in range(8)}
    global_head_stds = {f"{ly}.H{h}": [] for ly in layers for h in range(8)}
    layer_agg = {ly: {"l1": [], "max_div": [], "pearson": []} for ly in layers}

    for mod, layer_dict in pe_vecs_by_mod.items():
        mod_entry = {"layers": {}, "top_diverging_heads": []}
        all_heads = []
        for ly in layers:
            mat = layer_dict[ly]  # [4, 8]
            pair_l1 = []
            pair_corr = []
            max_div = -1.0
            max_div_info = None
            for i in range(4):
                for j in range(i + 1, 4):
                    diffs = np.abs(mat[i] - mat[j])
                    pair_l1.append(float(diffs.mean()))
                    h_max = int(np.argmax(diffs))
                    if float(diffs[h_max]) > max_div:
                        max_div = float(diffs[h_max])
                        max_div_info = {
                            "head": f"{ly}.H{h_max}",
                            "experts": [f"E{i}", f"E{j}"],
                            "values": [round(float(mat[i, h_max]), 4), round(float(mat[j, h_max]), 4)],
                        }
                    s_i = float(np.std(mat[i]))
                    s_j = float(np.std(mat[j]))
                    if s_i > 1e-12 and s_j > 1e-12:
                        r = float(np.corrcoef(mat[i], mat[j])[0, 1])
                        pair_corr.append(r)

            mean_l1 = float(np.mean(pair_l1))
            mean_r = float(np.mean(pair_corr)) if pair_corr else None
            min_r = float(np.min(pair_corr)) if pair_corr else None
            max_r = float(np.max(pair_corr)) if pair_corr else None
            expert_means = [round(float(mat[e].mean()), 4) for e in range(4)]

            mod_entry["layers"][ly] = {
                "mean_pairwise_l1": mean_l1,
                "max_divergence": max_div,
                "max_divergence_detail": max_div_info,
                "mean_pairwise_pearson_r": mean_r,
                "min_pairwise_pearson_r": min_r,
                "max_pairwise_pearson_r": max_r,
                "valid_corr_pairs": len(pair_corr),
                "expert_mean_gates": expert_means,
                "matrix_4x8": np.round(mat, 4).tolist(),
            }
            layer_agg[ly]["l1"].append(mean_l1)
            layer_agg[ly]["max_div"].append(max_div)
            if mean_r is not None:
                layer_agg[ly]["pearson"].append(mean_r)

            for h in range(8):
                vals = mat[:, h]
                rng_h = float(vals.max() - vals.min())
                std_h = float(vals.std())
                key = f"{ly}.H{h}"
                global_head_ranges[key].append(rng_h)
                global_head_stds[key].append(std_h)
                all_heads.append({
                    "head": key,
                    "range": round(rng_h, 4),
                    "std": round(std_h, 4),
                    "experts_E0_E3": [round(float(x), 4) for x in vals],
                })

        all_heads.sort(key=lambda x: x["range"], reverse=True)
        mod_entry["top_diverging_heads"] = all_heads[:8]
        per_mod[mod] = mod_entry

    summary_layers = {}
    for ly in layers:
        summary_layers[ly] = {
            "mean_across_5mod_pairwise_l1": float(np.mean(layer_agg[ly]["l1"])),
            "mean_across_5mod_max_div": float(np.mean(layer_agg[ly]["max_div"])),
            "max_across_5mod_max_div": float(np.max(layer_agg[ly]["max_div"])),
            "mean_across_5mod_pearson_r": float(np.mean(layer_agg[ly]["pearson"])) if layer_agg[ly]["pearson"] else None,
        }

    global_top = sorted(
        [
            {
                "head": k,
                "mean_range_5mod": round(float(np.mean(v)), 4),
                "max_range_5mod": round(float(np.max(v)), 4),
                "mean_std_5mod": round(float(np.mean(global_head_stds[k])), 4),
                "per_mod_range": {m: round(float(v[i]), 4) for i, m in enumerate(pe_vecs_by_mod.keys())},
            }
            for k, v in global_head_ranges.items()
        ],
        key=lambda x: x["mean_range_5mod"],
        reverse=True,
    )

    return {
        "per_modality": per_mod,
        "macro_5mod_by_layer": summary_layers,
        "global_top_diverging_heads": global_top[:10],
    }


def build_comparison_table(existing_5mod: dict, part_a: dict, part_b: dict) -> dict:
    """Build apples-to-apples comparison vs existing Baseline, Full-200, and ModalityCHGBank-200."""
    comp = {"per_modality": {}, "macro_5mod_mean": {}}

    methods = (
        "baseline",
        "full200_static_hard",
        "full200_static_soft",
        "enc144_dec_pe96_hard",
        "enc144_dec_pe96_soft",
        "enc144_dec_all_pe128_hard",
        "enc144_dec_all_pe128_soft",
        "chg_bank_200_routed_hard",
        "chg_bank_200_routed_soft",
        "chg_bank_pe272_routed_hard",
        "chg_bank_pe272_routed_soft",
    )

    for m in MODALITIES:
        ex_s = existing_5mod["single_modality_summary"][m]
        ex_b = existing_5mod["unified_multimodal"]["chg_bank_routed"]["test"][m]
        pa = part_a[m]
        pb = part_b["test"][m]

        comp["per_modality"][m] = {}
        for ptype in PROMPTS:
            base_d = float(pa["baselines"][ptype]["dice"])
            f200_h = float(ex_s["full200_static_hard"][ptype]["dice"])
            f200_s = float(ex_s["full200_static_soft"][ptype]["dice"])
            b200_h = float(ex_b[ptype]["hard_dice"])
            b200_s = float(ex_b[ptype]["soft_dice"])

            row = {
                "baseline": {"dice": base_d, "delta_vs_base_pp": 0.0},
                "full200_static_hard": {
                    "dice": f200_h,
                    "delta_vs_base_pp": float(ex_s["full200_static_hard"][ptype]["vs_base"]["delta_pp"]),
                    "ci95_pp": ex_s["full200_static_hard"][ptype]["vs_base"]["ci95_pp"],
                },
                "full200_static_soft": {
                    "dice": f200_s,
                    "delta_vs_base_pp": float(ex_s["full200_static_soft"][ptype]["vs_base"]["delta_pp"]),
                    "ci95_pp": ex_s["full200_static_soft"][ptype]["vs_base"]["ci95_pp"],
                },
                "enc144_dec_pe96_hard": {
                    "dice": float(pa["enc144_dec_pe96"]["test_hard"][ptype]["dice"]),
                    "delta_vs_base_pp": float(pa["enc144_dec_pe96"]["test_hard"][ptype]["vs_base"]["delta_pp"]),
                    "ci95_pp": pa["enc144_dec_pe96"]["test_hard"][ptype]["vs_base"]["ci95_pp"],
                    "delta_vs_full200_pp": (float(pa["enc144_dec_pe96"]["test_hard"][ptype]["dice"]) - f200_h) * 100.0,
                },
                "enc144_dec_pe96_soft": {
                    "dice": float(pa["enc144_dec_pe96"]["test_soft"][ptype]["dice"]),
                    "delta_vs_base_pp": float(pa["enc144_dec_pe96"]["test_soft"][ptype]["vs_base"]["delta_pp"]),
                    "ci95_pp": pa["enc144_dec_pe96"]["test_soft"][ptype]["vs_base"]["ci95_pp"],
                    "delta_vs_full200_pp": (float(pa["enc144_dec_pe96"]["test_soft"][ptype]["dice"]) - f200_s) * 100.0,
                },
                "enc144_dec_all_pe128_hard": {
                    "dice": float(pa["enc144_dec_all_pe128"]["test_hard"][ptype]["dice"]),
                    "delta_vs_base_pp": float(pa["enc144_dec_all_pe128"]["test_hard"][ptype]["vs_base"]["delta_pp"]),
                    "ci95_pp": pa["enc144_dec_all_pe128"]["test_hard"][ptype]["vs_base"]["ci95_pp"],
                    "delta_vs_full200_pp": (float(pa["enc144_dec_all_pe128"]["test_hard"][ptype]["dice"]) - f200_h) * 100.0,
                },
                "enc144_dec_all_pe128_soft": {
                    "dice": float(pa["enc144_dec_all_pe128"]["test_soft"][ptype]["dice"]),
                    "delta_vs_base_pp": float(pa["enc144_dec_all_pe128"]["test_soft"][ptype]["vs_base"]["delta_pp"]),
                    "ci95_pp": pa["enc144_dec_all_pe128"]["test_soft"][ptype]["vs_base"]["ci95_pp"],
                    "delta_vs_full200_pp": (float(pa["enc144_dec_all_pe128"]["test_soft"][ptype]["dice"]) - f200_s) * 100.0,
                },
                "chg_bank_200_routed_hard": {
                    "dice": b200_h,
                    "delta_vs_base_pp": float(ex_b[ptype]["hard_vs_base"]["delta_pp"]),
                    "ci95_pp": ex_b[ptype]["hard_vs_base"]["ci95_pp"],
                    "router_mod_acc": ex_b[ptype]["router_mod_acc"],
                },
                "chg_bank_200_routed_soft": {
                    "dice": b200_s,
                    "delta_vs_base_pp": float(ex_b[ptype]["soft_vs_base"]["delta_pp"]),
                    "ci95_pp": ex_b[ptype]["soft_vs_base"]["ci95_pp"],
                    "router_mod_acc": ex_b[ptype]["router_mod_acc"],
                },
                "chg_bank_pe272_routed_hard": {
                    "dice": float(pb[ptype]["hard_dice"]),
                    "delta_vs_base_pp": float(pb[ptype]["hard_vs_base"]["delta_pp"]),
                    "ci95_pp": pb[ptype]["hard_vs_base"]["ci95_pp"],
                    "delta_vs_bank200_pp": (float(pb[ptype]["hard_dice"]) - b200_h) * 100.0,
                    "router_mod_acc": pb[ptype]["router_mod_acc"],
                },
                "chg_bank_pe272_routed_soft": {
                    "dice": float(pb[ptype]["soft_dice"]),
                    "delta_vs_base_pp": float(pb[ptype]["soft_vs_base"]["delta_pp"]),
                    "ci95_pp": pb[ptype]["soft_vs_base"]["ci95_pp"],
                    "delta_vs_bank200_pp": (float(pb[ptype]["soft_dice"]) - b200_s) * 100.0,
                    "router_mod_acc": pb[ptype]["router_mod_acc"],
                },
            }
            comp["per_modality"][m][ptype] = row

    for ptype in PROMPTS:
        comp["macro_5mod_mean"][ptype] = {}
        for meth in methods:
            dices = [comp["per_modality"][m][ptype][meth]["dice"] for m in MODALITIES]
            deltas = [comp["per_modality"][m][ptype][meth]["delta_vs_base_pp"] for m in MODALITIES]
            entry = {
                "mean_dice": float(np.mean(dices)),
                "mean_delta_vs_base_pp": float(np.mean(deltas)),
            }
            if "delta_vs_full200_pp" in comp["per_modality"][MODALITIES[0]][ptype][meth]:
                entry["mean_delta_vs_full200_pp"] = float(
                    np.mean([comp["per_modality"][m][ptype][meth]["delta_vs_full200_pp"] for m in MODALITIES])
                )
            if "delta_vs_bank200_pp" in comp["per_modality"][MODALITIES[0]][ptype][meth]:
                entry["mean_delta_vs_bank200_pp"] = float(
                    np.mean([comp["per_modality"][m][ptype][meth]["delta_vs_bank200_pp"] for m in MODALITIES])
                )
            if "router_mod_acc" in comp["per_modality"][MODALITIES[0]][ptype][meth]:
                entry["mean_router_mod_acc"] = float(
                    np.mean([comp["per_modality"][m][ptype][meth]["router_mod_acc"] for m in MODALITIES])
                )
            comp["macro_5mod_mean"][ptype][meth] = entry

    ex_bg = existing_5mod.get("bank_guider_synergy", {})
    new_bg = part_b.get("guider_synergy", {})
    guider_comp = {"per_modality": {}, "macro_5mod_mean": {}}
    for m in MODALITIES:
        b_base = existing_5mod["single_modality_summary"][m]["guider_synergy"]["baseline"]
        guider_comp["per_modality"][m] = {
            "baseline_hard_ece": b_base["hard_router"]["ece"],
            "baseline_hard_auroc": b_base["hard_router"]["failure_auroc"],
            "baseline_dir_cal_dice": b_base["dirichlet_calibrated"]["dice"],
            "baseline_dir_cal_ece": b_base["dirichlet_calibrated"]["ece"],
            "bank200_hard_ece": ex_bg[m]["hard_router"]["ece"],
            "bank200_hard_auroc": ex_bg[m]["hard_router"]["failure_auroc"],
            "bank200_dir_cal_dice": ex_bg[m]["dirichlet_calibrated"]["dice"],
            "bank200_dir_cal_ece": ex_bg[m]["dirichlet_calibrated"]["ece"],
            "bank_pe272_hard_ece": new_bg[m]["hard_router"]["ece"],
            "bank_pe272_hard_auroc": new_bg[m]["hard_router"]["failure_auroc"],
            "bank_pe272_dir_cal_dice": new_bg[m]["dirichlet_calibrated"]["dice"],
            "bank_pe272_dir_cal_ece": new_bg[m]["dirichlet_calibrated"]["ece"],
        }
    for k in guider_comp["per_modality"][MODALITIES[0]].keys():
        guider_comp["macro_5mod_mean"][k] = float(
            np.mean([guider_comp["per_modality"][m][k] for m in MODALITIES])
        )
    comp["guider_comparison"] = guider_comp
    return comp


def run_single_modality(mod: str, device: str, existing_5mod: dict, model=None):
    """Run Part A for a single modality with per-model resume support."""
    SINGLE_DIR.mkdir(parents=True, exist_ok=True)
    mod_json = SINGLE_DIR / f"{mod}.json"
    mod_res = json.loads(mod_json.read_text(encoding="utf-8")) if mod_json.exists() else {}

    if "enc144_dec_pe96" in mod_res and "enc144_dec_all_pe128" in mod_res:
        print(f"=== [SKIP {mod}] Already complete at {mod_json} ===", flush=True)
        return mod_res

    t_m = time.time()
    pretrain_path = REPO.parent / "SegMoTE-assets" / "checkpoints" / "segmote.pth"
    if model is None:
        print(f"=== [PART A: {mod}] Loading SegMoTE on {device} ===", flush=True)
        model = build_model(pretrain_path, device)

    tr_s, va_s, te_s = load_modality_splits(mod)
    print(f"--- [{mod}] {len(tr_s)} train / {len(va_s)} val / {len(te_s)} test ---", flush=True)

    reset_all_gates(model)
    baselines = {}
    base_per_img = {}
    for ptype in PROMPTS:
        ev, _ = evaluate_model(model, te_s, device, prompt_type=ptype, use_cached_emb=False, batch_size=8)
        baselines[ptype] = {"dice": ev["dice"], "iou": ev["iou"]}
        base_per_img[ptype] = ev["per_image_dice"]
        ex_base = existing_5mod["single_modality_summary"][mod]["baselines"][ptype]["dice"]
        assert abs(ev["dice"] - ex_base) < 1e-4, f"Baseline mismatch on {mod} {ptype}: {ev['dice']} vs {ex_base}"
    print(
        f"  [BASE OK] gt={baselines['gt_bbox']['dice']:.4f} | "
        f"noisy={baselines['noisy_bbox']['dice']:.4f} | pt1={baselines['point_1']['dice']:.4f}",
        flush=True,
    )

    mod_res["modality"] = mod
    mod_res["sizes"] = {"train": len(tr_s), "val": len(va_s), "test": len(te_s)}
    mod_res["baselines"] = baselines

    # A1: enc144_dec_pe96 (240 params)
    if "enc144_dec_pe96" not in mod_res:
        t0 = time.time()
        fit_240 = train_chg_config(
            model, tr_s, va_s, device,
            encoder_gates=True, decoder_scope="per_expert_96",
            soft_routing_temp=0.05, lr_encoder=0.005, lr_decoder=0.008,
            epochs=6, batch_size=4, max_steps_per_epoch=120, seed=42,
        )
        fit_240.pop("state_dict")
        v240, names240 = canonical_vector_from_model(model, "per_expert_96")
        ev_240_h = eval_all_prompts(model, te_s, base_per_img, device, soft_temp=None)
        ev_240_s = eval_all_prompts(model, te_s, base_per_img, device, soft_temp=0.05)
        mod_res["head_names_240"] = names240
        mod_res["enc144_dec_pe96"] = {
            "num_params": 240,
            "train": fit_240,
            "canonical_240": v240.tolist(),
            "test_hard": ev_240_h,
            "test_soft": ev_240_s,
        }
        save_json(mod_json, mod_res)
        print(
            f"  [Enc144+PE96   (240)] ({time.time()-t0:.0f}s) "
            f"H: gt={ev_240_h['gt_bbox']['dice']:.4f}({ev_240_h['gt_bbox']['vs_base']['delta_pp']:+.2f}) "
            f"nb={ev_240_h['noisy_bbox']['dice']:.4f}({ev_240_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}) "
            f"pt1={ev_240_h['point_1']['dice']:.4f}({ev_240_h['point_1']['vs_base']['delta_pp']:+.2f}) | "
            f"S: gt={ev_240_s['gt_bbox']['dice']:.4f}({ev_240_s['gt_bbox']['vs_base']['delta_pp']:+.2f})",
            flush=True,
        )
        reset_all_gates(model)
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"  [SKIP] {mod} enc144_dec_pe96 already saved", flush=True)

    # A2: enc144_dec_all_pe128 (272 params)
    if "enc144_dec_all_pe128" not in mod_res:
        t0 = time.time()
        fit_272 = train_chg_config(
            model, tr_s, va_s, device,
            encoder_gates=True, decoder_scope="decoder_all_pe_128",
            soft_routing_temp=0.05, lr_encoder=0.005, lr_decoder=0.008,
            epochs=6, batch_size=4, max_steps_per_epoch=120, seed=42,
        )
        fit_272.pop("state_dict")
        v272, names272 = canonical_vector_from_model(model, "decoder_all_pe_128")
        ev_272_h = eval_all_prompts(model, te_s, base_per_img, device, soft_temp=None)
        ev_272_s = eval_all_prompts(model, te_s, base_per_img, device, soft_temp=0.05)

        _, vgc272 = evaluate_model(model, va_s, device, prompt_type="gt_bbox", use_cached_emb=False, collect_guider=True, batch_size=8)
        _, tgc272 = evaluate_model(model, te_s, device, prompt_type="gt_bbox", use_cached_emb=False, collect_guider=True, batch_size=8)
        g272 = evaluate_guider_rules(vgc272, tgc272)

        mod_res["head_names_272"] = names272
        mod_res["enc144_dec_all_pe128"] = {
            "num_params": 272,
            "train": fit_272,
            "canonical_272": v272.tolist(),
            "test_hard": ev_272_h,
            "test_soft": ev_272_s,
            "guider_synergy": g272,
        }
        save_json(mod_json, mod_res)
        print(
            f"  [Enc144+AllPE128(272)] ({time.time()-t0:.0f}s) "
            f"H: gt={ev_272_h['gt_bbox']['dice']:.4f}({ev_272_h['gt_bbox']['vs_base']['delta_pp']:+.2f}) "
            f"nb={ev_272_h['noisy_bbox']['dice']:.4f}({ev_272_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}) "
            f"pt1={ev_272_h['point_1']['dice']:.4f}({ev_272_h['point_1']['vs_base']['delta_pp']:+.2f}) | "
            f"S: gt={ev_272_s['gt_bbox']['dice']:.4f}({ev_272_s['gt_bbox']['vs_base']['delta_pp']:+.2f})",
            flush=True,
        )
        ex_f200_h = existing_5mod["single_modality_summary"][mod]["full200_static_hard"]
        print(
            f"  [Existing Full-200   ]        "
            f"H: gt={ex_f200_h['gt_bbox']['dice']:.4f}({ex_f200_h['gt_bbox']['vs_base']['delta_pp']:+.2f}) "
            f"nb={ex_f200_h['noisy_bbox']['dice']:.4f}({ex_f200_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}) "
            f"pt1={ex_f200_h['point_1']['dice']:.4f}({ex_f200_h['point_1']['vs_base']['delta_pp']:+.2f}) "
            f"(mod done in {(time.time()-t_m)/60:.1f}m)",
            flush=True,
        )
        reset_all_gates(model)
        gc.collect()
        torch.cuda.empty_cache()

    return mod_res


def run_bank_and_analysis(device: str, existing_5mod: dict):
    """Run Part B (ModalityCHGBank-PE272), Part C (Expert Specialization), and Part D (Comparison)."""
    t_b = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "results.json"

    part_a = {}
    vecs_272 = {}
    vecs_240 = {}
    for mod in MODALITIES:
        p = SINGLE_DIR / f"{mod}.json"
        assert p.exists(), f"Missing Part A output: {p}"
        d = json.loads(p.read_text(encoding="utf-8"))
        assert "enc144_dec_pe96" in d and "enc144_dec_all_pe128" in d, f"Incomplete Part A output: {p}"
        part_a[mod] = d
        vecs_272[mod] = np.array(d["enc144_dec_all_pe128"]["canonical_272"], dtype=np.float32)
        vecs_240[mod] = np.array(d["enc144_dec_pe96"]["canonical_240"], dtype=np.float32)

    pretrain_path = REPO.parent / "SegMoTE-assets" / "checkpoints" / "segmote.pth"
    print(f"\n=== [PART B] Loading SegMoTE & all 5 modalities on {device} ===", flush=True)
    model = build_model(pretrain_path, device)

    all_tr, all_va, all_te = {}, {}, {}
    base_per_img = {}
    for mod in MODALITIES:
        tr, va, te = load_modality_splits(mod)
        all_tr[mod], all_va[mod], all_te[mod] = tr, va, te
        reset_all_gates(model)
        base_per_img[mod] = {}
        for ptype in PROMPTS:
            ev, _ = evaluate_model(model, te, device, prompt_type=ptype, use_cached_emb=False, batch_size=8)
            base_per_img[mod][ptype] = ev["per_image_dice"]

    joint_tr_tagged = []
    target_per_mod = 800
    for m_idx, mod in enumerate(MODALITIES):
        pool = list(all_tr[mod])
        reps = max(1, int(math.ceil(target_per_mod / len(pool))))
        expanded = (pool * reps)[:target_per_mod]
        for s in expanded:
            joint_tr_tagged.append((m_idx, s))

    reset_all_gates(model)
    model.image_encoder.enable_head_gates(dynamic=False)
    model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_pe_128", dynamic=False)
    for p in model.parameters():
        p.requires_grad_(False)

    bank = ModalityCHGBank(
        num_prototypes=len(MODALITIES),
        dec_gates=128,
        hidden_dim=64,
        temp=1.0,
    ).to(device)

    with torch.no_grad():
        init_mat = torch.tensor(
            np.stack([vecs_272[m] for m in MODALITIES], axis=0),
            dtype=torch.float32,
            device=device,
        )
        bank.gate_bank.copy_(init_mat)

    # Exact prototype-0 equivalence check
    load_272_vector_into_model(model, vecs_272[MODALITIES[0]])
    for p in model.parameters():
        p.requires_grad_(False)
    b_test = all_te[MODALITIES[0]][:2]
    imgs_t = normalize_batch(torch.stack([s["img_u8"] for s in b_test]), device)
    pr_t = make_prompt_dict(b_test, "gt_bbox", device)
    with torch.no_grad():
        e0, i0 = model.image_forward(imgs_t)
        o_static, _, _ = model.forward_decoder(e0, pr_t, i0, test_mode=True)
        bank.router[-1].bias.zero_()
        bank.router[-1].weight.zero_()
        bank.router[-1].bias[0] = 50.0
        o_bank, _, _, _, _ = bank.forward_segmote(model, imgs_t, pr_t, test_mode=True)
        eq_diff = float((o_static["masks"] - o_bank["masks"]).abs().max().item())
        assert eq_diff < 1e-5, f"ModalityCHGBank-PE272 equivalence failed: {eq_diff}"
        nn.init.xavier_uniform_(bank.router[-1].weight)
        nn.init.zeros_(bank.router[-1].bias)
    print(f"  [VERIFY] ModalityCHGBank-PE272 exact prototype equivalence max_abs_diff={eq_diff:.2e}", flush=True)

    # Stage 1: Supervised fingerprint router warmup
    rng = random.Random(42)
    torch.manual_seed(42)
    fps, y_mods = [], []
    for start in range(0, len(joint_tr_tagged), 16):
        chunk = joint_tr_tagged[start:start + 16]
        imgs_c = normalize_batch(torch.stack([s["img_u8"] for _, s in chunk]), device)
        fps.append(bank.extract_fingerprint(imgs_c, model.image_encoder).cpu())
        y_mods.extend([m_i for m_i, _ in chunk])
    fp_all = torch.cat(fps, dim=0).to(device)
    y_all = torch.tensor(y_mods, dtype=torch.long, device=device)
    r_opt = torch.optim.AdamW(bank.router.parameters(), lr=3e-3, weight_decay=1e-4)
    bank.router.train()
    for _ in range(25):
        perm = torch.randperm(len(fp_all), device=device)
        for st in range(0, len(fp_all), 64):
            idx = perm[st:st + 64]
            r_opt.zero_grad(set_to_none=True)
            loss_ce = F.cross_entropy(bank.router(fp_all[idx]), y_all[idx])
            loss_ce.backward()
            r_opt.step()
    bank.router.eval()

    # Stage 2: Joint prompt-mix end-to-end refinement (5 epochs x 200 steps x batch 4)
    opt = torch.optim.AdamW([
        {"params": [bank.gate_bank], "lr": 0.002},
        {"params": bank.router.parameters(), "lr": 5e-4, "weight_decay": 1e-4},
    ])
    best_val = -1.0
    best_epoch = 0
    best_sd = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}
    bank_history = []
    for ep in range(1, 6):
        bank.train()
        order = list(range(len(joint_tr_tagged)))
        rng.shuffle(order)
        order = order[:200 * 4]
        ep_loss = 0.0
        n_b = 0
        for start in range(0, len(order), 4):
            chunk = [joint_tr_tagged[i] for i in order[start:start + 4]]
            opt.zero_grad(set_to_none=True)
            imgs_b = normalize_batch(torch.stack([s["img_u8"] for _, s in chunk]), device)
            ptype = rng.choice(("gt_bbox", "noisy_bbox"))
            prompt_b = make_prompt_dict([s for _, s in chunk], ptype, device)
            labels_b = torch.stack([s["mask_512"] for _, s in chunk]).to(device=device, dtype=torch.float32)
            m_targets = torch.tensor([m_i for m_i, _ in chunk], dtype=torch.long, device=device)
            out_b, _, _, r_logits, _ = bank.forward_segmote(
                model, imgs_b, prompt_b, test_mode=True, soft_routing_temp=0.05,
            )
            loss = per_image_dice_loss(out_b["masks"], labels_b) + 0.05 * F.cross_entropy(r_logits, m_targets)
            loss.backward()
            opt.step()
            with torch.no_grad():
                bank.gate_bank.clamp_(0.0, 1.0)
            ep_loss += float(loss.item())
            n_b += 1

        val_dices = {}
        for m_i, mod in enumerate(MODALITIES):
            ev_v, _ = evaluate_bank_on_split(
                model, bank, all_va[mod][:120], device, prompt_type="gt_bbox", soft_routing_temp=0.05
            )
            val_dices[mod] = ev_v["dice"]
        mean_val = float(np.mean(list(val_dices.values())))
        bank_history.append({
            "epoch": ep,
            "train_loss": ep_loss / max(n_b, 1),
            "val_macro5_dice": mean_val,
            "val_per_mod": val_dices,
        })
        print(f"  [Bank-PE272 ep {ep}/5] train_loss={ep_loss/max(n_b,1):.4f} val_macro5={mean_val:.4f}", flush=True)
        if mean_val > best_val:
            best_val = mean_val
            best_epoch = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}

    bank.load_state_dict(best_sd)
    bank.eval()
    torch.save(best_sd, OUT_DIR / "chg_bank_pe272_routed.pth")

    bank_test_res = {}
    bank_guider = {}
    for m_i, mod in enumerate(MODALITIES):
        bank_test_res[mod] = {}
        for ptype in PROMPTS:
            ev_h, gc_te = evaluate_bank_on_split(
                model, bank, all_te[mod], device, prompt_type=ptype,
                soft_routing_temp=None, collect_guider=(ptype == "gt_bbox"), true_mod_idx=m_i,
            )
            ev_s, _ = evaluate_bank_on_split(
                model, bank, all_te[mod], device, prompt_type=ptype,
                soft_routing_temp=0.05, collect_guider=False,
            )
            bank_test_res[mod][ptype] = {
                "hard_dice": ev_h["dice"],
                "hard_iou": ev_h["iou"],
                "hard_vs_base": paired_bootstrap_ci(ev_h["per_image_dice"], base_per_img[mod][ptype]),
                "soft_dice": ev_s["dice"],
                "soft_iou": ev_s["iou"],
                "soft_vs_base": paired_bootstrap_ci(ev_s["per_image_dice"], base_per_img[mod][ptype]),
                "router_mod_acc": ev_h.get("router_mod_acc", None),
            }
            if ptype == "gt_bbox":
                _, gc_va = evaluate_bank_on_split(
                    model, bank, all_va[mod], device, prompt_type="gt_bbox",
                    soft_routing_temp=None, collect_guider=True,
                )
                bank_guider[mod] = evaluate_guider_rules(gc_va, gc_te)

    learned_bank_mat = bank.gate_bank.detach().cpu().numpy()
    n_bank_params = sum(p.numel() for p in bank.parameters())
    part_b = {
        "num_params": n_bank_params,
        "num_gate_params": int(bank.gate_bank.numel()),
        "prototype_bytes_fp32": int(bank.gate_bank.numel() * 4),
        "best_epoch": best_epoch,
        "best_val_macro5_dice": best_val,
        "history": bank_history,
        "learned_prototypes_5x272": {mod: learned_bank_mat[i].tolist() for i, mod in enumerate(MODALITIES)},
        "test": bank_test_res,
        "guider_synergy": bank_guider,
    }
    print(
        f"  [Bank-PE272 DONE in {(time.time()-t_b)/60:.1f}m | params={n_bank_params}, gates={bank.gate_bank.numel()}]\n"
        "  Hard gt_bbox: " + " | ".join(
            f"{m}:{bank_test_res[m]['gt_bbox']['hard_dice']:.4f}({bank_test_res[m]['gt_bbox']['hard_vs_base']['delta_pp']:+.2f}, acc={bank_test_res[m]['gt_bbox']['router_mod_acc']*100:.1f}%)"
            for m in MODALITIES
        ),
        flush=True,
    )

    # Part C: Expert Specialization Diagnostics
    pe_single_272 = {m: extract_pe_layers_from_272(vecs_272[m]) for m in MODALITIES}
    pe_single_240 = {m: extract_pe_layers_from_240(vecs_240[m]) for m in MODALITIES}
    pe_bank_272 = {m: extract_pe_layers_from_272(learned_bank_mat[i]) for i, m in enumerate(MODALITIES)}

    spec_single_272 = analyze_expert_specialization(pe_single_272)
    spec_single_240 = analyze_expert_specialization(pe_single_240)
    spec_bank_272 = analyze_expert_specialization(pe_bank_272)

    part_c = {
        "single_enc144_dec_all_pe128": spec_single_272,
        "single_enc144_dec_pe96": spec_single_240,
        "bank_pe272_prototypes": spec_bank_272,
    }

    for tag, spec in (("Single Enc144+AllPE128", spec_single_272), ("Bank-PE272 Prototypes", spec_bank_272)):
        print(f"\n  [{tag}] Macro-5Mod Layer Summary:", flush=True)
        for ly in ("L0.t2i", "L1.t2i", "final.t2i"):
            s = spec["macro_5mod_by_layer"][ly]
            pr_s = f"{s['mean_across_5mod_pearson_r']:.3f}" if s["mean_across_5mod_pearson_r"] is not None else "NaN"
            print(
                f"    {ly:10s}: mean_pair_L1={s['mean_across_5mod_pairwise_l1']:.4f} | "
                f"mean_max_div={s['mean_across_5mod_max_div']:.4f} (max={s['max_across_5mod_max_div']:.4f}) | "
                f"mean_pair_r={pr_s}",
                flush=True,
            )
        print("    Global top 5 diverging heads:", [
            (h["head"], h["mean_range_5mod"], h["max_range_5mod"]) for h in spec["global_top_diverging_heads"][:5]
        ], flush=True)

    # Part D: Comparison Table vs Full-200 & Bank-200
    comp = build_comparison_table(existing_5mod, part_a, part_b)

    results = {
        "config": {
            "modalities": list(MODALITIES),
            "soft_routing_temp": 0.05,
            "lr_encoder": 0.005,
            "lr_decoder": 0.008,
            "epochs_single": 6,
            "batch_size_single": 4,
            "max_steps_per_epoch_single": 120,
            "seed": 42,
            "bank_epochs": 5,
            "bank_steps_per_epoch": 200,
            "bank_batch_size": 4,
            "bank_lr_gate": 0.002,
            "bank_lr_router": 5e-4,
            "bank_router_ce_weight": 0.05,
        },
        "head_names_272": part_a["ISIC"]["head_names_272"],
        "head_names_240": part_a["ISIC"]["head_names_240"],
        "part_a_single_modality": part_a,
        "part_b_unified_bank_pe272": part_b,
        "part_c_expert_specialization": part_c,
        "comparison_vs_full200": comp,
    }
    save_json(out_json, results)

    print("\n" + "=" * 78, flush=True)
    print("SUMMARY: 5-MODALITY MACRO MEAN DICE (Hard / Soft)", flush=True)
    print("=" * 78, flush=True)
    for ptype in PROMPTS:
        print(f"\nPrompt: {ptype}", flush=True)
        for meth, vals in comp["macro_5mod_mean"][ptype].items():
            extra = ""
            if "mean_delta_vs_full200_pp" in vals:
                extra += f" | vs Full200: {vals['mean_delta_vs_full200_pp']:+.2f}pp"
            if "mean_delta_vs_bank200_pp" in vals:
                extra += f" | vs Bank200: {vals['mean_delta_vs_bank200_pp']:+.2f}pp"
            if "mean_router_mod_acc" in vals:
                extra += f" | router_acc: {vals['mean_router_mod_acc']*100:.2f}%"
            print(
                f"  {meth:28s}: Dice={vals['mean_dice']:.4f} (vs Base: {vals['mean_delta_vs_base_pp']:+.2f}pp){extra}",
                flush=True,
            )
    print(f"\n=== SAVED FULL RESULTS -> {out_json} ===", flush=True)


def main():
    faulthandler.enable()
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=("all", "single", "bank_and_analysis"))
    parser.add_argument("--modality", default=None, choices=MODALITIES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    assert EXISTING_5MOD_JSON.exists(), f"Missing existing results: {EXISTING_5MOD_JSON}"
    existing_5mod = json.loads(EXISTING_5MOD_JSON.read_text(encoding="utf-8"))

    if args.stage == "single":
        assert args.modality is not None, "--modality is required for --stage single"
        run_single_modality(args.modality, args.device, existing_5mod)
    elif args.stage == "bank_and_analysis":
        run_bank_and_analysis(args.device, existing_5mod)
    else:
        for mod in MODALITIES:
            run_single_modality(mod, args.device, existing_5mod)
        run_bank_and_analysis(args.device, existing_5mod)


if __name__ == "__main__":
    main()
