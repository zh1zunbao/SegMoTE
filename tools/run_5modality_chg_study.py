"""5-Modality CHG Modality-Difference Study, ModalityCHGBank, Low-Data CHG vs LoRA, and Plotting.

Modalities (5 distinct clinical imaging physics):
  1. ISIC       - Dermoscopy (Optical Skin RGB)
  2. CHAOS_MRI  - Abdominal MRI Liver (Magnetic Resonance T1/T2)
  3. CHAOS_CT   - Abdominal CT Liver (X-ray Attenuation HU, same organ as MRI!)
  4. BUSI       - Breast Ultrasound (Acoustic Grayscale Speckle)
  5. Kvasir     - Colonoscopy Endoscopy Polyp (Optical Mucosal RGB)

Stages:
  --stage single --modality <MOD>   : Baseline + Decoder-56 + Enc-144 + Full-200 + Causal G+/G- + GUIDER synergy
  --stage cross_and_joint           : 5x5 transfer matrix, 5x5 Enc/Dec correlation, Joint Static/Dynamic,
                                      ModalityCHGBank (E2E & Routed), Low-Data CHG vs LoRA, 5-mod GUIDER synergy
  --stage plot                      : Generate publication-quality figures in outputs/multimodal_5mod_study/figures/
"""

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chg_bank import ModalityCHGBank
from tools.run_overnight_chg_suite import (
    build_model,
    evaluate_guider_rules,
    evaluate_model,
    load_samples_fast,
    make_prompt_dict,
    normalize_batch,
    paired_bootstrap_ci,
    per_image_dice_loss,
    reset_all_gates,
    save_json,
    train_chg_config,
)

MODALITIES = ("ISIC", "CHAOS_MRI", "CHAOS_CT", "BUSI", "Kvasir")
MOD_LABELS = {
    "ISIC": "Dermoscopy\n(ISIC)",
    "CHAOS_MRI": "Abdominal MRI\n(CHAOS Liver)",
    "CHAOS_CT": "Abdominal CT\n(CHAOS Liver)",
    "BUSI": "Ultrasound\n(BUSI Breast)",
    "Kvasir": "Endoscopy\n(Kvasir Polyp)",
}
MOD_SHORT = {
    "ISIC": "ISIC (Derm)",
    "CHAOS_MRI": "CHAOS (MRI)",
    "CHAOS_CT": "CHAOS (CT)",
    "BUSI": "BUSI (US)",
    "Kvasir": "Kvasir (Endo)",
}

OUT_DIR = REPO / "outputs" / "multimodal_5mod_study"


def load_modality_splits(mod_name: str):
    """Return (train_samples, val_samples, test_samples) with zero leakage."""
    if mod_name == "ISIC":
        tr_m = REPO / "outputs" / "chg_isic_expanded" / "data" / "ISIC_combined" / "dataset.json"
        te_m = REPO.parent / "SegMoTE-assets" / "dataset" / "ISIC2016" / "dataset.json"
        j_tr = json.loads(tr_m.read_text(encoding="utf-8"))
        j_te = json.loads(te_m.read_text(encoding="utf-8"))
        tr = load_samples_fast(j_tr["training"], tr_m.parent, keep_ori_label=False)
        va = load_samples_fast(j_tr["validation"], tr_m.parent, keep_ori_label=True)
        te = load_samples_fast(j_te["test"], te_m.parent, keep_ori_label=True)
        return tr, va, te

    if mod_name == "CHAOS_MRI":
        m_path = REPO / "outputs" / "datasets" / "CHAOS_MRI_liver" / "dataset.json"
        j = json.loads(m_path.read_text(encoding="utf-8"))
        cases = sorted({e["case"] for e in j["training"]})
        rng = random.Random(42)
        rng.shuffle(cases)
        val_cases = set(cases[:3])
        tr_e = [e for e in j["training"] if e["case"] not in val_cases]
        va_e = [e for e in j["training"] if e["case"] in val_cases]
        te_e = j["validation"]
        return (
            load_samples_fast(tr_e, m_path.parent, keep_ori_label=False),
            load_samples_fast(va_e, m_path.parent, keep_ori_label=True),
            load_samples_fast(te_e, m_path.parent, keep_ori_label=True),
        )

    mapping = {
        "CHAOS_CT": REPO / "outputs" / "datasets" / "CHAOS_CT_liver" / "dataset.json",
        "BUSI": REPO / "outputs" / "datasets" / "BUSI_ultrasound" / "dataset.json",
        "Kvasir": REPO / "outputs" / "datasets" / "Kvasir_SEG" / "dataset.json",
    }
    m_path = mapping[mod_name]
    j = json.loads(m_path.read_text(encoding="utf-8"))
    return (
        load_samples_fast(j["training"], m_path.parent, keep_ori_label=False),
        load_samples_fast(j["validation"], m_path.parent, keep_ori_label=True),
        load_samples_fast(j["test"], m_path.parent, keep_ori_label=True),
    )


def canonical_200_from_model(model) -> tuple[np.ndarray, list[str]]:
    """Extract canonical 200-head vector in exact hook order: 144 encoder + 56 decoder."""
    vecs, names = [], []
    enc = model.image_encoder.encoder_head_gates.detach().cpu().numpy()  # [12, 12]
    for l in range(enc.shape[0]):
        for h in range(enc.shape[1]):
            vecs.append(float(enc[l, h]))
            names.append(f"enc.L{l}.H{h}")
    # Exact order matching TwoWayTransformer._gated_attention_modules for decoder_all_56
    dec_specs = [
        ("dec.L0.self", model.mask_decoder.transformer.layers[0].self_attn),
        ("dec.L0.t2i", model.mask_decoder.transformer.layers[0].cross_attn_token_to_image),
        ("dec.L0.i2t", model.mask_decoder.transformer.layers[0].cross_attn_image_to_token),
        ("dec.L1.self", model.mask_decoder.transformer.layers[1].self_attn),
        ("dec.L1.t2i", model.mask_decoder.transformer.layers[1].cross_attn_token_to_image),
        ("dec.L1.i2t", model.mask_decoder.transformer.layers[1].cross_attn_image_to_token),
        ("dec.final.t2i", model.mask_decoder.transformer.final_attn_token_to_image),
    ]
    for prefix, mod in dec_specs:
        arr = mod.head_gates.detach().cpu().numpy().reshape(-1)
        for h, val in enumerate(arr):
            vecs.append(float(val))
            names.append(f"{prefix}.H{h}")
    return np.array(vecs, dtype=np.float32), names


def load_200_vector_into_model(model, vec_200: np.ndarray):
    reset_all_gates(model)
    model.image_encoder.enable_head_gates(dynamic=False)
    model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_56", dynamic=False)
    t = torch.tensor(vec_200, dtype=torch.float32, device=model.device)
    with torch.no_grad():
        model.image_encoder.encoder_head_gates.copy_(t[:144].view(12, 12))
        offset = 144
        for mod in model.mask_decoder.transformer._gated_attention_modules:
            n = mod.head_gates.numel()
            mod.head_gates.copy_(t[offset:offset + n].view_as(mod.head_gates))
            offset += n


def eval_all_prompts(model, samples, base_per_img, device, soft_temp=None):
    out = {}
    for ptype in ("gt_bbox", "noisy_bbox", "point_1"):
        ev, _ = evaluate_model(
            model, samples, device, prompt_type=ptype, use_cached_emb=False,
            soft_routing_temp=soft_temp, batch_size=8,
        )
        ci = paired_bootstrap_ci(ev["per_image_dice"], base_per_img[ptype])
        out[ptype] = {"dice": ev["dice"], "iou": ev["iou"], "vs_base": ci}
    return out


# =============================================================================
# STAGE 1: Single-Modality Study
# =============================================================================
def run_stage_single(mod_name: str, device: str):
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    single_dir = OUT_DIR / "single"
    single_dir.mkdir(parents=True, exist_ok=True)
    out_json = single_dir / f"{mod_name}.json"

    pretrain_path = REPO.parent / "SegMoTE-assets" / "checkpoints" / "segmote.pth"
    print(f"=== [STAGE 1: {mod_name}] Loading model & data on {device} ===", flush=True)
    model = build_model(pretrain_path, device)
    tr_s, va_s, te_s = load_modality_splits(mod_name)
    print(f"  {mod_name}: {len(tr_s)} train / {len(va_s)} val / {len(te_s)} test", flush=True)

    # Baselines + GUIDER cache
    reset_all_gates(model)
    baselines = {}
    base_per_img = {}
    base_val_gc, base_test_gc = None, None
    for ptype in ("gt_bbox", "noisy_bbox", "point_1"):
        ev, gcache = evaluate_model(
            model, te_s, device, prompt_type=ptype, use_cached_emb=False,
            collect_guider=(ptype == "gt_bbox"), batch_size=8,
        )
        baselines[ptype] = {"dice": ev["dice"], "iou": ev["iou"]}
        base_per_img[ptype] = ev["per_image_dice"]
        if ptype == "gt_bbox":
            base_test_gc = gcache
            _, base_val_gc = evaluate_model(
                model, va_s, device, prompt_type="gt_bbox", use_cached_emb=False,
                collect_guider=True, batch_size=8,
            )
        print(f"  [BASE] {mod_name:9s} {ptype:10s}: Dice={ev['dice']:.4f} IoU={ev['iou']:.4f}", flush=True)

    res = {
        "modality": mod_name,
        "sizes": {"train": len(tr_s), "val": len(va_s), "test": len(te_s)},
        "baselines": baselines,
        "models": {},
        "guider_synergy": {},
    }
    res["guider_synergy"]["baseline"] = evaluate_guider_rules(base_val_gc, base_test_gc)

    # 1) Decoder-only 56 heads (soft routing)
    fit_dec = train_chg_config(
        model, tr_s, va_s, device,
        encoder_gates=False, decoder_scope="decoder_all_56",
        soft_routing_temp=0.05, lr_decoder=0.008, epochs=6, batch_size=8, max_steps_per_epoch=120, seed=42,
    )
    fit_dec.pop("state_dict")
    ev_dec_h = eval_all_prompts(model, te_s, base_per_img, device, soft_temp=None)
    ev_dec_s = eval_all_prompts(model, te_s, base_per_img, device, soft_temp=0.05)
    res["models"]["dec56_static"] = {"train": fit_dec, "test_hard": ev_dec_h, "test_soft": ev_dec_s}
    print(
        f"  [{mod_name}] dec56_static  | gt={ev_dec_h['gt_bbox']['dice']:.4f} ({ev_dec_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
        f"noisy={ev_dec_h['noisy_bbox']['dice']:.4f} ({ev_dec_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) "
        f"pt1={ev_dec_h['point_1']['dice']:.4f} ({ev_dec_h['point_1']['vs_base']['delta_pp']:+.2f}pp)",
        flush=True,
    )

    # 2) Encoder-only 144 heads
    fit_enc = train_chg_config(
        model, tr_s, va_s, device,
        encoder_gates=True, decoder_scope=None,
        soft_routing_temp=0.05, lr_encoder=0.005, epochs=6, batch_size=4, max_steps_per_epoch=120, seed=42,
    )
    fit_enc.pop("state_dict")
    ev_enc_h = eval_all_prompts(model, te_s, base_per_img, device, soft_temp=None)
    res["models"]["enc144_static"] = {"train": fit_enc, "test_hard": ev_enc_h}
    print(
        f"  [{mod_name}] enc144_static | gt={ev_enc_h['gt_bbox']['dice']:.4f} ({ev_enc_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
        f"noisy={ev_enc_h['noisy_bbox']['dice']:.4f} ({ev_enc_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) "
        f"pt1={ev_enc_h['point_1']['dice']:.4f} ({ev_enc_h['point_1']['vs_base']['delta_pp']:+.2f}pp)",
        flush=True,
    )

    # 3) Full 200 heads (Encoder 144 + Decoder 56) static
    fit_200 = train_chg_config(
        model, tr_s, va_s, device,
        encoder_gates=True, decoder_scope="decoder_all_56",
        soft_routing_temp=0.05, lr_encoder=0.005, lr_decoder=0.008,
        epochs=6, batch_size=4, max_steps_per_epoch=120, seed=42,
    )
    fit_200.pop("state_dict")
    vec_200, head_names = canonical_200_from_model(model)
    ev_200_h = eval_all_prompts(model, te_s, base_per_img, device, soft_temp=None)
    ev_200_s = eval_all_prompts(model, te_s, base_per_img, device, soft_temp=0.05)
    res["models"]["full200_static"] = {
        "train": fit_200,
        "canonical_200": vec_200.tolist(),
        "head_names": head_names,
        "test_hard": ev_200_h,
        "test_soft": ev_200_s,
    }
    print(
        f"  [{mod_name}] full200_static| gt={ev_200_h['gt_bbox']['dice']:.4f} ({ev_200_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp, "
        f"CI [{ev_200_h['gt_bbox']['vs_base']['ci95_pp'][0]:+.2f},{ev_200_h['gt_bbox']['vs_base']['ci95_pp'][1]:+.2f}]) "
        f"soft={ev_200_s['gt_bbox']['dice']:.4f} | "
        f"noisy={ev_200_h['noisy_bbox']['dice']:.4f} ({ev_200_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
        f"pt1={ev_200_h['point_1']['dice']:.4f} ({ev_200_h['point_1']['vs_base']['delta_pp']:+.2f}pp)",
        flush=True,
    )

    # GUIDER synergy on full200_static
    _, vgc200 = evaluate_model(model, va_s, device, prompt_type="gt_bbox", use_cached_emb=False, collect_guider=True, batch_size=8)
    _, tgc200 = evaluate_model(model, te_s, device, prompt_type="gt_bbox", use_cached_emb=False, collect_guider=True, batch_size=8)
    g200 = evaluate_guider_rules(vgc200, tgc200)
    res["guider_synergy"]["full200_static"] = g200
    print(
        f"  [{mod_name}] GUIDER+200    | base_auroc={res['guider_synergy']['baseline']['hard_router']['failure_auroc']:.3f} -> "
        f"200_auroc={g200['hard_router']['failure_auroc']:.3f} | "
        f"ECE {res['guider_synergy']['baseline']['dirichlet_calibrated']['ece']:.4f} -> {g200['dirichlet_calibrated']['ece']:.4f} | "
        f"dir_cal={g200['dirichlet_calibrated']['dice']:.4f}",
        flush=True,
    )

    # 4) Causal G+ and G- branches on full 200 heads (for cross-modality causal taxonomy!)
    for branch_name, reg_val in (("G+", 0.02), ("G-", -0.02)):
        fit_c = train_chg_config(
            model, tr_s, va_s, device,
            encoder_gates=True, decoder_scope="decoder_all_56",
            soft_routing_temp=0.05, regularization=reg_val,
            lr_encoder=0.005, lr_decoder=0.008, epochs=4, batch_size=4, max_steps_per_epoch=100, seed=42,
        )
        fit_c.pop("state_dict")
        c_vec, _ = canonical_200_from_model(model)
        ev_c = eval_all_prompts(model, te_s, base_per_img, device, soft_temp=None)
        res["models"][f"causal_{branch_name}"] = {
            "train": fit_c,
            "canonical_200": c_vec.tolist(),
            "test_hard": ev_c,
        }
        print(
            f"  [{mod_name}] causal_{branch_name:2s}    | gt={ev_c['gt_bbox']['dice']:.4f} ({ev_c['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
            f"gate_mean={float(c_vec.mean()):.3f}",
            flush=True,
        )

    save_json(out_json, res)
    print(f"=== [DONE {mod_name}] in {(time.time() - t0)/60:.1f} min -> {out_json} ===", flush=True)


# =============================================================================
# LoRA Helper for Low-Data CHG vs LoRA Comparison
# =============================================================================
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / float(rank)
        dev = base.weight.device
        dt = base.weight.dtype
        self.A = nn.Parameter(torch.empty((rank, base.in_features), device=dev, dtype=dt))
        self.B = nn.Parameter(torch.zeros((base.out_features, rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        return self.base(x) + (F.linear(F.linear(x, self.A), self.B)) * self.scale


def attach_decoder_lora(model, rank: int = 4):
    """Attach LoRA (rank=4) to all Q/K/V/Out projections in MaskDecoder TwoWayTransformer."""
    originals = []
    attn_mods = []
    for layer in model.mask_decoder.transformer.layers:
        attn_mods.extend([layer.self_attn, layer.cross_attn_token_to_image, layer.cross_attn_image_to_token])
    attn_mods.append(model.mask_decoder.transformer.final_attn_token_to_image)
    lora_params = []
    for mod in attn_mods:
        for attr in ("q_proj", "k_proj", "v_proj", "out_proj"):
            orig = getattr(mod, attr)
            wrapped = LoRALinear(orig, rank=rank, alpha=2.0 * rank)
            setattr(mod, attr, wrapped)
            originals.append((mod, attr, orig))
            lora_params.extend([wrapped.A, wrapped.B])
    return originals, lora_params


def restore_decoder_lora(originals):
    for mod, attr, orig in originals:
        setattr(mod, attr, orig)


def train_eval_lora(model, tr_s, va_s, te_s, base_per_img, device, rank=4, epochs=6, batch_size=4, seed=42):
    reset_all_gates(model)
    originals, lora_params = attach_decoder_lora(model, rank=rank)
    n_params = sum(p.numel() for p in lora_params)
    try:
        opt = torch.optim.AdamW(lora_params, lr=5e-4, weight_decay=1e-4)
        rng = random.Random(seed)
        torch.manual_seed(seed)
        best_val = -1.0
        best_sd = None
        for ep in range(1, epochs + 1):
            idxs = list(range(len(tr_s)))
            rng.shuffle(idxs)
            for start in range(0, min(len(idxs), 120 * batch_size), batch_size):
                batch = [tr_s[i] for i in idxs[start:start + batch_size]]
                opt.zero_grad(set_to_none=True)
                imgs = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
                prompt = make_prompt_dict(batch, "gt_bbox", device)
                labels = torch.stack([s["mask_512"] for s in batch]).to(device=device, dtype=torch.float32)
                with torch.no_grad():
                    emb, interm = model.image_forward(imgs)
                out, _, _ = model.forward_decoder(emb, prompt, interm, test_mode=True, soft_routing_temp=0.05)
                loss = per_image_dice_loss(out["masks"], labels)
                loss.backward()
                opt.step()
            val_ev, _ = evaluate_model(model, va_s, device, prompt_type="gt_bbox", use_cached_emb=False, soft_routing_temp=0.05, batch_size=8)
            if val_ev["dice"] > best_val:
                best_val = val_ev["dice"]
                best_sd = [p.detach().cpu().clone() for p in lora_params]
        with torch.no_grad():
            for p, saved in zip(lora_params, best_sd):
                p.copy_(saved.to(device))
        ev_gt, _ = evaluate_model(model, te_s, device, prompt_type="gt_bbox", use_cached_emb=False, soft_routing_temp=None, batch_size=8)
        ev_nb, _ = evaluate_model(model, te_s, device, prompt_type="noisy_bbox", use_cached_emb=False, soft_routing_temp=None, batch_size=8)
        return {
            "num_params": n_params,
            "best_val_dice": best_val,
            "gt_bbox": {"dice": ev_gt["dice"], "iou": ev_gt["iou"], "vs_base": paired_bootstrap_ci(ev_gt["per_image_dice"], base_per_img["gt_bbox"])},
            "noisy_bbox": {"dice": ev_nb["dice"], "iou": ev_nb["iou"], "vs_base": paired_bootstrap_ci(ev_nb["per_image_dice"], base_per_img["noisy_bbox"])},
        }
    finally:
        restore_decoder_lora(originals)


# =============================================================================
# STAGE 2: 5x5 Cross-Modality, Unified Multimodal (Joint & CHG Bank), Low-Data
# =============================================================================
def evaluate_bank_on_split(model, bank: ModalityCHGBank, samples, device, prompt_type="gt_bbox",
                           soft_routing_temp=None, collect_guider=False, true_mod_idx=None, batch_size=8):
    bank.eval()
    dices, ious = [], []
    correct_mod = 0
    total_mod = 0
    guider_cache = [] if collect_guider else None
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            imgs = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
            prompt = make_prompt_dict(batch, prompt_type, device)
            outputs, _, moe_idx, r_logits, r_weights = bank.forward_segmote(
                model, imgs, prompt, test_mode=True,
                soft_routing_temp=soft_routing_temp, return_expert_logits=collect_guider,
            )
            masks_cpu = outputs["masks"].detach().cpu()
            moe_cpu = moe_idx.detach().cpu().tolist()
            preds_mod = r_logits.argmax(dim=-1).detach().cpu().tolist()
            exp_cpu = outputs["expert_logits"].detach().cpu() if collect_guider else None
            scores_cpu = outputs["token_scores"].detach().cpu() if collect_guider else None
            for j, s in enumerate(batch):
                # exact ori_mask evaluation
                target = s["ori_mask"] > 0
                pred = F.interpolate(masks_cpu[j:j + 1], size=target.shape[-2:], mode="bilinear", align_corners=False)[0, 0].sigmoid() > 0.5
                inter = torch.logical_and(pred, target).sum().item()
                ps, ts = pred.sum().item(), target.sum().item()
                union = torch.logical_or(pred, target).sum().item()
                dices.append((2.0 * inter / (ps + ts)) if (ps + ts) > 0 else 1.0)
                ious.append((inter / union) if union > 0 else 1.0)
                if true_mod_idx is not None:
                    total_mod += 1
                    if preds_mod[j] == true_mod_idx:
                        correct_mod += 1
                if collect_guider:
                    guider_cache.append({
                        "image_id": s["image_id"],
                        "expert_logits": exp_cpu[j],
                        "token_scores": scores_cpu[j],
                        "moe_idx": int(moe_cpu[j]),
                        "ori_mask": s["ori_mask"],
                        "mask_512": s["mask_512"],
                    })
    res = {"dice": float(np.mean(dices)), "iou": float(np.mean(ious)), "per_image_dice": dices}
    if true_mod_idx is not None and total_mod > 0:
        res["router_mod_acc"] = float(correct_mod / total_mod)
    return res, guider_cache


def run_stage_cross_and_joint(device: str):
    t_start = time.time()
    single_dir = OUT_DIR / "single"
    pretrain_path = REPO.parent / "SegMoTE-assets" / "checkpoints" / "segmote.pth"
    model = build_model(pretrain_path, device)

    # Load all 5 single-modality JSONs & datasets
    single_data = {}
    all_tr, all_va, all_te = {}, {}, {}
    base_per_img = {}
    print("=== [STAGE 2] Loading all 5 modalities & Stage 1 results ===", flush=True)
    for mod in MODALITIES:
        p = single_dir / f"{mod}.json"
        assert p.exists(), f"Missing Stage 1 output: {p}"
        single_data[mod] = json.loads(p.read_text(encoding="utf-8"))
        tr, va, te = load_modality_splits(mod)
        all_tr[mod], all_va[mod], all_te[mod] = tr, va, te
        # Recompute baseline per_image_dice for exact paired bootstrap CIs
        reset_all_gates(model)
        base_per_img[mod] = {}
        for ptype in ("gt_bbox", "noisy_bbox", "point_1"):
            ev, _ = evaluate_model(model, te, device, prompt_type=ptype, use_cached_emb=False, batch_size=8)
            base_per_img[mod][ptype] = ev["per_image_dice"]

    head_names = single_data["ISIC"]["models"]["full200_static"]["head_names"]
    vecs_200 = {m: np.array(single_data[m]["models"]["full200_static"]["canonical_200"], dtype=np.float64) for m in MODALITIES}
    vecs_gp = {m: np.array(single_data[m]["models"]["causal_G+"]["canonical_200"], dtype=np.float64) for m in MODALITIES}
    vecs_gm = {m: np.array(single_data[m]["models"]["causal_G-"]["canonical_200"], dtype=np.float64) for m in MODALITIES}

    summary = {
        "modalities": list(MODALITIES),
        "head_names": head_names,
        "single_modality_summary": {},
        "cross_modality_5x5_transfer": {},
        "cross_modality_5x5_correlation": {},
        "causal_head_taxonomy": {},
        "unified_multimodal": {},
        "low_data_chg_vs_lora": {},
        "bank_guider_synergy": {},
    }
    for m in MODALITIES:
        summary["single_modality_summary"][m] = {
            "sizes": single_data[m]["sizes"],
            "baselines": single_data[m]["baselines"],
            "dec56_static": single_data[m]["models"]["dec56_static"]["test_hard"],
            "enc144_static": single_data[m]["models"]["enc144_static"]["test_hard"],
            "full200_static_hard": single_data[m]["models"]["full200_static"]["test_hard"],
            "full200_static_soft": single_data[m]["models"]["full200_static"]["test_soft"],
            "guider_synergy": single_data[m]["guider_synergy"],
            "canonical_200": vecs_200[m].tolist(),
        }

    # =========================================================================
    # 1. 5x5 Cross-Modality Transfer Matrix
    # =========================================================================
    print("\n=== 1. 5x5 Cross-Modality Transfer Matrix (Static 200-Head) ===", flush=True)
    for src in MODALITIES:
        load_200_vector_into_model(model, vecs_200[src])
        summary["cross_modality_5x5_transfer"][src] = {}
        row_str = []
        for tgt in MODALITIES:
            ev = eval_all_prompts(model, all_te[tgt], base_per_img[tgt], device, soft_temp=None)
            summary["cross_modality_5x5_transfer"][src][tgt] = ev
            row_str.append(f"{tgt}:{ev['gt_bbox']['vs_base']['delta_pp']:+.2f}")
        print(f"  src={src:9s} -> " + " | ".join(row_str), flush=True)

    # =========================================================================
    # 2. 5x5 Head Correlation Matrices (All-200, Encoder-144, Decoder-56) + Taxonomy
    # =========================================================================
    def _corr_matrix(sl):
        mat = []
        off_diag = []
        for i, m1 in enumerate(MODALITIES):
            row = []
            for j, m2 in enumerate(MODALITIES):
                r = float(np.corrcoef(vecs_200[m1][sl], vecs_200[m2][sl])[0, 1])
                row.append(r)
                if i < j:
                    off_diag.append(r)
            mat.append(row)
        return {"matrix": mat, "mean_off_diag": float(np.mean(off_diag)), "min_off_diag": float(np.min(off_diag)), "max_off_diag": float(np.max(off_diag))}

    c_all = _corr_matrix(slice(0, 200))
    c_enc = _corr_matrix(slice(0, 144))
    c_dec = _corr_matrix(slice(144, 200))
    summary["cross_modality_5x5_correlation"] = {"all_200": c_all, "enc_144": c_enc, "dec_56": c_dec}
    print(
        f"\n=== 2. 5x5 Head Correlation ===\n"
        f"  Mean off-diagonal Pearson r: Encoder-144 = {c_enc['mean_off_diag']:.3f} [{c_enc['min_off_diag']:.3f}, {c_enc['max_off_diag']:.3f}] | "
        f"Decoder-56 = {c_dec['mean_off_diag']:.3f} [{c_dec['min_off_diag']:.3f}, {c_dec['max_off_diag']:.3f}] | "
        f"All-200 = {c_all['mean_off_diag']:.3f}",
        flush=True,
    )

    # Universal Necessary, Universal Interfering, and Highest-Variance Modality-Conflicting Heads
    mat_5x200 = np.stack([vecs_200[m] for m in MODALITIES], axis=0)  # [5, 200]
    mat_gp = np.stack([vecs_gp[m] for m in MODALITIES], axis=0)
    mat_gm = np.stack([vecs_gm[m] for m in MODALITIES], axis=0)
    stds = mat_5x200.std(axis=0)
    means = mat_5x200.mean(axis=0)

    univ_interf = [
        {"head": head_names[i], "mean_gate": round(float(means[i]), 3),
         "per_mod": {m: round(float(vecs_200[m][i]), 3) for m in MODALITIES}}
        for i in np.argsort(means)[:15]
    ]
    top_conflict = [
        {"head": head_names[i], "std_across_5mod": round(float(stds[i]), 3),
         "per_mod": {m: round(float(vecs_200[m][i]), 3) for m in MODALITIES}}
        for i in np.argsort(stds)[::-1][:15]
    ]
    univ_nec_cnt = int(((mat_gp >= 0.7) & (mat_gm >= 0.7)).all(axis=0).sum())
    univ_interf_cnt = int(((mat_gp <= 0.5) & (mat_gm <= 0.5)).all(axis=0).sum())
    summary["causal_head_taxonomy"] = {
        "universal_necessary_all5_count": univ_nec_cnt,
        "universal_interfering_all5_count": univ_interf_cnt,
        "lowest_mean_heads_universal_interfering": univ_interf,
        "highest_variance_modality_conflicting_heads": top_conflict,
    }
    print(f"  Top 5 Universal Interfering heads: {[(x['head'], x['mean_gate']) for x in univ_interf[:5]]}", flush=True)
    print(f"  Top 5 Modality-Conflicting heads:  {[(x['head'], x['std_across_5mod']) for x in top_conflict[:5]]}", flush=True)
    save_json(OUT_DIR / "results.json", summary)

    # =========================================================================
    # 3. Unified 5-Modality Training: Joint Static 200 vs ModalityCHGBank (E2E & Routed)
    # =========================================================================
    print("\n=== 3. Unified 5-Modality Training (500 balanced samples per modality/epoch) ===", flush=True)
    # Build balanced 5-modality train & val pools with modality index tags
    joint_tr_tagged = []
    joint_va_tagged = []
    target_per_mod = 800
    for m_idx, mod in enumerate(MODALITIES):
        pool = list(all_tr[mod])
        reps = max(1, int(math.ceil(target_per_mod / len(pool))))
        expanded = (pool * reps)[:target_per_mod]
        for s in expanded:
            joint_tr_tagged.append((m_idx, s))
        for s in all_va[mod][:120]:
            joint_va_tagged.append((m_idx, s))
    joint_tr_plain = [s for _, s in joint_tr_tagged]
    joint_va_plain = [s for _, s in joint_va_tagged]

    # 3A) Joint Static 200
    t0 = time.time()
    fit_js = train_chg_config(
        model, joint_tr_plain, joint_va_plain, device,
        encoder_gates=True, encoder_dynamic=False,
        decoder_scope="decoder_all_56", decoder_dynamic=False,
        soft_routing_temp=0.05, lr_encoder=0.004, lr_decoder=0.006,
        epochs=6, batch_size=4, max_steps_per_epoch=200, seed=42, prompt_mix=True,
    )
    fit_js.pop("state_dict")
    js_eval = {}
    for mod in MODALITIES:
        js_eval[mod] = eval_all_prompts(model, all_te[mod], base_per_img[mod], device, soft_temp=None)
    summary["unified_multimodal"]["joint_static_200"] = {"num_params": 200, "train": fit_js, "test": js_eval}
    print(
        f"  joint_static_200  ({time.time()-t0:.0f}s) | " +
        " | ".join(f"{m}:{js_eval[m]['gt_bbox']['dice']:.4f}({js_eval[m]['gt_bbox']['vs_base']['delta_pp']:+.2f})" for m in MODALITIES),
        flush=True,
    )

    # Verify ModalityCHGBank exact equivalence with static model
    reset_all_gates(model)
    model.image_encoder.enable_head_gates(dynamic=False)
    model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_56", dynamic=False)
    for p in model.parameters():
        p.requires_grad_(False)

    def _train_chg_bank(mode_name: str, init_from_prototypes: bool, use_router_ce: bool, epochs: int = 6):
        t0 = time.time()
        bank = ModalityCHGBank(num_prototypes=len(MODALITIES), hidden_dim=64, temp=1.0).to(device)
        if init_from_prototypes:
            with torch.no_grad():
                init_mat = torch.tensor(np.stack([vecs_200[m] for m in MODALITIES], axis=0), dtype=torch.float32, device=device)
                bank.gate_bank.copy_(init_mat)
        # Verify exact match for prototype 0 when router selects 0
        if init_from_prototypes:
            load_200_vector_into_model(model, vecs_200[MODALITIES[0]])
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
                diff = float((o_static["masks"] - o_bank["masks"]).abs().max().item())
                assert diff < 1e-5, f"CHGBank equivalence check failed: {diff}"
                # Re-init router cleanly after verification
                nn.init.xavier_uniform_(bank.router[-1].weight)
                nn.init.zeros_(bank.router[-1].bias)
            print(f"  [VERIFY] ModalityCHGBank exact prototype equivalence max_abs_diff={diff:.2e}", flush=True)

        # Stage-A router warmup if use_router_ce (fast 2-epoch supervised router fit on fingerprints!)
        rng = random.Random(42)
        torch.manual_seed(42)
        if use_router_ce:
            # Extract all fingerprints once (~5s) and fit router cleanly in 15 epochs (~1s)!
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

        # Joint end-to-end refinement with Soft Dice (+ auxiliary router CE if use_router_ce)
        lr_bank = 0.002 if init_from_prototypes else 0.005
        lr_rtr = 5e-4 if use_router_ce else 2e-3
        opt = torch.optim.AdamW([
            {"params": [bank.gate_bank], "lr": lr_bank},
            {"params": bank.router.parameters(), "lr": lr_rtr, "weight_decay": 1e-4},
        ])
        best_val = -1.0
        best_sd = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}
        for ep in range(1, epochs + 1):
            bank.train()
            order = list(range(len(joint_tr_tagged)))
            rng.shuffle(order)
            order = order[:200 * 4]
            for start in range(0, len(order), 4):
                chunk = [joint_tr_tagged[i] for i in order[start:start + 4]]
                opt.zero_grad(set_to_none=True)
                imgs_b = normalize_batch(torch.stack([s["img_u8"] for _, s in chunk]), device)
                ptype = rng.choice(("gt_bbox", "noisy_bbox"))
                prompt_b = make_prompt_dict([s for _, s in chunk], ptype, device)
                labels_b = torch.stack([s["mask_512"] for _, s in chunk]).to(device=device, dtype=torch.float32)
                m_targets = torch.tensor([m_i for m_i, _ in chunk], dtype=torch.long, device=device)
                out_b, _, _, r_logits, r_weights = bank.forward_segmote(
                    model, imgs_b, prompt_b, test_mode=True, soft_routing_temp=0.05,
                )
                loss = per_image_dice_loss(out_b["masks"], labels_b)
                if use_router_ce:
                    loss = loss + 0.05 * F.cross_entropy(r_logits, m_targets)
                else:
                    # Mild load-balance entropy encouragement across prototypes
                    mean_w = r_weights.mean(dim=0)
                    ent_batch = -(mean_w * (mean_w + 1e-8).log()).sum()
                    loss = loss - 0.01 * ent_batch
                loss.backward()
                opt.step()
                with torch.no_grad():
                    bank.gate_bank.clamp_(0.0, 1.0)

            # Evaluate macro val Dice across all 5 modalities
            val_dices = []
            for m_i, mod in enumerate(MODALITIES):
                ev_v, _ = evaluate_bank_on_split(model, bank, all_va[mod][:120], device, prompt_type="gt_bbox", soft_routing_temp=0.05)
                val_dices.append(ev_v["dice"])
            mean_val = float(np.mean(val_dices))
            if mean_val > best_val:
                best_val = mean_val
                best_sd = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}

        bank.load_state_dict(best_sd)
        bank.eval()
        test_res = {}
        bank_guider = {}
        for m_i, mod in enumerate(MODALITIES):
            test_res[mod] = {}
            for ptype in ("gt_bbox", "noisy_bbox", "point_1"):
                ev_h, gc_te = evaluate_bank_on_split(
                    model, bank, all_te[mod], device, prompt_type=ptype,
                    soft_routing_temp=None, collect_guider=(ptype == "gt_bbox"), true_mod_idx=m_i,
                )
                ev_s, _ = evaluate_bank_on_split(
                    model, bank, all_te[mod], device, prompt_type=ptype,
                    soft_routing_temp=0.05, collect_guider=False,
                )
                test_res[mod][ptype] = {
                    "hard_dice": ev_h["dice"], "hard_iou": ev_h["iou"],
                    "hard_vs_base": paired_bootstrap_ci(ev_h["per_image_dice"], base_per_img[mod][ptype]),
                    "soft_dice": ev_s["dice"], "soft_iou": ev_s["iou"],
                    "soft_vs_base": paired_bootstrap_ci(ev_s["per_image_dice"], base_per_img[mod][ptype]),
                    "router_mod_acc": ev_h.get("router_mod_acc", None),
                }
                if ptype == "gt_bbox" and mode_name == "chg_bank_routed":
                    _, gc_va = evaluate_bank_on_split(
                        model, bank, all_va[mod], device, prompt_type="gt_bbox",
                        soft_routing_temp=None, collect_guider=True,
                    )
                    bank_guider[mod] = evaluate_guider_rules(gc_va, gc_te)

        n_params = sum(p.numel() for p in bank.parameters())
        print(
            f"  {mode_name:18s} ({time.time()-t0:.0f}s, params={n_params}) | " +
            " | ".join(
                f"{m}:{test_res[m]['gt_bbox']['hard_dice']:.4f}({test_res[m]['gt_bbox']['hard_vs_base']['delta_pp']:+.2f}, acc={test_res[m]['gt_bbox']['router_mod_acc']:.2f})"
                for m in MODALITIES
            ),
            flush=True,
        )
        torch.save(best_sd, OUT_DIR / f"{mode_name}.pth")
        return {
            "num_params": n_params,
            "num_gate_params": int(bank.gate_bank.numel()),
            "best_val_macro5_dice": best_val,
            "test": test_res,
        }, bank_guider

    res_e2e, _ = _train_chg_bank("chg_bank_e2e", init_from_prototypes=False, use_router_ce=False, epochs=6)
    summary["unified_multimodal"]["chg_bank_e2e"] = res_e2e
    save_json(OUT_DIR / "results.json", summary)

    res_routed, bank_guider = _train_chg_bank("chg_bank_routed", init_from_prototypes=True, use_router_ce=True, epochs=5)
    summary["unified_multimodal"]["chg_bank_routed"] = res_routed
    summary["bank_guider_synergy"] = bank_guider
    save_json(OUT_DIR / "results.json", summary)
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # 4. Low-Data Efficiency Comparison: Full-200 CHG (200 params) vs Decoder LoRA (~60K params)
    # =========================================================================
    print("\n=== 4. Low-Data Parameter Efficiency: Full-200 CHG (200 params) vs LoRA ===", flush=True)
    for mod in ("BUSI", "Kvasir"):
        summary["low_data_chg_vs_lora"][mod] = {}
        full_tr = list(all_tr[mod])
        for frac in (0.10, 0.25, 0.50, 1.00):
            rng_f = random.Random(42)
            sub_tr = list(full_tr)
            rng_f.shuffle(sub_tr)
            n_sub = max(16, int(round(len(full_tr) * frac)))
            sub_tr = sub_tr[:n_sub]

            # Full-200 CHG
            fit_c = train_chg_config(
                model, sub_tr, all_va[mod], device,
                encoder_gates=True, decoder_scope="decoder_all_56",
                soft_routing_temp=0.05, lr_encoder=0.005, lr_decoder=0.008,
                epochs=6, batch_size=4, max_steps_per_epoch=120, seed=42,
            )
            fit_c.pop("state_dict")
            ev_chg_gt, _ = evaluate_model(model, all_te[mod], device, prompt_type="gt_bbox", use_cached_emb=False, batch_size=8)
            ev_chg_nb, _ = evaluate_model(model, all_te[mod], device, prompt_type="noisy_bbox", use_cached_emb=False, batch_size=8)

            # LoRA (rank=4 on MaskDecoder Q/K/V/O)
            lora_res = train_eval_lora(model, sub_tr, all_va[mod], all_te[mod], base_per_img[mod], device, rank=4, epochs=6, batch_size=4, seed=42)

            key = f"{int(frac * 100)}pct"
            summary["low_data_chg_vs_lora"][mod][key] = {
                "n_train": n_sub,
                "chg_200": {
                    "num_params": 200,
                    "gt_bbox": {"dice": ev_chg_gt["dice"], "vs_base": paired_bootstrap_ci(ev_chg_gt["per_image_dice"], base_per_img[mod]["gt_bbox"])},
                    "noisy_bbox": {"dice": ev_chg_nb["dice"], "vs_base": paired_bootstrap_ci(ev_chg_nb["per_image_dice"], base_per_img[mod]["noisy_bbox"])},
                },
                "lora_r4": lora_res,
            }
            print(
                f"  [{mod:6s}] {key:4s} (n={n_sub:3d}) | CHG-200: gt={ev_chg_gt['dice']:.4f} noisy={ev_chg_nb['dice']:.4f} | "
                f"LoRA-r4 ({lora_res['num_params']}p): gt={lora_res['gt_bbox']['dice']:.4f} noisy={lora_res['noisy_bbox']['dice']:.4f}",
                flush=True,
            )
        save_json(OUT_DIR / "results.json", summary)

    print(f"\n=== STAGE 2 COMPLETED in {(time.time() - t_start)/60:.1f} min! ===", flush=True)


# =============================================================================
# STAGE 3: Publication-Quality Plots
# =============================================================================
def run_stage_plot():
    res_path = OUT_DIR / "results.json"
    d = json.loads(res_path.read_text(encoding="utf-8"))
    fig_dir = OUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    mods = d["modalities"]
    short = [MOD_SHORT[m] for m in mods]

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

    # -------------------------------------------------------------------------
    # Fig 1: 3-Panel 5x5 Cross-Modality Transfer + Encoder-144 vs Decoder-56 Correlation
    # -------------------------------------------------------------------------
    transfer_mat = np.array([
        [d["cross_modality_5x5_transfer"][s][t]["gt_bbox"]["vs_base"]["delta_pp"] for t in mods]
        for s in mods
    ])
    enc_corr = np.array(d["cross_modality_5x5_correlation"]["enc_144"]["matrix"])
    dec_corr = np.array(d["cross_modality_5x5_correlation"]["dec_56"]["matrix"])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), facecolor="white")
    vlim = max(1.5, float(np.abs(transfer_mat).max()))
    im0 = axes[0].imshow(transfer_mat, cmap="RdBu", vmin=-vlim, vmax=vlim)
    axes[0].set_title("5×5 Cross-Modality Transfer ΔDice (pp)\n(Row = Train Static-200, Col = Test Target)", fontweight="bold")
    im1 = axes[1].imshow(enc_corr, cmap="RdBu_r", vmin=-0.5, vmax=1.0)
    axes[1].set_title(
        f"ViT Encoder 144 Heads Pearson r\n(Mean off-diag r = {d['cross_modality_5x5_correlation']['enc_144']['mean_off_diag']:.3f})",
        fontweight="bold",
    )
    im2 = axes[2].imshow(dec_corr, cmap="RdBu_r", vmin=-0.5, vmax=1.0)
    axes[2].set_title(
        f"MaskDecoder 56 Heads Pearson r\n(Mean off-diag r = {d['cross_modality_5x5_correlation']['dec_56']['mean_off_diag']:.3f})",
        fontweight="bold",
    )

    for ax, mat, im, fmt, is_delta in [
        (axes[0], transfer_mat, im0, "{:+.2f}", True),
        (axes[1], enc_corr, im1, "{:.2f}", False),
        (axes[2], dec_corr, im2, "{:.2f}", False),
    ]:
        ax.set_xticks(range(len(mods)), short, rotation=28, ha="right")
        ax.set_yticks(range(len(mods)), short)
        for i in range(len(mods)):
            for j in range(len(mods)):
                val = mat[i, j]
                txt_color = "white" if (abs(val) > (0.55 * vlim if is_delta else 0.65)) else "#111827"
                ax.text(j, i, fmt.format(val), ha="center", va="center", color=txt_color, fontsize=9,
                        fontweight="bold" if i == j else "normal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_5x5_transfer_and_corr.png", dpi=200)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 2: 200-Head Gate Heatmap across 5 Modalities + Layer-wise Divergence
    # -------------------------------------------------------------------------
    mat_5x200 = np.stack([d["single_modality_summary"][m]["canonical_200"] for m in mods], axis=0)
    fig = plt.figure(figsize=(15.5, 6.2), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.6, 1.0], hspace=0.38)
    ax0 = fig.add_subplot(gs[0])
    im = ax0.imshow(mat_5x200, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax0.axvline(143.5, color="#ef4444", linewidth=2.2, linestyle="--")
    ax0.text(72, -0.75, "ViT-B Image Encoder (12 layers × 12 heads = 144 heads)", ha="center", fontweight="bold", fontsize=10.5)
    ax0.text(172, -0.75, "MaskDecoder (56 heads)", ha="center", fontweight="bold", fontsize=10.5, color="#b91c1c")
    ax0.set_yticks(range(len(mods)), short)
    ax0.set_xlabel("Attention Head Index (0–143: ViT Encoder L0–L11 | 144–199: Decoder Self / T2I / I2T / Final)")
    fig.colorbar(im, ax=ax0, fraction=0.018, pad=0.01, label="Gate value [0, 1]")

    # Layer-wise cross-modality std across Encoder L0..L11 and Decoder 7 modules
    ax1 = fig.add_subplot(gs[1])
    head_std = mat_5x200.std(axis=0)
    block_labels = [f"E-L{l}" for l in range(12)] + ["D-L0\nself", "D-L0\nt2i", "D-L0\ni2t", "D-L1\nself", "D-L1\nt2i", "D-L1\ni2t", "D-fin\nt2i"]
    block_means = [float(head_std[l * 12:(l + 1) * 12].mean()) for l in range(12)]
    block_means += [float(head_std[144 + k * 8:144 + (k + 1) * 8].mean()) for k in range(7)]
    colors = ["#2563eb"] * 12 + ["#dc2626"] * 7
    ax1.bar(range(len(block_labels)), block_means, color=colors, alpha=0.88)
    ax1.set_xticks(range(len(block_labels)), block_labels, fontsize=8.5)
    ax1.set_ylabel("Mean Gate Std\nAcross 5 Modalities")
    ax1.set_title("Layer-wise Cross-Modality Gate Divergence (Blue = ViT Encoder, Red = MaskDecoder)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    fig.savefig(fig_dir / "fig2_200head_modality_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 3: Unified Multimodal Comparison across 5 Modalities x 3 Prompts
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), facecolor="white")
    prompts = [("gt_bbox", "GT Bounding Box"), ("noisy_bbox", "Noisy Box (±15%)"), ("point_1", "Single-Point Prompt (1-pt)")]
    x = np.arange(len(mods))
    w = 0.19
    for ax, (pt, title) in zip(axes, prompts):
        b_vals = [d["single_modality_summary"][m]["baselines"][pt]["dice"] * 100 for m in mods]
        js_vals = [d["unified_multimodal"]["joint_static_200"]["test"][m][pt]["dice"] * 100 for m in mods]
        be_vals = [d["unified_multimodal"]["chg_bank_e2e"]["test"][m][pt]["hard_dice"] * 100 for m in mods]
        br_vals = [d["unified_multimodal"]["chg_bank_routed"]["test"][m][pt]["hard_dice"] * 100 for m in mods]
        s_vals = [d["single_modality_summary"][m]["full200_static_hard"][pt]["dice"] * 100 for m in mods]

        ax.bar(x - 2 * w, b_vals, w, label="Baseline (SegMoTE)", color="#9ca3af")
        ax.bar(x - w, js_vals, w, label="Joint Static-200 (1 model)", color="#60a5fa")
        ax.bar(x, be_vals, w, label="CHG-Bank E2E (1 model)", color="#f59e0b")
        ax.bar(x + w, br_vals, w, label="CHG-Bank Routed (1 model)", color="#10b981")
        ax.bar(x + 2 * w, s_vals, w, label="Single-Modality 200 (5 models)", color="#1e3a8a", alpha=0.85)
        ax.set_xticks(x, short, rotation=22, ha="right")
        ax.set_ylabel("Test Dice (%)")
        ax.set_title(title, fontweight="bold")
        ymin = max(40.0, min(b_vals + js_vals + br_vals) - 4.0)
        ax.set_ylim(ymin, min(100.0, max(s_vals + br_vals) + 2.5))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_unified_multimodal_bars.png", dpi=200)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 4: Low-Data Scaling Curve (CHG-200 vs LoRA-r4)
    # -------------------------------------------------------------------------
    if d.get("low_data_chg_vs_lora"):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor="white")
        fracs = ["10pct", "25pct", "50pct", "100pct"]
        x_pct = [10, 25, 50, 100]
        for ax, mod in zip(axes, ("BUSI", "Kvasir")):
            sub = d["low_data_chg_vs_lora"][mod]
            base_gt = d["single_modality_summary"][mod]["baselines"]["gt_bbox"]["dice"] * 100
            chg_gt = [sub[k]["chg_200"]["gt_bbox"]["dice"] * 100 for k in fracs]
            lora_gt = [sub[k]["lora_r4"]["gt_bbox"]["dice"] * 100 for k in fracs]
            chg_nb = [sub[k]["chg_200"]["noisy_bbox"]["dice"] * 100 for k in fracs]
            lora_nb = [sub[k]["lora_r4"]["noisy_bbox"]["dice"] * 100 for k in fracs]
            ax.axhline(base_gt, color="#6b7280", linestyle=":", label=f"Baseline GT ({base_gt:.2f}%)")
            ax.plot(x_pct, chg_gt, "o-", color="#10b981", linewidth=2.2, label="Full-200 CHG (200 params, GT)")
            ax.plot(x_pct, lora_gt, "s--", color="#ef4444", linewidth=2.0, label=f"Decoder LoRA-r4 ({sub['100pct']['lora_r4']['num_params']} params, GT)")
            ax.plot(x_pct, chg_nb, "^-", color="#059669", linewidth=1.6, alpha=0.75, label="Full-200 CHG (Noisy Box)")
            ax.plot(x_pct, lora_nb, "v--", color="#b91c1c", linewidth=1.5, alpha=0.75, label="Decoder LoRA-r4 (Noisy Box)")
            ax.set_xticks(x_pct, ["10%", "25%", "50%", "100%"])
            ax.set_xlabel("Training Data Fraction")
            ax.set_ylabel("Test Dice (%)")
            ax.set_title(f"Low-Data Efficiency on {MOD_SHORT[mod]}", fontweight="bold")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(fontsize=7.8, loc="lower right")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_lowdata_chg_vs_lora.png", dpi=200)
        plt.close(fig)

    print(f"Saved all publication figures to {fig_dir}", flush=True)


def run_stage_lowdata_only(device: str):
    """Resume Section 4 (Low-Data CHG-200 vs LoRA-r4) onto already-saved results.json."""
    t_start = time.time()
    res_path = OUT_DIR / "results.json"
    summary = json.loads(res_path.read_text(encoding="utf-8"))
    pretrain_path = REPO.parent / "SegMoTE-assets" / "checkpoints" / "segmote.pth"
    model = build_model(pretrain_path, device)
    summary["low_data_chg_vs_lora"] = {}

    print("\n=== 4. Low-Data Parameter Efficiency: Full-200 CHG (200 params) vs LoRA ===", flush=True)
    for mod in ("BUSI", "Kvasir"):
        tr_s, va_s, te_s = load_modality_splits(mod)
        reset_all_gates(model)
        base_per_img = {}
        for ptype in ("gt_bbox", "noisy_bbox"):
            ev, _ = evaluate_model(model, te_s, device, prompt_type=ptype, use_cached_emb=False, batch_size=8)
            base_per_img[ptype] = ev["per_image_dice"]

        summary["low_data_chg_vs_lora"][mod] = {}
        full_tr = list(tr_s)
        for frac in (0.10, 0.25, 0.50, 1.00):
            rng_f = random.Random(42)
            sub_tr = list(full_tr)
            rng_f.shuffle(sub_tr)
            n_sub = max(16, int(round(len(full_tr) * frac)))
            sub_tr = sub_tr[:n_sub]

            fit_c = train_chg_config(
                model, sub_tr, va_s, device,
                encoder_gates=True, decoder_scope="decoder_all_56",
                soft_routing_temp=0.05, lr_encoder=0.005, lr_decoder=0.008,
                epochs=6, batch_size=4, max_steps_per_epoch=120, seed=42,
            )
            fit_c.pop("state_dict")
            ev_chg_gt, _ = evaluate_model(model, te_s, device, prompt_type="gt_bbox", use_cached_emb=False, batch_size=8)
            ev_chg_nb, _ = evaluate_model(model, te_s, device, prompt_type="noisy_bbox", use_cached_emb=False, batch_size=8)

            lora_res = train_eval_lora(model, sub_tr, va_s, te_s, base_per_img, device, rank=4, epochs=6, batch_size=4, seed=42)

            key = f"{int(frac * 100)}pct"
            summary["low_data_chg_vs_lora"][mod][key] = {
                "n_train": n_sub,
                "chg_200": {
                    "num_params": 200,
                    "gt_bbox": {"dice": ev_chg_gt["dice"], "vs_base": paired_bootstrap_ci(ev_chg_gt["per_image_dice"], base_per_img["gt_bbox"])},
                    "noisy_bbox": {"dice": ev_chg_nb["dice"], "vs_base": paired_bootstrap_ci(ev_chg_nb["per_image_dice"], base_per_img["noisy_bbox"])},
                },
                "lora_r4": lora_res,
            }
            print(
                f"  [{mod:6s}] {key:4s} (n={n_sub:3d}) | CHG-200: gt={ev_chg_gt['dice']:.4f} noisy={ev_chg_nb['dice']:.4f} | "
                f"LoRA-r4 ({lora_res['num_params']}p): gt={lora_res['gt_bbox']['dice']:.4f} noisy={lora_res['noisy_bbox']['dice']:.4f}",
                flush=True,
            )
        save_json(res_path, summary)
    print(f"\n=== LOW-DATA COMPARISON COMPLETED in {(time.time() - t_start)/60:.1f} min! ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("single", "cross_and_joint", "lowdata", "plot"))
    parser.add_argument("--modality", default=None, choices=MODALITIES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)

    if args.stage == "single":
        if not args.modality:
            parser.error("--modality is required for --stage single")
        run_stage_single(args.modality, args.device)
    elif args.stage == "cross_and_joint":
        run_stage_cross_and_joint(args.device)
    elif args.stage == "lowdata":
        run_stage_lowdata_only(args.device)
    elif args.stage == "plot":
        run_stage_plot()


if __name__ == "__main__":
    main()
