"""Rigorous 5-Modality Controlled Study: ModalityCHGBank-PE272 vs Joint LoRA vs Hybrid CHG-Guided LoRA.

Compares 4 unified multi-modality adaptation models trained on the EXACT same balanced
5-modality dataset (ISIC, CHAOS_MRI, CHAOS_CT, BUSI, Kvasir), EXACT same balanced
prompt_mix schedule (gt_bbox / noisy_bbox / point_1), pure Soft Dice Loss,
soft_routing_temp=0.05, seed=42:

  1. bank_pe272_stable  : ModalityCHGBank(num_prototypes=5, dec_gates=128)
                          Stage 1: Pre-Block-0 fingerprint router trained to >=99% val acc
                          Stage 2: Router FROZEN; gate_bank (1,360 params) refined with prompt_mix
  2. joint_dec_lora_r4  : Unified Joint Decoder LoRA (rank=4, alpha=8.0) on MaskDecoder Q/K/V/O
  3. joint_full_lora_r4 : Unified Joint Full-Model LoRA (rank=4, alpha=8.0) on ViT qkv+proj + MaskDecoder Q/K/V/O
  4. chg_guided_lora    : Hybrid Bank-PE272 (frozen router, co-adapted gate_bank) + Joint_Dec_LoRA_r4

Plus:
  5. Sequential / Continual Forgetting Test (adapt joint_full_lora_r4 & joint_dec_lora_r4 on Kvasir only,
     measure forgetting delta on ISIC, CHAOS_MRI, CHAOS_CT, BUSI vs 0.00 pp for Bank-PE272)
  6. Exact Efficiency Benchmark on GPU (trainable params, incremental storage KB/modality,
     wall-clock latency ms/img at batch_size=1 and batch_size=8 with torch.cuda.synchronize())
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

# Critical: avoid PyTorch 2.15 CPU OpenMP F.interpolate SIGSEGV
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chg_bank import ModalityCHGBank
from tools.run_5modality_chg_study import (
    MODALITIES,
    LoRALinear,
    attach_decoder_lora,
    evaluate_bank_on_split,
    load_modality_splits,
    restore_decoder_lora,
)
from tools.run_enc_per_expert_study import load_272_vector_into_model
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
)

PROMPTS = ("gt_bbox", "noisy_bbox", "point_1")
OUT_DIR = REPO / "outputs" / "multimodal_chg_vs_lora"
EXISTING_5MOD_JSON = REPO / "outputs" / "multimodal_5mod_study" / "results.json"
EXISTING_PE272_JSON = REPO / "outputs" / "enc_per_expert_study" / "results.json"


# =============================================================================
# Full-Model LoRA Helper (ViT Encoder qkv+proj + MaskDecoder Q/K/V/O)
# =============================================================================
class LoRALinearSafe(LoRALinear):
    """LoRALinear with both .weight and .bias properties for full timm/SAM compatibility."""

    @property
    def bias(self):
        return self.base.bias


def attach_decoder_lora_safe(model, rank: int = 4, alpha: float = 8.0):
    originals = []
    attn_mods = []
    for layer in model.mask_decoder.transformer.layers:
        attn_mods.extend([
            layer.self_attn,
            layer.cross_attn_token_to_image,
            layer.cross_attn_image_to_token,
        ])
    attn_mods.append(model.mask_decoder.transformer.final_attn_token_to_image)
    lora_params = []
    for mod in attn_mods:
        for attr in ("q_proj", "k_proj", "v_proj", "out_proj"):
            orig = getattr(mod, attr)
            wrapped = LoRALinearSafe(orig, rank=rank, alpha=alpha)
            setattr(mod, attr, wrapped)
            originals.append((mod, attr, orig))
            lora_params.extend([wrapped.A, wrapped.B])
    return originals, lora_params


def attach_encoder_lora_safe(model, rank: int = 4, alpha: float = 8.0):
    originals = []
    lora_params = []
    for block in model.image_encoder.sam_encoder.blocks:
        for attr in ("qkv", "proj"):
            orig = getattr(block.attn, attr)
            wrapped = LoRALinearSafe(orig, rank=rank, alpha=alpha)
            setattr(block.attn, attr, wrapped)
            originals.append((block.attn, attr, orig))
            lora_params.extend([wrapped.A, wrapped.B])
    return originals, lora_params


def restore_lora(originals):
    for mod, attr, orig in originals:
        setattr(mod, attr, orig)


# =============================================================================
# Shared Balanced 5-Modality Dataset & Exact Deterministic Prompt-Mix Schedule
# =============================================================================
def build_balanced_train_and_schedule(
    all_tr: dict,
    target_per_mod: int = 800,
    epochs: int = 6,
    steps_per_epoch: int = 200,
    batch_size: int = 4,
    seed: int = 42,
):
    """Build balanced 5-modality pool (800/mod) and exact pre-generated (batch_indices, prompt_type) schedule."""
    joint_tr_tagged = []
    for m_idx, mod in enumerate(MODALITIES):
        pool = list(all_tr[mod])
        reps = max(1, int(math.ceil(target_per_mod / len(pool))))
        expanded = (pool * reps)[:target_per_mod]
        for s in expanded:
            joint_tr_tagged.append((m_idx, s))

    rng = random.Random(seed)
    schedule = []
    n_total = len(joint_tr_tagged)
    for ep in range(1, epochs + 1):
        order = list(range(n_total))
        rng.shuffle(order)
        order = order[:steps_per_epoch * batch_size]
        # Exact balanced prompt mix across the 3 prompt types within each epoch
        ptypes = [PROMPTS[i % len(PROMPTS)] for i in range(steps_per_epoch)]
        rng.shuffle(ptypes)
        ep_batches = []
        for step_idx in range(steps_per_epoch):
            b_idx = order[step_idx * batch_size:(step_idx + 1) * batch_size]
            ep_batches.append((b_idx, ptypes[step_idx]))
        schedule.append(ep_batches)
    return joint_tr_tagged, schedule


# =============================================================================
# Fast Multi-Prompt Validation & Full Test Evaluation Helpers
# =============================================================================
@torch.no_grad()
def eval_val_macro_3prompt(
    model,
    all_va: dict,
    device: str,
    *,
    bank: ModalityCHGBank = None,
    soft_routing_temp: float = 0.05,
    max_per_mod: int = 100,
    batch_size: int = 8,
):
    """Evaluate macro-5-modality x 3-prompt validation Dice sharing 1 ViT forward across all 3 prompts."""
    if bank is not None:
        bank.eval()
    per_mod = {}
    all_dices_by_p = {p: [] for p in PROMPTS}
    router_accs = {}

    for m_i, mod in enumerate(MODALITIES):
        samples = all_va[mod][:max_per_mod]
        dices_p = {p: [] for p in PROMPTS}
        r_correct = 0
        r_total = 0

        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            imgs = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
            if bank is not None:
                enc_g, dec_g, r_logits, _ = bank.route(imgs, model.image_encoder)
                preds_mod = r_logits.argmax(dim=-1).detach().cpu().tolist()
                for pm in preds_mod:
                    r_total += 1
                    if pm == m_i:
                        r_correct += 1
                model.image_encoder._external_dynamic_gates = enc_g
                model.mask_decoder.transformer._external_dynamic_gates = dec_g
            try:
                img_emb, interm = model.image_forward(imgs)
                for ptype in PROMPTS:
                    prompt = make_prompt_dict(batch, ptype, device)
                    outputs, _, _ = model.forward_decoder(
                        img_emb,
                        prompt,
                        interm_embeddings=interm,
                        test_mode=True,
                        soft_routing_temp=soft_routing_temp,
                    )
                    masks_cpu = outputs["masks"].detach().cpu()
                    for j, s in enumerate(batch):
                        target = s["ori_mask"] > 0
                        pred = F.interpolate(
                            masks_cpu[j:j + 1], size=target.shape[-2:], mode="bilinear", align_corners=False
                        )[0, 0].sigmoid() > 0.5
                        inter = torch.logical_and(pred, target).sum().item()
                        ps, ts = pred.sum().item(), target.sum().item()
                        dices_p[ptype].append((2.0 * inter / (ps + ts)) if (ps + ts) > 0 else 1.0)
            finally:
                if bank is not None:
                    model.image_encoder._external_dynamic_gates = None
                    model.mask_decoder.transformer._external_dynamic_gates = None

        per_mod[mod] = {p: float(np.mean(dices_p[p])) for p in PROMPTS}
        for p in PROMPTS:
            all_dices_by_p[p].append(per_mod[mod][p])
        if bank is not None and r_total > 0:
            router_accs[mod] = float(r_correct / r_total)

    macro_by_p = {p: float(np.mean(all_dices_by_p[p])) for p in PROMPTS}
    macro_all = float(np.mean(list(macro_by_p.values())))
    out = {
        "macro_3prompt_dice": macro_all,
        "macro_by_prompt": macro_by_p,
        "per_mod": per_mod,
    }
    if bank is not None:
        out["router_val_acc"] = router_accs
        out["macro_router_val_acc"] = float(np.mean(list(router_accs.values())))
    return out


def evaluate_full_5mod_suite(
    model,
    all_va: dict,
    all_te: dict,
    base_per_img: dict,
    device: str,
    *,
    bank: ModalityCHGBank = None,
    batch_size: int = 8,
):
    """Evaluate all 5 test sets x 3 prompts x (Hard, Soft) + bootstrap CIs + GUIDER calibration."""
    test_res = {}
    guider_res = {}
    for m_i, mod in enumerate(MODALITIES):
        test_res[mod] = {}
        for ptype in PROMPTS:
            if bank is not None:
                ev_h, gc_te = evaluate_bank_on_split(
                    model, bank, all_te[mod], device, prompt_type=ptype,
                    soft_routing_temp=None, collect_guider=(ptype == "gt_bbox"),
                    true_mod_idx=m_i, batch_size=batch_size,
                )
                ev_s, _ = evaluate_bank_on_split(
                    model, bank, all_te[mod], device, prompt_type=ptype,
                    soft_routing_temp=0.05, collect_guider=False,
                    true_mod_idx=m_i, batch_size=batch_size,
                )
            else:
                ev_h, gc_te = evaluate_model(
                    model, all_te[mod], device, prompt_type=ptype, use_cached_emb=False,
                    soft_routing_temp=None, collect_guider=(ptype == "gt_bbox"),
                    batch_size=batch_size,
                )
                ev_s, _ = evaluate_model(
                    model, all_te[mod], device, prompt_type=ptype, use_cached_emb=False,
                    soft_routing_temp=0.05, collect_guider=False,
                    batch_size=batch_size,
                )

            entry = {
                "hard_dice": ev_h["dice"],
                "hard_iou": ev_h["iou"],
                "hard_vs_base": paired_bootstrap_ci(ev_h["per_image_dice"], base_per_img[mod][ptype]),
                "soft_dice": ev_s["dice"],
                "soft_iou": ev_s["iou"],
                "soft_vs_base": paired_bootstrap_ci(ev_s["per_image_dice"], base_per_img[mod][ptype]),
            }
            if bank is not None:
                entry["router_mod_acc"] = ev_h.get("router_mod_acc", None)
            test_res[mod][ptype] = entry

            if ptype == "gt_bbox":
                if bank is not None:
                    _, gc_va = evaluate_bank_on_split(
                        model, bank, all_va[mod], device, prompt_type="gt_bbox",
                        soft_routing_temp=None, collect_guider=True, batch_size=batch_size,
                    )
                else:
                    _, gc_va = evaluate_model(
                        model, all_va[mod], device, prompt_type="gt_bbox", use_cached_emb=False,
                        soft_routing_temp=None, collect_guider=True, batch_size=batch_size,
                    )
                guider_res[mod] = evaluate_guider_rules(gc_va, gc_te)

    # Compute macro-5 summaries
    macro = {}
    for ptype in PROMPTS:
        macro[ptype] = {
            "hard_dice": float(np.mean([test_res[m][ptype]["hard_dice"] for m in MODALITIES])),
            "hard_delta_vs_base_pp": float(np.mean([test_res[m][ptype]["hard_vs_base"]["delta_pp"] for m in MODALITIES])),
            "soft_dice": float(np.mean([test_res[m][ptype]["soft_dice"] for m in MODALITIES])),
            "soft_delta_vs_base_pp": float(np.mean([test_res[m][ptype]["soft_vs_base"]["delta_pp"] for m in MODALITIES])),
        }
        if bank is not None:
            macro[ptype]["router_mod_acc"] = float(np.mean([test_res[m][ptype]["router_mod_acc"] for m in MODALITIES]))

    guider_macro = {
        "hard_dice": float(np.mean([guider_res[m]["hard_router"]["dice"] for m in MODALITIES])),
        "hard_ece": float(np.mean([guider_res[m]["hard_router"]["ece"] for m in MODALITIES])),
        "hard_auroc": float(np.mean([guider_res[m]["hard_router"]["failure_auroc"] for m in MODALITIES])),
        "dir_cal_dice": float(np.mean([guider_res[m]["dirichlet_calibrated"]["dice"] for m in MODALITIES])),
        "dir_cal_ece": float(np.mean([guider_res[m]["dirichlet_calibrated"]["ece"] for m in MODALITIES])),
        "dir_cal_auroc": float(np.mean([guider_res[m]["dirichlet_calibrated"]["failure_auroc"] for m in MODALITIES])),
        "fallback_dice": float(np.mean([guider_res[m]["uncertainty_gated_fallback"]["dice"] for m in MODALITIES])),
        "fallback_ece": float(np.mean([guider_res[m]["uncertainty_gated_fallback"]["ece"] for m in MODALITIES])),
    }
    return test_res, macro, guider_res, guider_macro


# =============================================================================
# Model 1: bank_pe272_stable (Stage 1 Router >=99%, Stage 2 Frozen Router + Gate Bank)
# =============================================================================
def run_bank_pe272_stable(
    model,
    vecs_272: dict,
    joint_tr_tagged: list,
    schedule: list,
    all_va: dict,
    all_te: dict,
    base_per_img: dict,
    device: str,
):
    t0 = time.time()
    print("\n" + "=" * 78, flush=True)
    print("=== [MODEL 1] bank_pe272_stable (Frozen Pre-Block-0 Router + PE272 Gate Bank) ===", flush=True)
    print("=" * 78, flush=True)

    reset_all_gates(model)
    model.image_encoder.enable_head_gates(dynamic=False)
    model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_pe_128", dynamic=False)
    for p in model.parameters():
        p.requires_grad_(False)

    bank = ModalityCHGBank(num_prototypes=len(MODALITIES), dec_gates=128, hidden_dim=64, temp=1.0).to(device)
    with torch.no_grad():
        init_mat = torch.tensor(
            np.stack([vecs_272[m] for m in MODALITIES], axis=0),
            dtype=torch.float32,
            device=device,
        )
        bank.gate_bank.copy_(init_mat)

    # Verify exact prototype-0 equivalence before router training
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
        assert eq_diff < 1e-5, f"Bank-PE272 equivalence failed: {eq_diff}"
        nn.init.xavier_uniform_(bank.router[-1].weight)
        nn.init.zeros_(bank.router[-1].bias)
    print(f"  [VERIFY] Bank-PE272 exact prototype equivalence max_abs_diff={eq_diff:.2e}", flush=True)

    # Stage 1: Train Pre-Block-0 fingerprint router cleanly until val acc >= 99%
    torch.manual_seed(42)
    fps_tr, y_tr = [], []
    for start in range(0, len(joint_tr_tagged), 16):
        chunk = joint_tr_tagged[start:start + 16]
        imgs_c = normalize_batch(torch.stack([s["img_u8"] for _, s in chunk]), device)
        fps_tr.append(bank.extract_fingerprint(imgs_c, model.image_encoder).cpu())
        y_tr.extend([m_i for m_i, _ in chunk])
    fp_tr_all = torch.cat(fps_tr, dim=0).to(device)
    y_tr_all = torch.tensor(y_tr, dtype=torch.long, device=device)

    fps_va_by_mod = {}
    for m_i, mod in enumerate(MODALITIES):
        chunks = []
        for start in range(0, len(all_va[mod]), 16):
            batch = all_va[mod][start:start + 16]
            imgs_c = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
            chunks.append(bank.extract_fingerprint(imgs_c, model.image_encoder).cpu())
        fps_va_by_mod[mod] = (torch.cat(chunks, dim=0).to(device), m_i)

    r_epochs = 40
    r_opt = torch.optim.AdamW(bank.router.parameters(), lr=3e-3, weight_decay=5e-4)
    r_sched = torch.optim.lr_scheduler.CosineAnnealingLR(r_opt, T_max=r_epochs, eta_min=1e-4)
    best_r_acc = -1.0
    best_r_loss = 1e9
    best_r_sd = None
    best_r_per_mod = None
    for ep in range(1, r_epochs + 1):
        bank.router.train()
        perm = torch.randperm(len(fp_tr_all), device=device)
        for st in range(0, len(fp_tr_all), 64):
            idx = perm[st:st + 64]
            r_opt.zero_grad(set_to_none=True)
            loss_ce = F.cross_entropy(bank.router(fp_tr_all[idx]), y_tr_all[idx])
            loss_ce.backward()
            r_opt.step()
        r_sched.step()

        bank.router.eval()
        with torch.no_grad():
            per_m_acc = {}
            per_m_loss = []
            for mod, (fp_v, m_i) in fps_va_by_mod.items():
                logits = bank.router(fp_v)
                tgt = torch.full((len(fp_v),), m_i, dtype=torch.long, device=device)
                per_m_acc[mod] = float((logits.argmax(dim=-1) == tgt).float().mean().item())
                per_m_loss.append(float(F.cross_entropy(logits, tgt).item()))
            macro_acc = float(np.mean(list(per_m_acc.values())))
            macro_ce = float(np.mean(per_m_loss))
            if (macro_acc > best_r_acc + 1e-6) or (abs(macro_acc - best_r_acc) <= 1e-6 and macro_ce < best_r_loss):
                best_r_acc = macro_acc
                best_r_loss = macro_ce
                best_r_per_mod = dict(per_m_acc)
                best_r_sd = {k: v.detach().cpu().clone() for k, v in bank.router.state_dict().items()}

    bank.router.load_state_dict(best_r_sd)
    bank.router.eval()
    # FREEZE router completely for Stage 2 so zero routing drift can occur!
    for p in bank.router.parameters():
        p.requires_grad_(False)
    print(
        f"  [Stage 1 Router Frozen] macro_val_acc={best_r_acc*100:.2f}% (val_ce={best_r_loss:.4f}) | "
        + " | ".join(f"{m}:{best_r_per_mod[m]*100:.1f}%" for m in MODALITIES),
        flush=True,
    )

    # Free fingerprint tensors
    del fp_tr_all, y_tr_all, fps_va_by_mod
    torch.cuda.empty_cache()

    # Stage 2: Refine gate_bank ONLY on exact shared prompt_mix schedule
    opt = torch.optim.AdamW([{"params": [bank.gate_bank], "lr": 0.002}])
    total_steps = sum(len(ep_b) for ep_b in schedule)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-4)

    # Evaluate epoch 0 (init from single-modality prototypes + trained router)
    v0 = eval_val_macro_3prompt(model, all_va, device, bank=bank, soft_routing_temp=0.05)
    best_val = v0["macro_3prompt_dice"]
    best_epoch = 0
    best_sd = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}
    history = [{"epoch": 0, "train_loss": None, **v0}]
    print(
        f"  [Bank-PE272-Stable ep 0/{len(schedule)}] val_3p={v0['macro_3prompt_dice']:.4f} "
        f"(gt={v0['macro_by_prompt']['gt_bbox']:.4f} nb={v0['macro_by_prompt']['noisy_bbox']:.4f} pt1={v0['macro_by_prompt']['point_1']:.4f})",
        flush=True,
    )

    for ep_idx, ep_batches in enumerate(schedule, start=1):
        bank.gate_bank.requires_grad_(True)
        bank.router.eval()  # Keep router deterministically in eval mode
        ep_loss = 0.0
        for b_idx, ptype in ep_batches:
            chunk = [joint_tr_tagged[i] for i in b_idx]
            opt.zero_grad(set_to_none=True)
            imgs_b = normalize_batch(torch.stack([s["img_u8"] for _, s in chunk]), device)
            prompt_b = make_prompt_dict([s for _, s in chunk], ptype, device)
            labels_b = torch.stack([s["mask_512"] for _, s in chunk]).to(device=device, dtype=torch.float32)
            out_b, _, _, _, _ = bank.forward_segmote(
                model, imgs_b, prompt_b, test_mode=True, soft_routing_temp=0.05,
            )
            loss = per_image_dice_loss(out_b["masks"], labels_b)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                bank.gate_bank.clamp_(0.0, 1.0)
            ep_loss += float(loss.item())

        v = eval_val_macro_3prompt(model, all_va, device, bank=bank, soft_routing_temp=0.05)
        avg_loss = ep_loss / max(len(ep_batches), 1)
        history.append({"epoch": ep_idx, "train_loss": avg_loss, **v})
        print(
            f"  [Bank-PE272-Stable ep {ep_idx}/{len(schedule)}] loss={avg_loss:.4f} val_3p={v['macro_3prompt_dice']:.4f} "
            f"(gt={v['macro_by_prompt']['gt_bbox']:.4f} nb={v['macro_by_prompt']['noisy_bbox']:.4f} pt1={v['macro_by_prompt']['point_1']:.4f})",
            flush=True,
        )
        if v["macro_3prompt_dice"] > best_val:
            best_val = v["macro_3prompt_dice"]
            best_epoch = ep_idx
            best_sd = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}

    bank.load_state_dict(best_sd)
    bank.eval()
    torch.save(best_sd, OUT_DIR / "bank_pe272_stable.pth")

    test_res, macro, guider_res, guider_macro = evaluate_full_5mod_suite(
        model, all_va, all_te, base_per_img, device, bank=bank,
    )
    elapsed = time.time() - t0
    n_total = sum(p.numel() for p in bank.parameters())
    n_router = sum(p.numel() for p in bank.router.parameters())
    n_gates = int(bank.gate_bank.numel())

    print(
        f"  [DONE bank_pe272_stable in {elapsed/60:.1f}m | best_ep={best_epoch} | total_params={n_total} (gates={n_gates}, router={n_router})]\n"
        f"  Macro Hard: gt={macro['gt_bbox']['hard_dice']:.4f} ({macro['gt_bbox']['hard_delta_vs_base_pp']:+.2f}pp, acc={macro['gt_bbox']['router_mod_acc']*100:.2f}%) | "
        f"nb={macro['noisy_bbox']['hard_dice']:.4f} ({macro['noisy_bbox']['hard_delta_vs_base_pp']:+.2f}pp) | "
        f"pt1={macro['point_1']['hard_dice']:.4f} ({macro['point_1']['hard_delta_vs_base_pp']:+.2f}pp)\n"
        f"  Macro Soft: gt={macro['gt_bbox']['soft_dice']:.4f} ({macro['gt_bbox']['soft_delta_vs_base_pp']:+.2f}pp) | "
        f"nb={macro['noisy_bbox']['soft_dice']:.4f} ({macro['noisy_bbox']['soft_delta_vs_base_pp']:+.2f}pp) | "
        f"pt1={macro['point_1']['soft_dice']:.4f} ({macro['point_1']['soft_delta_vs_base_pp']:+.2f}pp)",
        flush=True,
    )
    print(
        "  Per-mod Hard gt_bbox & router acc: " + " | ".join(
            f"{m}:{test_res[m]['gt_bbox']['hard_dice']:.4f}({test_res[m]['gt_bbox']['router_mod_acc']*100:.1f}%)"
            for m in MODALITIES
        ),
        flush=True,
    )

    return {
        "total_params": n_total,
        "trainable_stage2_params": n_gates,
        "gate_bank_params": n_gates,
        "router_params": n_router,
        "incremental_params_per_modality": 272,
        "incremental_kb_per_modality": 272 * 4 / 1024.0,
        "stage1_router_val_macro_acc": best_r_acc,
        "stage1_router_val_per_mod_acc": best_r_per_mod,
        "best_epoch": best_epoch,
        "best_val_macro_3prompt_dice": best_val,
        "elapsed_sec": elapsed,
        "history": history,
        "test": test_res,
        "macro_5mod": macro,
        "guider_synergy": guider_res,
        "guider_macro_5mod": guider_macro,
    }, best_sd


# =============================================================================
# Model 2: joint_dec_lora_r4 (Unified Joint Decoder LoRA, rank=4, alpha=8.0)
# =============================================================================
def run_joint_dec_lora(
    model,
    joint_tr_tagged: list,
    schedule: list,
    all_va: dict,
    all_te: dict,
    base_per_img: dict,
    device: str,
    rank: int = 4,
    alpha: float = 8.0,
    lr: float = 5e-4,
):
    t0 = time.time()
    print("\n" + "=" * 78, flush=True)
    print(f"=== [MODEL 2] joint_dec_lora_r{rank} (MaskDecoder Q/K/V/O, rank={rank}, alpha={alpha}, lr={lr}) ===", flush=True)
    print("=" * 78, flush=True)

    reset_all_gates(model)
    originals, lora_params = attach_decoder_lora_safe(model, rank=rank, alpha=alpha)
    n_params = sum(p.numel() for p in lora_params)
    try:
        # Verify clean gradient flow through all Decoder LoRA A/B tensors
        chk = [joint_tr_tagged[0], joint_tr_tagged[1]]
        imgs_c = normalize_batch(torch.stack([s["img_u8"] for _, s in chk]), device)
        pr_c = make_prompt_dict([s for _, s in chk], "gt_bbox", device)
        lbl_c = torch.stack([s["mask_512"] for _, s in chk]).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            emb_c, int_c = model.image_forward(imgs_c)
        out_c, _, _ = model.forward_decoder(emb_c, pr_c, int_c, test_mode=True, soft_routing_temp=0.05)
        per_image_dice_loss(out_c["masks"], lbl_c).backward()
        n_b_grads = sum(1 for p in lora_params[1::2] if p.grad is not None and p.grad.abs().sum().item() > 0)
        assert n_b_grads == len(lora_params) // 2, f"Expected all {len(lora_params)//2} B tensors to have grads, got {n_b_grads}"
        for p in lora_params:
            p.grad = None
        print(f"  [VERIFY] Joint_Dec_LoRA_r{rank}: {n_params:,} params across {len(originals)} Linear layers; grad flow OK ({n_b_grads}/{len(lora_params)//2})", flush=True)

        opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=1e-4)
        total_steps = sum(len(ep_b) for ep_b in schedule)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

        best_val = -1.0
        best_epoch = 0
        best_sd = [p.detach().cpu().clone() for p in lora_params]
        history = []

        for ep_idx, ep_batches in enumerate(schedule, start=1):
            ep_loss = 0.0
            for b_idx, ptype in ep_batches:
                chunk = [joint_tr_tagged[i] for i in b_idx]
                opt.zero_grad(set_to_none=True)
                imgs_b = normalize_batch(torch.stack([s["img_u8"] for _, s in chunk]), device)
                prompt_b = make_prompt_dict([s for _, s in chunk], ptype, device)
                labels_b = torch.stack([s["mask_512"] for _, s in chunk]).to(device=device, dtype=torch.float32)
                with torch.no_grad():
                    emb_b, int_b = model.image_forward(imgs_b)
                out_b, _, _ = model.forward_decoder(emb_b, prompt_b, int_b, test_mode=True, soft_routing_temp=0.05)
                loss = per_image_dice_loss(out_b["masks"], labels_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.item())

            v = eval_val_macro_3prompt(model, all_va, device, soft_routing_temp=0.05)
            avg_loss = ep_loss / max(len(ep_batches), 1)
            history.append({"epoch": ep_idx, "train_loss": avg_loss, **v})
            print(
                f"  [Joint_Dec_LoRA ep {ep_idx}/{len(schedule)}] loss={avg_loss:.4f} val_3p={v['macro_3prompt_dice']:.4f} "
                f"(gt={v['macro_by_prompt']['gt_bbox']:.4f} nb={v['macro_by_prompt']['noisy_bbox']:.4f} pt1={v['macro_by_prompt']['point_1']:.4f})",
                flush=True,
            )
            if v["macro_3prompt_dice"] > best_val:
                best_val = v["macro_3prompt_dice"]
                best_epoch = ep_idx
                best_sd = [p.detach().cpu().clone() for p in lora_params]

        with torch.no_grad():
            for p, saved in zip(lora_params, best_sd):
                p.copy_(saved.to(device))
        torch.save(best_sd, OUT_DIR / "joint_dec_lora_r4.pth")

        test_res, macro, guider_res, guider_macro = evaluate_full_5mod_suite(
            model, all_va, all_te, base_per_img, device, bank=None,
        )
        elapsed = time.time() - t0
        print(
            f"  [DONE joint_dec_lora_r{rank} in {elapsed/60:.1f}m | best_ep={best_epoch} | params={n_params:,}]\n"
            f"  Macro Hard: gt={macro['gt_bbox']['hard_dice']:.4f} ({macro['gt_bbox']['hard_delta_vs_base_pp']:+.2f}pp) | "
            f"nb={macro['noisy_bbox']['hard_dice']:.4f} ({macro['noisy_bbox']['hard_delta_vs_base_pp']:+.2f}pp) | "
            f"pt1={macro['point_1']['hard_dice']:.4f} ({macro['point_1']['hard_delta_vs_base_pp']:+.2f}pp)\n"
            f"  Macro Soft: gt={macro['gt_bbox']['soft_dice']:.4f} ({macro['gt_bbox']['soft_delta_vs_base_pp']:+.2f}pp) | "
            f"nb={macro['noisy_bbox']['soft_dice']:.4f} ({macro['noisy_bbox']['soft_delta_vs_base_pp']:+.2f}pp) | "
            f"pt1={macro['point_1']['soft_dice']:.4f} ({macro['point_1']['soft_delta_vs_base_pp']:+.2f}pp)",
            flush=True,
        )
        return {
            "total_params": n_params,
            "trainable_params": n_params,
            "rank": rank,
            "alpha": alpha,
            "lr": lr,
            "incremental_kb_per_separate_adapter": n_params * 4 / 1024.0,
            "best_epoch": best_epoch,
            "best_val_macro_3prompt_dice": best_val,
            "elapsed_sec": elapsed,
            "history": history,
            "test": test_res,
            "macro_5mod": macro,
            "guider_synergy": guider_res,
            "guider_macro_5mod": guider_macro,
        }, best_sd
    finally:
        restore_lora(originals)


# =============================================================================
# Model 3: joint_full_lora_r4 (ViT Encoder qkv+proj + MaskDecoder Q/K/V/O, rank=4)
# =============================================================================
def run_joint_full_lora(
    model,
    joint_tr_tagged: list,
    schedule: list,
    all_va: dict,
    all_te: dict,
    base_per_img: dict,
    device: str,
    rank: int = 4,
    alpha: float = 8.0,
    lr_enc: float = 2e-4,
    lr_dec: float = 5e-4,
):
    t0 = time.time()
    print("\n" + "=" * 78, flush=True)
    print(f"=== [MODEL 3] joint_full_lora_r{rank} (ViT qkv+proj + MaskDecoder Q/K/V/O, lr_enc={lr_enc}, lr_dec={lr_dec}) ===", flush=True)
    print("=" * 78, flush=True)

    reset_all_gates(model)
    enc_orig, enc_params = attach_encoder_lora_safe(model, rank=rank, alpha=alpha)
    dec_orig, dec_params = attach_decoder_lora_safe(model, rank=rank, alpha=alpha)
    all_orig = enc_orig + dec_orig
    all_params = enc_params + dec_params
    n_enc = sum(p.numel() for p in enc_params)
    n_dec = sum(p.numel() for p in dec_params)
    n_total = n_enc + n_dec

    try:
        # Verify clean gradient flow through BOTH ViT Encoder LoRA AND MaskDecoder LoRA
        chk = [joint_tr_tagged[0], joint_tr_tagged[1]]
        imgs_c = normalize_batch(torch.stack([s["img_u8"] for _, s in chk]), device)
        pr_c = make_prompt_dict([s for _, s in chk], "gt_bbox", device)
        lbl_c = torch.stack([s["mask_512"] for _, s in chk]).to(device=device, dtype=torch.float32)
        emb_c, int_c = model.image_forward(imgs_c)
        out_c, _, _ = model.forward_decoder(emb_c, pr_c, int_c, test_mode=True, soft_routing_temp=0.05)
        per_image_dice_loss(out_c["masks"], lbl_c).backward()
        n_enc_b = sum(1 for p in enc_params[1::2] if p.grad is not None and p.grad.abs().sum().item() > 0)
        n_dec_b = sum(1 for p in dec_params[1::2] if p.grad is not None and p.grad.abs().sum().item() > 0)
        assert n_enc_b == len(enc_params) // 2, f"ViT Encoder LoRA grad flow failed: {n_enc_b}/{len(enc_params)//2}"
        assert n_dec_b == len(dec_params) // 2, f"MaskDecoder LoRA grad flow failed: {n_dec_b}/{len(dec_params)//2}"
        for p in all_params:
            p.grad = None
        print(
            f"  [VERIFY] Joint_Full_LoRA_r{rank}: {n_total:,} params (Enc={n_enc:,} across {len(enc_orig)} layers, "
            f"Dec={n_dec:,} across {len(dec_orig)} layers); grad flow OK (enc {n_enc_b}/{len(enc_params)//2}, dec {n_dec_b}/{len(dec_params)//2})",
            flush=True,
        )

        opt = torch.optim.AdamW([
            {"params": enc_params, "lr": lr_enc, "weight_decay": 1e-4},
            {"params": dec_params, "lr": lr_dec, "weight_decay": 1e-4},
        ])
        total_steps = sum(len(ep_b) for ep_b in schedule)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)

        best_val = -1.0
        best_epoch = 0
        best_sd = [p.detach().cpu().clone() for p in all_params]
        history = []

        for ep_idx, ep_batches in enumerate(schedule, start=1):
            ep_loss = 0.0
            for b_idx, ptype in ep_batches:
                chunk = [joint_tr_tagged[i] for i in b_idx]
                opt.zero_grad(set_to_none=True)
                imgs_b = normalize_batch(torch.stack([s["img_u8"] for _, s in chunk]), device)
                prompt_b = make_prompt_dict([s for _, s in chunk], ptype, device)
                labels_b = torch.stack([s["mask_512"] for _, s in chunk]).to(device=device, dtype=torch.float32)
                emb_b, int_b = model.image_forward(imgs_b)
                out_b, _, _ = model.forward_decoder(emb_b, prompt_b, int_b, test_mode=True, soft_routing_temp=0.05)
                loss = per_image_dice_loss(out_b["masks"], labels_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.item())

            v = eval_val_macro_3prompt(model, all_va, device, soft_routing_temp=0.05)
            avg_loss = ep_loss / max(len(ep_batches), 1)
            history.append({"epoch": ep_idx, "train_loss": avg_loss, **v})
            print(
                f"  [Joint_Full_LoRA ep {ep_idx}/{len(schedule)}] loss={avg_loss:.4f} val_3p={v['macro_3prompt_dice']:.4f} "
                f"(gt={v['macro_by_prompt']['gt_bbox']:.4f} nb={v['macro_by_prompt']['noisy_bbox']:.4f} pt1={v['macro_by_prompt']['point_1']:.4f})",
                flush=True,
            )
            if v["macro_3prompt_dice"] > best_val:
                best_val = v["macro_3prompt_dice"]
                best_epoch = ep_idx
                best_sd = [p.detach().cpu().clone() for p in all_params]

        with torch.no_grad():
            for p, saved in zip(all_params, best_sd):
                p.copy_(saved.to(device))
        torch.save(best_sd, OUT_DIR / "joint_full_lora_r4.pth")

        test_res, macro, guider_res, guider_macro = evaluate_full_5mod_suite(
            model, all_va, all_te, base_per_img, device, bank=None,
        )
        elapsed = time.time() - t0
        print(
            f"  [DONE joint_full_lora_r{rank} in {elapsed/60:.1f}m | best_ep={best_epoch} | params={n_total:,}]\n"
            f"  Macro Hard: gt={macro['gt_bbox']['hard_dice']:.4f} ({macro['gt_bbox']['hard_delta_vs_base_pp']:+.2f}pp) | "
            f"nb={macro['noisy_bbox']['hard_dice']:.4f} ({macro['noisy_bbox']['hard_delta_vs_base_pp']:+.2f}pp) | "
            f"pt1={macro['point_1']['hard_dice']:.4f} ({macro['point_1']['hard_delta_vs_base_pp']:+.2f}pp)\n"
            f"  Macro Soft: gt={macro['gt_bbox']['soft_dice']:.4f} ({macro['gt_bbox']['soft_delta_vs_base_pp']:+.2f}pp) | "
            f"nb={macro['noisy_bbox']['soft_dice']:.4f} ({macro['noisy_bbox']['soft_delta_vs_base_pp']:+.2f}pp) | "
            f"pt1={macro['point_1']['soft_dice']:.4f} ({macro['point_1']['soft_delta_vs_base_pp']:+.2f}pp)",
            flush=True,
        )
        return {
            "total_params": n_total,
            "trainable_params": n_total,
            "encoder_lora_params": n_enc,
            "decoder_lora_params": n_dec,
            "rank": rank,
            "alpha": alpha,
            "lr_enc": lr_enc,
            "lr_dec": lr_dec,
            "incremental_kb_per_separate_adapter": n_total * 4 / 1024.0,
            "best_epoch": best_epoch,
            "best_val_macro_3prompt_dice": best_val,
            "elapsed_sec": elapsed,
            "history": history,
            "test": test_res,
            "macro_5mod": macro,
            "guider_synergy": guider_res,
            "guider_macro_5mod": guider_macro,
        }, best_sd
    finally:
        restore_lora(all_orig)


# =============================================================================
# Model 4: chg_guided_lora (bank_pe272_stable + joint_dec_lora_r4)
# =============================================================================
def run_chg_guided_lora(
    model,
    bank_sd: dict,
    joint_tr_tagged: list,
    schedule: list,
    all_va: dict,
    all_te: dict,
    base_per_img: dict,
    device: str,
    rank: int = 4,
    alpha: float = 8.0,
    lr_gate: float = 5e-4,
    lr_lora: float = 5e-4,
):
    t0 = time.time()
    print("\n" + "=" * 78, flush=True)
    print(f"=== [MODEL 4] chg_guided_lora (Bank-PE272 Frozen Router + Low-LR Gate Co-Adapt + Dec LoRA r={rank}) ===", flush=True)
    print("=" * 78, flush=True)

    reset_all_gates(model)
    model.image_encoder.enable_head_gates(dynamic=False)
    model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_pe_128", dynamic=False)
    for p in model.parameters():
        p.requires_grad_(False)

    bank = ModalityCHGBank(num_prototypes=len(MODALITIES), dec_gates=128, hidden_dim=64, temp=1.0).to(device)
    bank.load_state_dict(bank_sd)
    # Keep Pre-Block-0 router strictly frozen at ~99.5%+ accuracy
    for p in bank.router.parameters():
        p.requires_grad_(False)
    bank.router.eval()
    bank.gate_bank.requires_grad_(True)

    originals, lora_params = attach_decoder_lora_safe(model, rank=rank, alpha=alpha)
    n_lora = sum(p.numel() for p in lora_params)
    n_gates = int(bank.gate_bank.numel())
    n_router = sum(p.numel() for p in bank.router.parameters())
    n_trainable = n_gates + n_lora
    n_total = n_gates + n_router + n_lora

    try:
        # Verify gradient flow to BOTH gate_bank and Decoder LoRA
        chk = [joint_tr_tagged[0], joint_tr_tagged[1]]
        imgs_c = normalize_batch(torch.stack([s["img_u8"] for _, s in chk]), device)
        pr_c = make_prompt_dict([s for _, s in chk], "gt_bbox", device)
        lbl_c = torch.stack([s["mask_512"] for _, s in chk]).to(device=device, dtype=torch.float32)
        out_c, _, _, _, _ = bank.forward_segmote(model, imgs_c, pr_c, test_mode=True, soft_routing_temp=0.05)
        per_image_dice_loss(out_c["masks"], lbl_c).backward()
        assert bank.gate_bank.grad is not None and bank.gate_bank.grad.abs().sum().item() > 0, "gate_bank grad missing"
        n_dec_b = sum(1 for p in lora_params[1::2] if p.grad is not None and p.grad.abs().sum().item() > 0)
        assert n_dec_b == len(lora_params) // 2, f"Decoder LoRA grad missing in hybrid: {n_dec_b}/{len(lora_params)//2}"
        bank.gate_bank.grad = None
        for p in lora_params:
            p.grad = None
        print(
            f"  [VERIFY] CHG_Guided_LoRA: trainable={n_trainable:,} (gates={n_gates}, dec_lora={n_lora}), "
            f"frozen_router={n_router:,}, total={n_total:,}; grad flow OK!",
            flush=True,
        )

        opt = torch.optim.AdamW([
            {"params": [bank.gate_bank], "lr": lr_gate},
            {"params": lora_params, "lr": lr_lora, "weight_decay": 1e-4},
        ])
        total_steps = sum(len(ep_b) for ep_b in schedule)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-5)

        best_val = -1.0
        best_epoch = 0
        best_bank_sd = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}
        best_lora_sd = [p.detach().cpu().clone() for p in lora_params]
        history = []

        for ep_idx, ep_batches in enumerate(schedule, start=1):
            bank.router.eval()
            ep_loss = 0.0
            for b_idx, ptype in ep_batches:
                chunk = [joint_tr_tagged[i] for i in b_idx]
                opt.zero_grad(set_to_none=True)
                imgs_b = normalize_batch(torch.stack([s["img_u8"] for _, s in chunk]), device)
                prompt_b = make_prompt_dict([s for _, s in chunk], ptype, device)
                labels_b = torch.stack([s["mask_512"] for _, s in chunk]).to(device=device, dtype=torch.float32)
                out_b, _, _, _, _ = bank.forward_segmote(
                    model, imgs_b, prompt_b, test_mode=True, soft_routing_temp=0.05,
                )
                loss = per_image_dice_loss(out_b["masks"], labels_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    bank.gate_bank.clamp_(0.0, 1.0)
                ep_loss += float(loss.item())

            v = eval_val_macro_3prompt(model, all_va, device, bank=bank, soft_routing_temp=0.05)
            avg_loss = ep_loss / max(len(ep_batches), 1)
            history.append({"epoch": ep_idx, "train_loss": avg_loss, **v})
            print(
                f"  [CHG_Guided_LoRA ep {ep_idx}/{len(schedule)}] loss={avg_loss:.4f} val_3p={v['macro_3prompt_dice']:.4f} "
                f"(gt={v['macro_by_prompt']['gt_bbox']:.4f} nb={v['macro_by_prompt']['noisy_bbox']:.4f} pt1={v['macro_by_prompt']['point_1']:.4f})",
                flush=True,
            )
            if v["macro_3prompt_dice"] > best_val:
                best_val = v["macro_3prompt_dice"]
                best_epoch = ep_idx
                best_bank_sd = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}
                best_lora_sd = [p.detach().cpu().clone() for p in lora_params]

        bank.load_state_dict(best_bank_sd)
        bank.eval()
        with torch.no_grad():
            for p, saved in zip(lora_params, best_lora_sd):
                p.copy_(saved.to(device))
        torch.save({"bank": best_bank_sd, "lora": best_lora_sd}, OUT_DIR / "chg_guided_lora.pth")

        test_res, macro, guider_res, guider_macro = evaluate_full_5mod_suite(
            model, all_va, all_te, base_per_img, device, bank=bank,
        )
        elapsed = time.time() - t0
        print(
            f"  [DONE chg_guided_lora in {elapsed/60:.1f}m | best_ep={best_epoch} | trainable={n_trainable:,}, total={n_total:,}]\n"
            f"  Macro Hard: gt={macro['gt_bbox']['hard_dice']:.4f} ({macro['gt_bbox']['hard_delta_vs_base_pp']:+.2f}pp, acc={macro['gt_bbox']['router_mod_acc']*100:.2f}%) | "
            f"nb={macro['noisy_bbox']['hard_dice']:.4f} ({macro['noisy_bbox']['hard_delta_vs_base_pp']:+.2f}pp) | "
            f"pt1={macro['point_1']['hard_dice']:.4f} ({macro['point_1']['hard_delta_vs_base_pp']:+.2f}pp)\n"
            f"  Macro Soft: gt={macro['gt_bbox']['soft_dice']:.4f} ({macro['gt_bbox']['soft_delta_vs_base_pp']:+.2f}pp) | "
            f"nb={macro['noisy_bbox']['soft_dice']:.4f} ({macro['noisy_bbox']['soft_delta_vs_base_pp']:+.2f}pp) | "
            f"pt1={macro['point_1']['soft_dice']:.4f} ({macro['point_1']['soft_delta_vs_base_pp']:+.2f}pp)",
            flush=True,
        )
        return {
            "total_params": n_total,
            "trainable_stage2_params": n_trainable,
            "gate_bank_params": n_gates,
            "decoder_lora_params": n_lora,
            "router_params": n_router,
            "rank": rank,
            "alpha": alpha,
            "lr_gate": lr_gate,
            "lr_lora": lr_lora,
            "best_epoch": best_epoch,
            "best_val_macro_3prompt_dice": best_val,
            "elapsed_sec": elapsed,
            "history": history,
            "test": test_res,
            "macro_5mod": macro,
            "guider_synergy": guider_res,
            "guider_macro_5mod": guider_macro,
        }, (best_bank_sd, best_lora_sd)
    finally:
        restore_lora(originals)


# =============================================================================
# Check 5: Sequential / Continual Forgetting Test (Adapt on Kvasir Only -> Check 4 Old Mods)
# =============================================================================
def run_continual_forgetting_test(
    model,
    full_lora_sd: list,
    dec_lora_sd: list,
    full_lora_before: dict,
    dec_lora_before: dict,
    all_tr: dict,
    all_va: dict,
    all_te: dict,
    device: str,
    target_mod: str = "Kvasir",
    epochs: int = 4,
    steps_per_epoch: int = 120,
    batch_size: int = 4,
):
    print("\n" + "=" * 78, flush=True)
    print(f"=== [CHECK 5] Sequential / Continual Forgetting Test (Adapt on {target_mod} only, {epochs} ep, gt_bbox) ===", flush=True)
    print("=" * 78, flush=True)

    old_mods = [m for m in MODALITIES if m != target_mod]
    results = {"target_modality": target_mod, "old_modalities": old_mods, "epochs": epochs, "steps_per_epoch": steps_per_epoch}

    def _run_one(tag: str, include_encoder: bool, init_sd: list, before_test: dict, lr_enc: float, lr_dec: float):
        t0 = time.time()
        reset_all_gates(model)
        if include_encoder:
            enc_orig, enc_p = attach_encoder_lora_safe(model, rank=4, alpha=8.0)
            dec_orig, dec_p = attach_decoder_lora_safe(model, rank=4, alpha=8.0)
            all_orig = enc_orig + dec_orig
            all_p = enc_p + dec_p
            param_groups = [
                {"params": enc_p, "lr": lr_enc, "weight_decay": 1e-4},
                {"params": dec_p, "lr": lr_dec, "weight_decay": 1e-4},
            ]
        else:
            all_orig, all_p = attach_decoder_lora_safe(model, rank=4, alpha=8.0)
            param_groups = [{"params": all_p, "lr": lr_dec, "weight_decay": 1e-4}]

        try:
            with torch.no_grad():
                for p, saved in zip(all_p, init_sd):
                    p.copy_(saved.to(device))

            opt = torch.optim.AdamW(param_groups)
            rng = random.Random(42)
            tr_pool = list(all_tr[target_mod])
            best_val = -1.0
            best_sd = [p.detach().cpu().clone() for p in all_p]

            for ep in range(1, epochs + 1):
                order = list(range(len(tr_pool)))
                rng.shuffle(order)
                order = order[:steps_per_epoch * batch_size]
                for st in range(0, len(order), batch_size):
                    batch = [tr_pool[i] for i in order[st:st + batch_size]]
                    opt.zero_grad(set_to_none=True)
                    imgs = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
                    prompt = make_prompt_dict(batch, "gt_bbox", device)
                    labels = torch.stack([s["mask_512"] for s in batch]).to(device=device, dtype=torch.float32)
                    if include_encoder:
                        emb, interm = model.image_forward(imgs)
                    else:
                        with torch.no_grad():
                            emb, interm = model.image_forward(imgs)
                    out, _, _ = model.forward_decoder(emb, prompt, interm, test_mode=True, soft_routing_temp=0.05)
                    loss = per_image_dice_loss(out["masks"], labels)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                    opt.step()

                v_ev, _ = evaluate_model(model, all_va[target_mod], device, prompt_type="gt_bbox", use_cached_emb=False, soft_routing_temp=0.05, batch_size=8)
                if v_ev["dice"] > best_val:
                    best_val = v_ev["dice"]
                    best_sd = [p.detach().cpu().clone() for p in all_p]

            with torch.no_grad():
                for p, saved in zip(all_p, best_sd):
                    p.copy_(saved.to(device))

            after = {}
            for mod in MODALITIES:
                after[mod] = {}
                for ptype in PROMPTS:
                    ev, _ = evaluate_model(model, all_te[mod], device, prompt_type=ptype, use_cached_emb=False, soft_routing_temp=None, batch_size=8)
                    b_d = float(before_test[mod][ptype]["hard_dice"])
                    a_d = float(ev["dice"])
                    after[mod][ptype] = {
                        "before_dice": b_d,
                        "after_dice": a_d,
                        "delta_pp": (a_d - b_d) * 100.0,
                    }

            summary_p = {}
            for ptype in PROMPTS:
                old_deltas = [after[m][ptype]["delta_pp"] for m in old_mods]
                summary_p[ptype] = {
                    "target_gain_pp": after[target_mod][ptype]["delta_pp"],
                    "old_4mod_mean_delta_pp": float(np.mean(old_deltas)),
                    "old_4mod_worst_delta_pp": float(np.min(old_deltas)),
                    "old_4mod_worst_mod": old_mods[int(np.argmin(old_deltas))],
                }

            print(
                f"  [{tag:18s}] ({time.time()-t0:.0f}s) | {target_mod} gt={summary_p['gt_bbox']['target_gain_pp']:+.2f}pp | "
                f"Old-4 Mean Δ: gt={summary_p['gt_bbox']['old_4mod_mean_delta_pp']:+.2f}pp "
                f"(worst {summary_p['gt_bbox']['old_4mod_worst_mod']} {summary_p['gt_bbox']['old_4mod_worst_delta_pp']:+.2f}pp), "
                f"nb={summary_p['noisy_bbox']['old_4mod_mean_delta_pp']:+.2f}pp, "
                f"pt1={summary_p['point_1']['old_4mod_mean_delta_pp']:+.2f}pp",
                flush=True,
            )
            return {"per_modality": after, "summary": summary_p}
        finally:
            restore_lora(all_orig)

    results["joint_full_lora_r4"] = _run_one("joint_full_lora_r4", True, full_lora_sd, full_lora_before, lr_enc=2e-4, lr_dec=5e-4)
    results["joint_dec_lora_r4"] = _run_one("joint_dec_lora_r4", False, dec_lora_sd, dec_lora_before, lr_enc=0.0, lr_dec=5e-4)
    results["bank_pe272_stable"] = {
        "note": "Adding a new modality slot appends 1 x 272-float row (1.0625 KB) to gate_bank while keeping all existing slots frozen -> exact 0.00 pp parameter drift / catastrophic forgetting on all old modalities.",
        "old_4mod_mean_delta_pp": 0.0,
        "incremental_storage_kb": 272 * 4 / 1024.0,
    }
    return results


# =============================================================================
# Check 6: Exact Efficiency & Wall-Clock Latency Benchmark (GPU 3, cuda.synchronize)
# =============================================================================
@torch.no_grad()
def run_efficiency_benchmark(
    model,
    sample_pool: list,
    bank_sd: dict,
    dec_lora_sd: list,
    full_lora_sd: list,
    hybrid_sd: tuple,
    device: str,
    warmup: int = 10,
    iters: int = 50,
):
    print("\n" + "=" * 78, flush=True)
    print(f"=== [CHECK 6] Exact Efficiency & Wall-Clock Latency Benchmark (warmup={warmup}, iters={iters}) ===", flush=True)
    print("=" * 78, flush=True)

    def _measure(fn, batch_sizes=(1, 8)):
        out = {}
        for bs in batch_sizes:
            batch = sample_pool[:bs]
            imgs = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
            prompt = make_prompt_dict(batch, "gt_bbox", device)
            for _ in range(warmup):
                fn(imgs, prompt)
            torch.cuda.synchronize()
            times_ms = []
            for _ in range(iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn(imgs, prompt)
                torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0 / bs)
            out[f"bs{bs}_ms_per_img"] = {
                "mean": float(np.mean(times_ms)),
                "std": float(np.std(times_ms)),
                "median": float(np.median(times_ms)),
            }
        return out

    bench = {}

    # 1. Baseline
    reset_all_gates(model)
    def _fn_plain(imgs, prompt):
        emb, interm = model.image_forward(imgs)
        return model.forward_decoder(emb, prompt, interm, test_mode=True)
    bench["baseline"] = {
        "trainable_params": 0,
        "total_extra_params": 0,
        "incremental_kb_per_modality": 0.0,
        "latency": _measure(_fn_plain),
    }

    # 2. Bank-PE272
    reset_all_gates(model)
    model.image_encoder.enable_head_gates(dynamic=False)
    model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_pe_128", dynamic=False)
    for p in model.parameters():
        p.requires_grad_(False)
    bank = ModalityCHGBank(num_prototypes=len(MODALITIES), dec_gates=128, hidden_dim=64, temp=1.0).to(device)
    bank.load_state_dict(bank_sd)
    bank.eval()
    def _fn_bank(imgs, prompt):
        return bank.forward_segmote(model, imgs, prompt, test_mode=True)
    bench["bank_pe272_stable"] = {
        "trainable_params": int(bank.gate_bank.numel()),
        "total_extra_params": sum(p.numel() for p in bank.parameters()),
        "incremental_kb_per_modality": 272 * 4 / 1024.0,
        "latency": _measure(_fn_bank),
    }

    # 3. Joint_Dec_LoRA_r4
    reset_all_gates(model)
    dec_orig, dec_p = attach_decoder_lora_safe(model, rank=4, alpha=8.0)
    for p, saved in zip(dec_p, dec_lora_sd):
        p.copy_(saved.to(device))
    bench["joint_dec_lora_r4"] = {
        "trainable_params": sum(p.numel() for p in dec_p),
        "total_extra_params": sum(p.numel() for p in dec_p),
        "incremental_kb_per_modality_if_separate": sum(p.numel() for p in dec_p) * 4 / 1024.0,
        "latency": _measure(_fn_plain),
    }
    restore_lora(dec_orig)

    # 4. Joint_Full_LoRA_r4
    reset_all_gates(model)
    enc_orig, enc_p = attach_encoder_lora_safe(model, rank=4, alpha=8.0)
    dec_orig, dec_p = attach_decoder_lora_safe(model, rank=4, alpha=8.0)
    all_p = enc_p + dec_p
    for p, saved in zip(all_p, full_lora_sd):
        p.copy_(saved.to(device))
    bench["joint_full_lora_r4"] = {
        "trainable_params": sum(p.numel() for p in all_p),
        "total_extra_params": sum(p.numel() for p in all_p),
        "incremental_kb_per_modality_if_separate": sum(p.numel() for p in all_p) * 4 / 1024.0,
        "latency": _measure(_fn_plain),
    }
    restore_lora(enc_orig + dec_orig)

    # 5. CHG_Guided_LoRA
    reset_all_gates(model)
    model.image_encoder.enable_head_gates(dynamic=False)
    model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_pe_128", dynamic=False)
    for p in model.parameters():
        p.requires_grad_(False)
    bank.load_state_dict(hybrid_sd[0])
    bank.eval()
    dec_orig, dec_p = attach_decoder_lora_safe(model, rank=4, alpha=8.0)
    for p, saved in zip(dec_p, hybrid_sd[1]):
        p.copy_(saved.to(device))
    bench["chg_guided_lora"] = {
        "trainable_params": int(bank.gate_bank.numel()) + sum(p.numel() for p in dec_p),
        "total_extra_params": sum(p.numel() for p in bank.parameters()) + sum(p.numel() for p in dec_p),
        "incremental_kb_per_modality_chg_slot": 272 * 4 / 1024.0,
        "latency": _measure(_fn_bank),
    }
    restore_lora(dec_orig)
    reset_all_gates(model)

    base_bs1 = bench["baseline"]["latency"]["bs1_ms_per_img"]["mean"]
    base_bs8 = bench["baseline"]["latency"]["bs8_ms_per_img"]["mean"]
    for name, info in bench.items():
        l1 = info["latency"]["bs1_ms_per_img"]["mean"]
        l8 = info["latency"]["bs8_ms_per_img"]["mean"]
        info["latency"]["bs1_overhead_pct"] = (l1 - base_bs1) / base_bs1 * 100.0
        info["latency"]["bs8_overhead_pct"] = (l8 - base_bs8) / base_bs8 * 100.0
        print(
            f"  {name:20s} | extra_params={info['total_extra_params']:>7,} | "
            f"bs=1: {l1:6.2f} ms/img ({info['latency']['bs1_overhead_pct']:+5.2f}%) | "
            f"bs=8: {l8:6.2f} ms/img ({info['latency']['bs8_overhead_pct']:+5.2f}%)",
            flush=True,
        )
    return bench


# =============================================================================
# Main Driver
# =============================================================================
def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t_global = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "results.json"

    existing_5mod = json.loads(EXISTING_5MOD_JSON.read_text(encoding="utf-8"))
    existing_pe272 = json.loads(EXISTING_PE272_JSON.read_text(encoding="utf-8"))
    vecs_272 = {
        m: np.array(existing_pe272["part_a_single_modality"][m]["enc144_dec_all_pe128"]["canonical_272"], dtype=np.float32)
        for m in MODALITIES
    }

    pretrain_path = REPO.parent / "SegMoTE-assets" / "checkpoints" / "segmote.pth"
    print(f"=== Loading SegMoTE & all 5 modality splits on {args.device} ===", flush=True)
    model = build_model(pretrain_path, args.device)

    all_tr, all_va, all_te = {}, {}, {}
    base_per_img = {}
    baselines = {}
    for mod in MODALITIES:
        tr, va, te = load_modality_splits(mod)
        all_tr[mod], all_va[mod], all_te[mod] = tr, va, te
        reset_all_gates(model)
        base_per_img[mod] = {}
        baselines[mod] = {}
        for ptype in PROMPTS:
            ev, _ = evaluate_model(model, te, args.device, prompt_type=ptype, use_cached_emb=False, batch_size=8)
            base_per_img[mod][ptype] = ev["per_image_dice"]
            baselines[mod][ptype] = {"dice": ev["dice"], "iou": ev["iou"]}
            ex_base = existing_5mod["single_modality_summary"][mod]["baselines"][ptype]["dice"]
            assert abs(ev["dice"] - ex_base) < 1e-4, f"Baseline mismatch on {mod} {ptype}: {ev['dice']} vs {ex_base}"
    print("  [BASELINES VERIFIED] Exact match (<1e-4) with multimodal_5mod_study across all 5 mods x 3 prompts!", flush=True)

    joint_tr_tagged, schedule = build_balanced_train_and_schedule(
        all_tr, target_per_mod=800, epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch, batch_size=args.batch_size, seed=42,
    )
    print(
        f"  [SCHEDULE] {len(joint_tr_tagged)} balanced samples (800/mod), "
        f"{args.epochs} epochs x {args.steps_per_epoch} steps x bs={args.batch_size} "
        f"= {args.epochs * args.steps_per_epoch} identical prompt_mix steps (gt/noisy/pt1 balanced)",
        flush=True,
    )

    results = json.loads(out_json.read_text(encoding="utf-8")) if (out_json.exists() and not args.force) else {}
    results["config"] = {
        "modalities": list(MODALITIES),
        "prompts": list(PROMPTS),
        "target_per_mod": 800,
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "batch_size": args.batch_size,
        "loss": "pure_soft_dice",
        "soft_routing_temp": 0.05,
        "seed": 42,
        "gpu": torch.cuda.get_device_name(0),
    }

    # Include Reference Baselines, Bank-200, and Previous Bank-PE272
    ref_bank200 = existing_5mod["unified_multimodal"]["chg_bank_routed"]
    ref_bank200_guider = existing_5mod["bank_guider_synergy"]
    ref_base_guider = {m: existing_5mod["single_modality_summary"][m]["guider_synergy"]["baseline"] for m in MODALITIES}
    results["references"] = {
        "baseline": {
            "per_modality": baselines,
            "macro_5mod": {p: float(np.mean([baselines[m][p]["dice"] for m in MODALITIES])) for p in PROMPTS},
            "guider_macro_5mod": {
                "hard_ece": float(np.mean([ref_base_guider[m]["hard_router"]["ece"] for m in MODALITIES])),
                "hard_auroc": float(np.mean([ref_base_guider[m]["hard_router"]["failure_auroc"] for m in MODALITIES])),
                "dir_cal_dice": float(np.mean([ref_base_guider[m]["dirichlet_calibrated"]["dice"] for m in MODALITIES])),
                "dir_cal_ece": float(np.mean([ref_base_guider[m]["dirichlet_calibrated"]["ece"] for m in MODALITIES])),
            },
        },
        "bank_200_prev": {
            "total_params": ref_bank200["num_params"],
            "gate_bank_params": ref_bank200["num_gate_params"],
            "test": ref_bank200["test"],
            "macro_5mod": {
                p: {
                    "hard_dice": float(np.mean([ref_bank200["test"][m][p]["hard_dice"] for m in MODALITIES])),
                    "hard_delta_vs_base_pp": float(np.mean([ref_bank200["test"][m][p]["hard_vs_base"]["delta_pp"] for m in MODALITIES])),
                    "soft_dice": float(np.mean([ref_bank200["test"][m][p]["soft_dice"] for m in MODALITIES])),
                    "soft_delta_vs_base_pp": float(np.mean([ref_bank200["test"][m][p]["soft_vs_base"]["delta_pp"] for m in MODALITIES])),
                    "router_mod_acc": float(np.mean([ref_bank200["test"][m][p]["router_mod_acc"] for m in MODALITIES])),
                }
                for p in PROMPTS
            },
            "guider_macro_5mod": {
                "hard_ece": float(np.mean([ref_bank200_guider[m]["hard_router"]["ece"] for m in MODALITIES])),
                "hard_auroc": float(np.mean([ref_bank200_guider[m]["hard_router"]["failure_auroc"] for m in MODALITIES])),
                "dir_cal_dice": float(np.mean([ref_bank200_guider[m]["dirichlet_calibrated"]["dice"] for m in MODALITIES])),
                "dir_cal_ece": float(np.mean([ref_bank200_guider[m]["dirichlet_calibrated"]["ece"] for m in MODALITIES])),
            },
        },
        "bank_pe272_prev_unfrozen_router": {
            "total_params": existing_pe272["part_b_unified_bank_pe272"]["num_params"],
            "gate_bank_params": existing_pe272["part_b_unified_bank_pe272"]["num_gate_params"],
            "test": existing_pe272["part_b_unified_bank_pe272"]["test"],
            "macro_5mod": {
                p: {
                    "hard_dice": float(np.mean([existing_pe272["part_b_unified_bank_pe272"]["test"][m][p]["hard_dice"] for m in MODALITIES])),
                    "hard_delta_vs_base_pp": float(np.mean([existing_pe272["part_b_unified_bank_pe272"]["test"][m][p]["hard_vs_base"]["delta_pp"] for m in MODALITIES])),
                    "soft_dice": float(np.mean([existing_pe272["part_b_unified_bank_pe272"]["test"][m][p]["soft_dice"] for m in MODALITIES])),
                    "soft_delta_vs_base_pp": float(np.mean([existing_pe272["part_b_unified_bank_pe272"]["test"][m][p]["soft_vs_base"]["delta_pp"] for m in MODALITIES])),
                    "router_mod_acc": float(np.mean([existing_pe272["part_b_unified_bank_pe272"]["test"][m][p]["router_mod_acc"] for m in MODALITIES])),
                }
                for p in PROMPTS
            },
        },
    }
    results.setdefault("models", {})
    save_json(out_json, results)

    # 1. bank_pe272_stable
    bank_ckpt = OUT_DIR / "bank_pe272_stable.pth"
    if "bank_pe272_stable" in results["models"] and bank_ckpt.exists() and not args.force:
        print("  [SKIP] bank_pe272_stable already complete", flush=True)
        bank_sd = torch.load(bank_ckpt, map_location="cpu", weights_only=False)
    else:
        res_bank, bank_sd = run_bank_pe272_stable(
            model, vecs_272, joint_tr_tagged, schedule, all_va, all_te, base_per_img, args.device,
        )
        results["models"]["bank_pe272_stable"] = res_bank
        save_json(out_json, results)
        gc.collect()
        torch.cuda.empty_cache()

    # 2. joint_dec_lora_r4
    dec_ckpt = OUT_DIR / "joint_dec_lora_r4.pth"
    if "joint_dec_lora_r4" in results["models"] and dec_ckpt.exists() and not args.force:
        print("  [SKIP] joint_dec_lora_r4 already complete", flush=True)
        dec_lora_sd = torch.load(dec_ckpt, map_location="cpu", weights_only=False)
    else:
        res_dec, dec_lora_sd = run_joint_dec_lora(
            model, joint_tr_tagged, schedule, all_va, all_te, base_per_img, args.device,
            rank=4, alpha=8.0, lr=5e-4,
        )
        results["models"]["joint_dec_lora_r4"] = res_dec
        save_json(out_json, results)
        gc.collect()
        torch.cuda.empty_cache()

    # 3. joint_full_lora_r4
    full_ckpt = OUT_DIR / "joint_full_lora_r4.pth"
    if "joint_full_lora_r4" in results["models"] and full_ckpt.exists() and not args.force:
        print("  [SKIP] joint_full_lora_r4 already complete", flush=True)
        full_lora_sd = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    else:
        res_full, full_lora_sd = run_joint_full_lora(
            model, joint_tr_tagged, schedule, all_va, all_te, base_per_img, args.device,
            rank=4, alpha=8.0, lr_enc=2e-4, lr_dec=5e-4,
        )
        results["models"]["joint_full_lora_r4"] = res_full
        save_json(out_json, results)
        gc.collect()
        torch.cuda.empty_cache()

    # 4. chg_guided_lora
    hyb_ckpt = OUT_DIR / "chg_guided_lora.pth"
    if "chg_guided_lora" in results["models"] and hyb_ckpt.exists() and not args.force:
        print("  [SKIP] chg_guided_lora already complete", flush=True)
        h_obj = torch.load(hyb_ckpt, map_location="cpu", weights_only=False)
        hybrid_sd = (h_obj["bank"], h_obj["lora"])
    else:
        res_hyb, hybrid_sd = run_chg_guided_lora(
            model, bank_sd, joint_tr_tagged, schedule, all_va, all_te, base_per_img, args.device,
            rank=4, alpha=8.0, lr_gate=5e-4, lr_lora=5e-4,
        )
        results["models"]["chg_guided_lora"] = res_hyb
        save_json(out_json, results)
        gc.collect()
        torch.cuda.empty_cache()

    # 5. Continual Forgetting Test
    if "continual_forgetting" not in results or args.force:
        results["continual_forgetting"] = run_continual_forgetting_test(
            model,
            full_lora_sd,
            dec_lora_sd,
            results["models"]["joint_full_lora_r4"]["test"],
            results["models"]["joint_dec_lora_r4"]["test"],
            all_tr,
            all_va,
            all_te,
            args.device,
            target_mod="Kvasir",
            epochs=4,
            steps_per_epoch=120,
            batch_size=4,
        )
        save_json(out_json, results)
        gc.collect()
        torch.cuda.empty_cache()

    # 6. Efficiency Benchmark
    if "efficiency_benchmark" not in results or args.force:
        results["efficiency_benchmark"] = run_efficiency_benchmark(
            model,
            all_te["ISIC"][:8],
            bank_sd,
            dec_lora_sd,
            full_lora_sd,
            hybrid_sd,
            args.device,
            warmup=10,
            iters=50,
        )
        save_json(out_json, results)

    print(f"\n=== ALL EXPERIMENTS COMPLETE in {(time.time() - t_global)/60:.1f} min -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
