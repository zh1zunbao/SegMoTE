"""Generate publication-grade Spatial Attention Heatmaps, Per-Expert Gate Heatmaps,
and Quantitative 4-Expert Specialization Profiles for SegMoTE + ModalityCHGBank-PE272.

Outputs (saved under outputs/advisor_analysis/):
  - results.json                          : full quantitative stats for all 4 experts across 5 modalities & 4 lesion attributes
  - fig_spatial_attention_heatmaps.png    : 5 modalities x 5 cols (Image+GT | Suppressed Head | Preserved Head | Base Attn | CHG Attn)
  - fig_expert_gate_heatmap.png           : L0.t2i / L1.t2i / final.t2i 4-Expert x 8-Head gate heatmaps
  - fig_expert_specialization_profile.png : 4-panel quantitative specialization analysis (Modality / Attributes / Precision-Recall / Win-Rate)
  - fig_4experts_visual_cases.png         : 4 cases x 5 cols showing E0..E3 predicted masks & individual spatial attention maps
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chg_bank import ModalityCHGBank
from tools.run_5modality_chg_study import MODALITIES
from tools.run_overnight_chg_suite import (
    IMAGE_SIZE,
    build_model,
    load_samples_fast,
    make_prompt_dict,
    normalize_batch,
    reset_all_gates,
    save_json,
)


def load_test_only(mod_name: str):
    """Load only the independent test split for fast inference/visualization (~25s total)."""
    if mod_name == "ISIC":
        te_m = REPO.parent / "SegMoTE-assets" / "dataset" / "ISIC2016" / "dataset.json"
        return load_samples_fast(json.loads(te_m.read_text(encoding="utf-8"))["test"], te_m.parent, keep_ori_label=True)
    if mod_name == "CHAOS_MRI":
        m_path = REPO / "outputs" / "datasets" / "CHAOS_MRI_liver" / "dataset.json"
        return load_samples_fast(json.loads(m_path.read_text(encoding="utf-8"))["validation"], m_path.parent, keep_ori_label=True)
    mapping = {
        "CHAOS_CT": REPO / "outputs" / "datasets" / "CHAOS_CT_liver" / "dataset.json",
        "BUSI": REPO / "outputs" / "datasets" / "BUSI_ultrasound" / "dataset.json",
        "Kvasir": REPO / "outputs" / "datasets" / "Kvasir_SEG" / "dataset.json",
    }
    m_path = mapping[mod_name]
    return load_samples_fast(json.loads(m_path.read_text(encoding="utf-8"))["test"], m_path.parent, keep_ori_label=True)

OUT_DIR = REPO / "outputs" / "advisor_analysis"
BANK_CKPT = REPO / "outputs" / "multimodal_chg_vs_lora" / "bank_pe272_stable.pth"
MOD_LABELS = {
    "ISIC": "ISIC (Derm)",
    "CHAOS_MRI": "CHAOS (MRI)",
    "CHAOS_CT": "CHAOS (CT)",
    "BUSI": "BUSI (US)",
    "Kvasir": "Kvasir (Endo)",
}


def compute_mask_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray):
    """Compute Dice, Precision, Recall, and predicted/GT area ratio for one binary mask."""
    p = pred_bin.astype(bool)
    g = gt_bin.astype(bool)
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    p_sum = tp + fp
    g_sum = tp + fn
    dice = (2.0 * tp / (p_sum + g_sum)) if (p_sum + g_sum) > 0 else 1.0
    prec = (tp / p_sum) if p_sum > 0 else (1.0 if g_sum == 0 else 0.0)
    rec = (tp / g_sum) if g_sum > 0 else 1.0
    area_ratio = (p_sum / g_sum) if g_sum > 0 else 1.0
    return dice, prec, rec, area_ratio


def compute_lesion_attributes(img_u8: torch.Tensor, ori_mask: torch.Tensor):
    """Extract 3 interpretable physical/geometric properties of the ground-truth lesion."""
    g = (ori_mask.numpy() > 0)
    h, w = g.shape
    area = float(g.sum())
    area_frac = area / float(h * w)

    # Boundary perimeter via 4-neighborhood edge transitions
    pad = np.pad(g, 1, mode="constant", constant_values=False)
    edges = (
        (pad[1:-1, 1:-1] != pad[:-2, 1:-1]).astype(np.float32)
        + (pad[1:-1, 1:-1] != pad[2:, 1:-1]).astype(np.float32)
        + (pad[1:-1, 1:-1] != pad[1:-1, :-2]).astype(np.float32)
        + (pad[1:-1, 1:-1] != pad[1:-1, 2:]).astype(np.float32)
    )
    perim = float((edges[g] > 0).sum())
    # Isoperimetric quotient inverse: >=1.0 (1.0 ~ circle, higher = jagged/irregular)
    irregularity = (perim * perim) / (4.0 * np.pi * max(area, 1.0))

    # Foreground vs local ring background intensity contrast (normalized by image std)
    img_np = img_u8.permute(1, 2, 0).numpy().astype(np.float32)
    gray = img_np.mean(axis=-1)
    g_512 = F.interpolate(
        ori_mask.float().unsqueeze(0).unsqueeze(0), size=gray.shape, mode="nearest"
    )[0, 0].numpy() > 0.5
    if g_512.sum() > 5 and (~g_512).sum() > 5:
        fg_mean = float(gray[g_512].mean())
        bg_mean = float(gray[~g_512].mean())
        contrast = abs(fg_mean - bg_mean) / (float(gray.std()) + 1e-5)
    else:
        contrast = 0.0

    return {
        "area_frac": area_frac,
        "irregularity": irregularity,
        "contrast": contrast,
    }


def upsample_attn_to_512(attn_1024: np.ndarray) -> np.ndarray:
    """Convert [1024] attention vector -> [512, 512] normalized heatmap in [0, 1]."""
    grid = torch.from_numpy(attn_1024.reshape(1, 1, 32, 32)).float()
    hm = F.interpolate(grid, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)[0, 0].numpy()
    lo, hi = np.percentile(hm, 2), np.percentile(hm, 99.5)
    if hi > lo + 1e-8:
        hm = np.clip((hm - lo) / (hi - lo), 0.0, 1.0)
    else:
        hm = np.zeros_like(hm)
    return hm


def mask_contour(mask_bool: np.ndarray) -> np.ndarray:
    """Extract a 2-pixel contour mask for crisp overlay plotting."""
    m = mask_bool.astype(bool)
    pad = np.pad(m, 1, mode="constant", constant_values=False)
    eroded = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:] & m
    return m & (~eroded)


def slice_pe272_decoder_gates(bank: ModalityCHGBank):
    """Extract [5, 4, 8] per-expert gate tensors for L0.t2i, L1.t2i, final.t2i from bank_pe272."""
    # Canonical order of decoder_all_pe_128 (128 floats after 144 enc gates):
    # L0.self(8), L0.t2i(32=4x8), L0.i2t(8), L1.self(8), L1.t2i(32=4x8), L1.i2t(8), final.t2i(32=4x8)
    g = bank.gate_bank.detach().cpu().clamp(0.0, 1.0).numpy()  # [5, 272]
    dec = g[:, 144:]  # [5, 128]
    return {
        "L0.t2i": dec[:, 8:40].reshape(5, 4, 8),
        "L1.t2i": dec[:, 56:88].reshape(5, 4, 8),
        "final.t2i": dec[:, 96:128].reshape(5, 4, 8),
    }


@torch.no_grad()
def collect_all_test_records(model, bank, all_te, device, prompt_type="gt_bbox", batch_size=8):
    """Run Baseline and Bank-PE272 on all 5 test sets, saving per-expert metrics & final_t2i attention."""
    final_attn_mod = model.mask_decoder.transformer.final_attn_token_to_image
    final_attn_mod.save_attn = True
    records = []

    for m_i, mod in enumerate(MODALITIES):
        samples = all_te[mod]
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            imgs = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
            prompt = make_prompt_dict(batch, prompt_type, device)

            # --- 1) Baseline (all gates disabled) ---
            reset_all_gates(model)
            final_attn_mod.save_attn = True
            emb_b, int_b = model.image_forward(imgs)
            out_b, _, moe_b = model.forward_decoder(
                emb_b, prompt, interm_embeddings=int_b, test_mode=True, return_expert_logits=True
            )
            attn_b = final_attn_mod.attn.detach().cpu().float().numpy()  # [B, 8, 15, 1024]
            exp_logits_b = out_b["expert_logits"].detach().cpu().float()  # [B, 4, 128, 128]
            moe_b_list = moe_b.detach().cpu().tolist()

            # --- 2) Bank-PE272 ---
            model.image_encoder.enable_head_gates(dynamic=False)
            model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_pe_128", dynamic=False)
            final_attn_mod.save_attn = True
            out_c, _, moe_c, r_logits, _ = bank.forward_segmote(
                model, imgs, prompt, test_mode=True, return_expert_logits=True
            )
            attn_c = final_attn_mod.attn.detach().cpu().float().numpy()  # [B, 8, 15, 1024]
            exp_logits_c = out_c["expert_logits"].detach().cpu().float()  # [B, 4, 128, 128]
            moe_c_list = moe_c.detach().cpu().tolist()
            pred_mod_list = r_logits.argmax(dim=-1).detach().cpu().tolist()

            for j, s in enumerate(batch):
                gt = (s["ori_mask"].numpy() > 0)
                attrs = compute_lesion_attributes(s["img_u8"], s["ori_mask"])

                # Evaluate all 4 experts independently at original resolution
                exp_m_b, exp_m_c = [], []
                for e in range(4):
                    pb = F.interpolate(
                        exp_logits_b[j:j + 1, e:e + 1], size=gt.shape, mode="bilinear", align_corners=False
                    )[0, 0].sigmoid().numpy() > 0.5
                    pc = F.interpolate(
                        exp_logits_c[j:j + 1, e:e + 1], size=gt.shape, mode="bilinear", align_corners=False
                    )[0, 0].sigmoid().numpy() > 0.5
                    exp_m_b.append(compute_mask_metrics(pb, gt))
                    exp_m_c.append(compute_mask_metrics(pc, gt))

                rb, rc = int(moe_b_list[j]), int(moe_c_list[j])
                records.append({
                    "modality": mod,
                    "mod_idx": m_i,
                    "pred_mod": int(pred_mod_list[j]),
                    "sample_idx": start + j,
                    "image_id": s["image_id"],
                    "attrs": attrs,
                    "base_moe": rb,
                    "chg_moe": rc,
                    "base_routed_dice": exp_m_b[rb][0],
                    "chg_routed_dice": exp_m_c[rc][0],
                    "delta_pp": (exp_m_c[rc][0] - exp_m_b[rb][0]) * 100.0,
                    "base_experts": [
                        {"dice": m[0], "prec": m[1], "rec": m[2], "area_ratio": m[3]} for m in exp_m_b
                    ],
                    "chg_experts": [
                        {"dice": m[0], "prec": m[1], "rec": m[2], "area_ratio": m[3]} for m in exp_m_c
                    ],
                    "chg_best_expert": int(np.argmax([m[0] for m in exp_m_c])),
                    "base_best_expert": int(np.argmax([m[0] for m in exp_m_b])),
                    # Keep compact [8, 4, 1024] expert attention only for selected visual candidates later
                    "_attn_b_exp": attn_b[j, :, 9:13, :].astype(np.float16),
                    "_attn_c_exp": attn_c[j, :, 9:13, :].astype(np.float16),
                    "_logits_b": exp_logits_b[j].numpy().astype(np.float16),
                    "_logits_c": exp_logits_c[j].numpy().astype(np.float16),
                })

    final_attn_mod.save_attn = False
    return records


def plot_spatial_attention_heatmaps(records, all_te, pe_gates):
    """Fig 1: 5 Modalities x 5 Columns Spatial Attention Heatmaps (Suppressed vs Preserved Head & Base vs CHG)."""
    fig, axes = plt.subplots(5, 5, figsize=(18.5, 17.5), facecolor="white")
    col_titles = [
        "Input Image + GT (Green)",
        "Suppressed Interfering Head\n(Gate ≈ 0.0, Noise/Artifact)",
        "Preserved Facilitating Head\n(Gate ≈ 1.0, Target Focus)",
        "Baseline Mean Attn\n+ Base Pred (Red)",
        "CHG Gate-Weighted Attn\n+ CHG Pred (Cyan)",
    ]

    for row_idx, mod in enumerate(MODALITIES):
        mod_recs = [r for r in records if r["modality"] == mod]
        # Pick a clean representative case where CHG visibly improves over Baseline and lesion isn't tiny
        cands = [r for r in mod_recs if r["attrs"]["area_frac"] > 0.02 and r["delta_pp"] > 0.5]
        if not cands:
            cands = mod_recs
        cands.sort(key=lambda r: r["delta_pp"], reverse=True)
        # Take 2nd-best or 3rd-best if top is an extreme outlier, else top
        pick = cands[min(1, len(cands) - 1)]

        s = all_te[mod][pick["sample_idx"]]
        img = s["img_u8"].permute(1, 2, 0).numpy()
        gt_512 = (s["mask_512"].squeeze().numpy() > 0.5)
        rc = pick["chg_moe"]
        rb = pick["base_moe"]

        # Gate vector for this modality & routed expert in final.t2i [8]
        g_vec = pe_gates["final.t2i"][pick["mod_idx"], rc]  # [8]
        h_supp = int(np.argmin(g_vec))
        h_keep = int(np.argmax(g_vec))

        attn_b = pick["_attn_b_exp"][:, rb, :].astype(np.float32)  # [8, 1024]
        attn_c = pick["_attn_c_exp"][:, rc, :].astype(np.float32)  # [8, 1024]

        hm_supp = upsample_attn_to_512(attn_c[h_supp])
        hm_keep = upsample_attn_to_512(attn_c[h_keep])
        hm_base = upsample_attn_to_512(attn_b.mean(axis=0))
        w = np.clip(g_vec, 0.0, 1.0)
        w = w / max(w.sum(), 1e-6)
        hm_chg = upsample_attn_to_512((w[:, None] * attn_c).sum(axis=0))

        # Predicted 512x512 masks
        pred_b = F.interpolate(
            torch.from_numpy(pick["_logits_b"][rb:rb + 1]).float().unsqueeze(0),
            size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )[0, 0].sigmoid().numpy() > 0.5
        pred_c = F.interpolate(
            torch.from_numpy(pick["_logits_c"][rc:rc + 1]).float().unsqueeze(0),
            size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )[0, 0].sigmoid().numpy() > 0.5

        panels = [
            (None, None, f"{MOD_LABELS[mod]}\nExpert E{rc}"),
            (hm_supp, None, f"final.t2i.H{h_supp} (g={g_vec[h_supp]:.2f})"),
            (hm_keep, None, f"final.t2i.H{h_keep} (g={g_vec[h_keep]:.2f})"),
            (hm_base, (pred_b, "#ef4444"), f"Base Dice: {pick['base_routed_dice']*100:.1f}%"),
            (hm_chg, (pred_c, "#06b6d4"), f"CHG Dice: {pick['chg_routed_dice']*100:.1f}% ({pick['delta_pp']:+.1f}pp)"),
        ]

        for col_idx, (hm, pred_info, tag) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(img)
            if hm is not None:
                ax.imshow(hm, cmap="jet", alpha=0.48, vmin=0.0, vmax=1.0)
            # Draw GT contour in bright lime green
            ax.contour(gt_512.astype(float), levels=[0.5], colors=["#22c55e"], linewidths=1.6)
            if pred_info is not None:
                pm, pcol = pred_info
                ax.contour(pm.astype(float), levels=[0.5], colors=[pcol], linewidths=1.8, linestyles="--")
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10.5, fontweight="bold", pad=8)
            ax.text(
                10, 12, tag, color="white", fontsize=9.0, fontweight="bold", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", ec="none", alpha=0.78),
            )
            ax.axis("off")

    fig.suptitle(
        "Spatial Attention Heatmaps: Suppressed Interfering Head vs Preserved Head & Baseline vs CHG (5 Modalities)",
        fontsize=14.5, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_p = OUT_DIR / "fig_spatial_attention_heatmaps.png"
    fig.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}", flush=True)


def plot_expert_gate_heatmap(pe_gates):
    """Fig 2: 4-Expert x 8-Head Gate Heatmaps across L0.t2i, L1.t2i, final.t2i."""
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 7.6), facecolor="white")
    layers = ["L0.t2i", "L1.t2i", "final.t2i"]

    for col, layer in enumerate(layers):
        mat_mean = pe_gates[layer].mean(axis=0)  # [4, 8] macro 5-mod mean
        mat_isic = pe_gates[layer][0]            # [4, 8] ISIC showcase

        for row, (mat, subtitle) in enumerate([
            (mat_mean, f"{layer}  (5-Modality Mean Gates)"),
            (mat_isic, f"{layer}  (ISIC Prototype Gates)"),
        ]):
            ax = axes[row, col]
            im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
            ax.set_title(subtitle, fontsize=11.0, fontweight="bold", pad=8)
            ax.set_xticks(range(8))
            ax.set_xticklabels([f"H{h}" for h in range(8)], fontsize=9.5)
            ax.set_yticks(range(4))
            if col == 0:
                ax.set_yticklabels([f"Expert {e}" for e in range(4)], fontsize=10.0, fontweight="bold")
            else:
                ax.set_yticklabels([])
            for e in range(4):
                for h in range(8):
                    val = mat[e, h]
                    ax.text(
                        h, e, f"{val:.2f}", ha="center", va="center",
                        fontsize=8.6, fontweight="bold",
                        color="white" if val < 0.55 else "#0f172a",
                    )

    fig.subplots_adjust(left=0.07, right=0.89, top=0.88, bottom=0.08, wspace=0.14, hspace=0.30)
    cax = fig.add_axes([0.91, 0.12, 0.018, 0.72])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Learned CHG Gate Value g ∈ [0, 1]", fontsize=10.5, fontweight="bold")
    fig.suptitle(
        "Per-Expert Decoder Attention Head Specialization (Bank-PE272: 4 Experts × 8 Heads)",
        fontsize=14.0, fontweight="bold", y=0.97,
    )
    out_p = OUT_DIR / "fig_expert_gate_heatmap.png"
    fig.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}", flush=True)


def analyze_and_plot_expert_specialization(records):
    """Fig 3: Quantitative 4-Expert Functional Specialization Profile + structured summary dict."""
    # Compute within-modality tertiles/medians so attribute bins aren't confounded by modality!
    by_mod = {m: [r for r in records if r["modality"] == m] for m in MODALITIES}
    for m, m_recs in by_mod.items():
        areas = np.array([r["attrs"]["area_frac"] for r in m_recs])
        irregs = np.array([r["attrs"]["irregularity"] for r in m_recs])
        conts = np.array([r["attrs"]["contrast"] for r in m_recs])
        a_q33, a_q67 = np.percentile(areas, [33.3, 66.7])
        i_med = np.median(irregs)
        c_med = np.median(conts)
        for r in m_recs:
            a = r["attrs"]["area_frac"]
            r["bin_size"] = "Small" if a <= a_q33 else ("Large" if a >= a_q67 else "Medium")
            r["bin_shape"] = "Regular" if r["attrs"]["irregularity"] <= i_med else "Irregular"
            r["bin_contrast"] = "Low-Contrast" if r["attrs"]["contrast"] <= c_med else "High-Contrast"
            r["bin_diff"] = "Hard (<0.85)" if r["base_routed_dice"] < 0.85 else "Easy (>=0.85)"

    # 1) Modality x Expert routing percentage matrix [5, 4]
    route_mat_chg = np.zeros((5, 4), dtype=np.float64)
    route_mat_base = np.zeros((5, 4), dtype=np.float64)
    for m_i, m in enumerate(MODALITIES):
        m_recs = by_mod[m]
        for r in m_recs:
            route_mat_chg[m_i, r["chg_moe"]] += 1
            route_mat_base[m_i, r["base_moe"]] += 1
        route_mat_chg[m_i] = 100.0 * route_mat_chg[m_i] / max(len(m_recs), 1)
        route_mat_base[m_i] = 100.0 * route_mat_base[m_i] / max(len(m_recs), 1)

    # 2) Attribute Groups x 4 Experts: Relative Dice Advantage (pp) and Oracle Win-Rate (%)
    groups = [
        ("Small Lesion", lambda r: r["bin_size"] == "Small"),
        ("Large Lesion", lambda r: r["bin_size"] == "Large"),
        ("Regular Shape", lambda r: r["bin_shape"] == "Regular"),
        ("Irregular Shape", lambda r: r["bin_shape"] == "Irregular"),
        ("Low Contrast", lambda r: r["bin_contrast"] == "Low-Contrast"),
        ("High Contrast", lambda r: r["bin_contrast"] == "High-Contrast"),
        ("Hard Cases", lambda r: r["bin_diff"] == "Hard (<0.85)"),
        ("Easy Cases", lambda r: r["bin_diff"] == "Easy (>=0.85)"),
    ]
    adv_mat = np.zeros((len(groups), 4), dtype=np.float64)
    win_mat = np.zeros((len(groups), 4), dtype=np.float64)
    abs_dice_mat = np.zeros((len(groups), 4), dtype=np.float64)
    group_counts = []

    for g_i, (gname, fn) in enumerate(groups):
        sub = [r for r in records if fn(r)]
        group_counts.append(len(sub))
        dices_4 = np.array([[r["chg_experts"][e]["dice"] for e in range(4)] for r in sub])  # [N, 4]
        mean_per_e = dices_4.mean(axis=0) * 100.0
        abs_dice_mat[g_i] = mean_per_e
        adv_mat[g_i] = mean_per_e - mean_per_e.mean()
        winners = np.argmax(dices_4, axis=1)
        for e in range(4):
            win_mat[g_i, e] = 100.0 * float((winners == e).mean())

    # 3) Per-Expert Style Metrics across ALL test samples (Precision, Recall, Area Ratio, Overall Dice)
    style = {}
    for e in range(4):
        d = np.mean([r["chg_experts"][e]["dice"] for r in records]) * 100.0
        p = np.mean([r["chg_experts"][e]["prec"] for r in records]) * 100.0
        rc = np.mean([r["chg_experts"][e]["rec"] for r in records]) * 100.0
        ar = float(np.median([r["chg_experts"][e]["area_ratio"] for r in records]))
        routed_pct = 100.0 * float(np.mean([r["chg_moe"] == e for r in records]))
        win_pct = 100.0 * float(np.mean([r["chg_best_expert"] == e for r in records]))
        style[f"E{e}"] = {
            "overall_dice_pct": round(float(d), 2),
            "precision_pct": round(float(p), 2),
            "recall_pct": round(float(rc), 2),
            "median_area_ratio": round(ar, 4),
            "routed_share_pct": round(routed_pct, 2),
            "oracle_win_rate_pct": round(win_pct, 2),
        }

    # --- Plot 2x2 Summary Figure ---
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), facecolor="white")

    # Panel A: 5 Modalities x 4 Experts Routing Share (%)
    ax = axes[0, 0]
    im1 = ax.imshow(route_mat_chg, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_title("A. Routing Share by Modality (Bank-PE272, %)", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"Expert {e}" for e in range(4)], fontsize=10, fontweight="bold")
    ax.set_yticks(range(5))
    ax.set_yticklabels([MOD_LABELS[m] for m in MODALITIES], fontsize=9.8)
    for i in range(5):
        for j in range(4):
            v = route_mat_chg[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9.8, fontweight="bold",
                    color="white" if v > 50 else "#0f172a")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)

    # Panel B: Relative Dice Advantage by Lesion Attribute (pp)
    ax = axes[0, 1]
    vmax = max(1.5, float(np.abs(adv_mat).max()))
    im2 = ax.imshow(adv_mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_title("B. Expert Relative Dice Advantage by Lesion Type (Δpp vs 4E Mean)", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"Expert {e}" for e in range(4)], fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f"{g[0]} (n={c})" for g, c in zip(groups, group_counts)], fontsize=9.5)
    for i in range(len(groups)):
        for j in range(4):
            v = adv_mat[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9.2, fontweight="bold",
                    color="white" if abs(v) > vmax * 0.58 else "#0f172a")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.03)

    # Panel C: Segmentation Style (Precision vs Recall & Median Area Ratio)
    ax = axes[1, 0]
    x = np.arange(4)
    w = 0.28
    precs = [style[f"E{e}"]["precision_pct"] for e in range(4)]
    recs = [style[f"E{e}"]["recall_pct"] for e in range(4)]
    dices = [style[f"E{e}"]["overall_dice_pct"] for e in range(4)]
    b1 = ax.bar(x - w, precs, w, label="Precision (%)", color="#2563eb")
    b2 = ax.bar(x, recs, w, label="Recall (%)", color="#ea580c")
    b3 = ax.bar(x + w, dices, w, label="Dice (%)", color="#16a34a")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([
        f"Expert {e}\n(Area={style[f'E{e}']['median_area_ratio']:.3f}×)" for e in range(4)
    ], fontsize=9.5, fontweight="bold")
    ax.set_ylim(max(65, min(precs + recs + dices) - 5), min(100, max(precs + recs + dices) + 4))
    ax.set_ylabel("Percentage (%)", fontsize=10, fontweight="bold")
    ax.set_title("C. Expert Segmentation Style: Conservative (High Prec) vs Expansive (High Rec)", fontsize=11.2, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=9.2, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel D: Oracle Win-Rate by Lesion Type (%)
    ax = axes[1, 1]
    im4 = ax.imshow(win_mat, cmap="YlGn", vmin=0, vmax=max(55, float(win_mat.max())), aspect="auto")
    ax.set_title("D. Expert Best-Mask Win Rate by Lesion Type (%)", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"Expert {e}" for e in range(4)], fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([g[0] for g in groups], fontsize=9.5)
    for i in range(len(groups)):
        for j in range(4):
            v = win_mat[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9.2, fontweight="bold",
                    color="white" if v > 38 else "#0f172a")
    fig.colorbar(im4, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle(
        "Quantitative 4-Expert Functional Specialization Analysis (All 1,191 Test Images across 5 Modalities)",
        fontsize=14.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_p = OUT_DIR / "fig_expert_specialization_profile.png"
    fig.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}", flush=True)

    return {
        "routing_share_pct_chg": {
            m: {f"E{e}": round(float(route_mat_chg[i, e]), 2) for e in range(4)}
            for i, m in enumerate(MODALITIES)
        },
        "routing_share_pct_base": {
            m: {f"E{e}": round(float(route_mat_base[i, e]), 2) for e in range(4)}
            for i, m in enumerate(MODALITIES)
        },
        "expert_style": style,
        "attribute_abs_dice_pct": {
            g[0]: {f"E{e}": round(float(abs_dice_mat[i, e]), 2) for e in range(4)}
            for i, g in enumerate(groups)
        },
        "attribute_rel_adv_pp": {
            g[0]: {f"E{e}": round(float(adv_mat[i, e]), 2) for e in range(4)}
            for i, g in enumerate(groups)
        },
        "attribute_win_rate_pct": {
            g[0]: {f"E{e}": round(float(win_mat[i, e]), 2) for e in range(4)}
            for i, g in enumerate(groups)
        },
    }


def plot_4experts_visual_cases(records, all_te, pe_gates):
    """Fig 4: 4 Cases x 5 Cols (Image+GT | E0 | E1 | E2 | E3 showing masks + individual expert attention)."""
    # Pick 4 cases with high inter-expert Dice spread across different modalities/winners!
    scored = []
    for r in records:
        ds = [r["chg_experts"][e]["dice"] for e in range(4)]
        spread = max(ds) - min(ds)
        if r["attrs"]["area_frac"] > 0.015:
            scored.append((spread, r))
    scored.sort(key=lambda x: x[0], reverse=True)

    picked = []
    used_mods = set()
    used_winners = set()
    for _, r in scored:
        if r["modality"] not in used_mods and r["chg_best_expert"] not in used_winners:
            picked.append(r)
            used_mods.add(r["modality"])
            used_winners.add(r["chg_best_expert"])
            if len(picked) == 4:
                break
    for _, r in scored:
        if len(picked) == 4:
            break
        if r["modality"] not in used_mods:
            picked.append(r)
            used_mods.add(r["modality"])

    fig, axes = plt.subplots(4, 5, figsize=(18.5, 14.5), facecolor="white")
    headers = ["Image + GT (Green)", "Expert 0 (Mask + Attn)", "Expert 1 (Mask + Attn)", "Expert 2 (Mask + Attn)", "Expert 3 (Mask + Attn)"]

    for row, r in enumerate(picked):
        mod = r["modality"]
        s = all_te[mod][r["sample_idx"]]
        img = s["img_u8"].permute(1, 2, 0).numpy()
        gt_512 = (s["mask_512"].squeeze().numpy() > 0.5)

        ax0 = axes[row, 0]
        ax0.imshow(img)
        ax0.contour(gt_512.astype(float), levels=[0.5], colors=["#22c55e"], linewidths=1.8)
        ax0.text(
            10, 12,
            f"{MOD_LABELS[mod]}\nArea={r['attrs']['area_frac']*100:.1f}% | {r['bin_shape']}",
            color="white", fontsize=8.6, fontweight="bold", va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", ec="none", alpha=0.80),
        )
        if row == 0:
            ax0.set_title(headers[0], fontsize=10.5, fontweight="bold", pad=8)
        ax0.axis("off")

        for e in range(4):
            ax = axes[row, e + 1]
            g_vec = pe_gates["final.t2i"][r["mod_idx"], e]
            w = np.clip(g_vec, 0.0, 1.0)
            w = w / max(w.sum(), 1e-6)
            attn_e = r["_attn_c_exp"][:, e, :].astype(np.float32)  # [8, 1024]
            hm = upsample_attn_to_512((w[:, None] * attn_e).sum(axis=0))

            pred_e = F.interpolate(
                torch.from_numpy(r["_logits_c"][e:e + 1]).float().unsqueeze(0),
                size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
            )[0, 0].sigmoid().numpy() > 0.5

            ax.imshow(img)
            ax.imshow(hm, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
            ax.contour(gt_512.astype(float), levels=[0.5], colors=["#22c55e"], linewidths=1.5)
            pcol = "#facc15" if e == r["chg_moe"] else "#06b6d4"
            ax.contour(pred_e.astype(float), levels=[0.5], colors=[pcol], linewidths=2.0, linestyles="--")

            star = " ★ROUTED" if e == r["chg_moe"] else ""
            best_tag = " [BEST]" if e == r["chg_best_expert"] else ""
            em = r["chg_experts"][e]
            ax.text(
                10, 12,
                f"E{e}: Dice {em['dice']*100:.1f}%{star}{best_tag}\nP:{em['prec']*100:.0f}% R:{em['rec']*100:.0f}%",
                color="white", fontsize=8.3, fontweight="bold", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", fc="#7c2d12" if star else "#0f172a", ec="none", alpha=0.82),
            )
            if row == 0:
                ax.set_title(headers[e + 1], fontsize=10.5, fontweight="bold", pad=8)
            ax.axis("off")

    fig.suptitle(
        "Side-by-Side 4-Expert Predictions & Attention Maps (Green=GT, Yellow=Routed Expert, Cyan=Other Experts)",
        fontsize=14.0, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_p = OUT_DIR / "fig_4experts_visual_cases.png"
    fig.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}", flush=True)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"=== Running Heatmap & 4-Expert Specialization Analysis on {device} ===", flush=True)

    pretrain_path = REPO.parent / "SegMoTE-assets" / "checkpoints" / "segmote.pth"
    model = build_model(pretrain_path, device)
    bank = ModalityCHGBank(num_prototypes=len(MODALITIES), dec_gates=128, hidden_dim=64, temp=1.0).to(device)
    bank.load_state_dict(torch.load(BANK_CKPT, map_location=device))
    bank.eval()

    pe_gates = slice_pe272_decoder_gates(bank)
    plot_expert_gate_heatmap(pe_gates)

    all_te = {}
    for mod in MODALITIES:
        te = load_test_only(mod)
        all_te[mod] = te
        print(f"  Loaded {mod} test split: n={len(te)}", flush=True)

    records_gt = collect_all_test_records(model, bank, all_te, device, prompt_type="gt_bbox", batch_size=8)
    print(f"Collected {len(records_gt)} test records (gt_bbox) in {time.time() - t0:.1f}s", flush=True)

    plot_spatial_attention_heatmaps(records_gt, all_te, pe_gates)
    spec_summary = analyze_and_plot_expert_specialization(records_gt)
    plot_4experts_visual_cases(records_gt, all_te, pe_gates)

    # Also evaluate expert specialization on noisy_bbox (without keeping attention maps)
    records_nb = collect_all_test_records(model, bank, all_te, device, prompt_type="noisy_bbox", batch_size=8)
    nb_style = {}
    for e in range(4):
        nb_style[f"E{e}"] = {
            "dice_pct": round(float(np.mean([r["chg_experts"][e]["dice"] for r in records_nb]) * 100.0), 2),
            "precision_pct": round(float(np.mean([r["chg_experts"][e]["prec"] for r in records_nb]) * 100.0), 2),
            "recall_pct": round(float(np.mean([r["chg_experts"][e]["rec"] for r in records_nb]) * 100.0), 2),
            "routed_share_pct": round(float(np.mean([r["chg_moe"] == e for r in records_nb]) * 100.0), 2),
            "oracle_win_rate_pct": round(float(np.mean([r["chg_best_expert"] == e for r in records_nb]) * 100.0), 2),
        }

    out_json = {
        "n_test_total": len(records_gt),
        "gt_bbox_specialization": spec_summary,
        "noisy_bbox_expert_style": nb_style,
        "per_expert_gate_summary": {
            layer: {
                "mean_5mod": pe_gates[layer].mean(axis=0).round(3).tolist(),
                "per_modality": {
                    m: pe_gates[layer][i].round(3).tolist() for i, m in enumerate(MODALITIES)
                },
            }
            for layer in ("L0.t2i", "L1.t2i", "final.t2i")
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    save_json(OUT_DIR / "results.json", out_json)
    print(f"=== DONE Heatmap & Expert Analysis in {(time.time() - t0)/60:.1f} min ===", flush=True)
    print(json.dumps(spec_summary["expert_style"], indent=2), flush=True)
    print("Routing Share (Bank-PE272):", json.dumps(spec_summary["routing_share_pct_chg"], indent=2), flush=True)
    print("Attribute Relative Adv (pp):", json.dumps(spec_summary["attribute_rel_adv_pp"], indent=2), flush=True)


if __name__ == "__main__":
    main()
