"""Draw a publication-grade Transformer-paper-style architecture diagram of SegMoTE + Full-200 CHG + ModalityCHGBank + GUIDER."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path(__file__).resolve().parents[1]
OUT_PATH = REPO / "outputs" / "multimodal_5mod_study" / "figures" / "fig0_segmote_chg_architecture.png"


def draw_box(ax, x, y, w, h, title, subtitle="", *, fc="#f1f5f9", ec="#475569", lw=1.4,
             title_color="#0f172a", sub_color="#334155", title_size=9.2, sub_size=7.6,
             radius=0.14, linestyle="-", bold=True, zorder=3, title_y=0.67, sub_y=0.29):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=linestyle, zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(cx, y + h * title_y, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold" if bold else "normal", color=title_color, zorder=zorder + 1)
        ax.text(cx, y + h * sub_y, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, zorder=zorder + 1, linespacing=1.28)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold" if bold else "normal", color=title_color, zorder=zorder + 1)
    return patch


def draw_group(ax, x, y, w, h, label, *, right_label="", fc="#f8fafc", ec="#94a3b8", lw=1.5,
               label_color="#1e293b", label_size=9.6, linestyle="--", zorder=1):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.22",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=linestyle, zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(x + 0.16, y + h - 0.14, label, ha="left", va="top",
            fontsize=label_size, fontweight="bold", color=label_color, zorder=zorder + 1)
    if right_label:
        ax.text(x + w - 0.16, y + h - 0.16, right_label, ha="right", va="top",
                fontsize=7.8, style="italic", color="#64748b", zorder=zorder + 1)
    return patch


def arrow(ax, x1, y1, x2, y2, *, color="#334155", lw=1.5, style="-|>", rad=0.0,
          ls="-", zorder=5, label=None, lx=None, ly=None, lcolor=None, lsize=7.6):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=11.5,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(arr)
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2.0
        my = ly if ly is not None else (y1 + y2) / 2.0
        ax.text(mx, my, label, ha="center", va="center", fontsize=lsize,
                color=lcolor or color, fontweight="bold", zorder=zorder + 2,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92))


def poly_arrow(ax, pts, *, color="#334155", lw=1.5, ls="-", zorder=5,
               label=None, lx=None, ly=None, lcolor=None, lsize=7.6):
    """Draw a clean multi-segment orthogonal polyline ending with an arrowhead."""
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(pts) > 2:
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round",
                solid_joinstyle="round", zorder=zorder)
    # Final segment with arrowhead
    p_prev, p_last = pts[-2], pts[-1]
    arr = FancyArrowPatch(
        p_prev, p_last,
        arrowstyle="-|>", mutation_scale=11.5,
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)
    if label and lx is not None and ly is not None:
        ax.text(lx, ly, label, ha="center", va="center", fontsize=lsize,
                color=lcolor or color, fontweight="bold", zorder=zorder + 2,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92))


def main():
    fig, ax = plt.subplots(figsize=(21.6, 13.0), facecolor="white")
    ax.set_xlim(0, 21.6)
    ax.set_ylim(0, 13.0)
    ax.axis("off")

    # Palette
    FROZEN_FC, FROZEN_EC = "#f1f5f9", "#475569"
    GATE_FC, GATE_EC, GATE_TXT = "#ffedd5", "#ea580c", "#9a3412"
    BANK_FC, BANK_EC, BANK_TXT = "#d1fae5", "#059669", "#065f46"
    SOFT_FC, SOFT_EC, SOFT_TXT = "#dbeafe", "#2563eb", "#1e3a8a"
    MOE_FC, MOE_EC, MOE_TXT = "#fef9c3", "#ca8a04", "#854d0e"

    # =========================================================================
    # HEADER & LEGEND BAR
    # =========================================================================
    ax.text(10.8, 12.66, "SegMoTE + Full-200 Causal Head Gating (CHG) & ModalityCHGBank Architecture",
            ha="center", va="center", fontsize=16.5, fontweight="bold", color="#0f172a")
    ax.text(10.8, 12.30,
            "Transformer-style dataflow showing frozen SegMoTE (~100M), added 200 CHG Head Gates (144 Enc + 56 Dec), ModalityCHGBank Router, and 2C / GUIDER Output Fusion",
            ha="center", va="center", fontsize=10.0, color="#475569")

    ly = 11.72
    draw_box(ax, 0.55, ly, 3.40, 0.38, "Frozen SegMoTE Backbone (~100M)", fc=FROZEN_FC, ec=FROZEN_EC, title_size=8.6)
    draw_box(ax, 4.20, ly, 4.10, 0.38, "NEW: CHG Head Gates ∈ [0,1] (200 total)", fc=GATE_FC, ec=GATE_EC, title_color=GATE_TXT, title_size=8.6, lw=1.9)
    draw_box(ax, 8.55, ly, 4.25, 0.38, "NEW: ModalityCHGBank (chg_bank.py)", fc=BANK_FC, ec=BANK_EC, title_color=BANK_TXT, title_size=8.6, lw=1.9)
    draw_box(ax, 13.05, ly, 3.45, 0.38, "Original MoTE (4 Experts)", fc=MOE_FC, ec=MOE_EC, title_color=MOE_TXT, title_size=8.6)
    draw_box(ax, 16.75, ly, 4.30, 0.38, "NEW: 2C Soft-Routing / GUIDER Fusion", fc=SOFT_FC, ec=SOFT_EC, title_color=SOFT_TXT, title_size=8.6, lw=1.9)

    # =========================================================================
    # COLUMN 1: ViT-B Image Encoder (X = 0.45 .. 4.65)
    # =========================================================================
    c1_x, c1_w = 0.65, 3.80
    c1_cx = c1_x + c1_w / 2.0

    draw_box(ax, c1_x, 0.55, c1_w, 0.72, "Input Medical Image x", "[B, 3, 512, 512]  (5 modalities)", fc="#e2e8f0", ec="#334155")
    draw_box(ax, c1_x, 1.62, c1_w, 0.72, "Frozen Patch Embed + PosEmbed", "16×16 patches -> [B, 32, 32, 768]", fc=FROZEN_FC, ec=FROZEN_EC)
    arrow(ax, c1_cx, 1.27, c1_cx, 1.62)

    # ViT-B Group (top at 8.95, header at 8.81, highest box top = 8.24 -> 0.71 clearance!)
    draw_group(ax, 0.45, 2.70, 4.20, 6.25, "ViT-B Encoder (×12)", right_label="image_encoder.py", fc="#f8fafc", ec="#64748b", label_size=8.9)

    draw_box(ax, c1_x, 2.92, c1_w, 0.62, "LayerNorm1 + Window/Global QKV", "12 heads × 64 dim (dim = 768)", fc=FROZEN_FC, ec=FROZEN_EC, title_size=8.9, sub_size=7.6)
    draw_box(ax, c1_x, 3.82, c1_w, 0.62, "Multi-Head Self-Attention (SDPA)", "I attends to I  ([1024, 1024])", fc=FROZEN_FC, ec=FROZEN_EC, title_size=8.9, sub_size=7.6)
    draw_box(ax, c1_x, 4.74, c1_w, 0.94, "★ CHG Encoder Head Gates ★",
             "pre-hook on attn.proj:  x_h ← x_h · g_enc[l, h]\n12 layers × 12 heads = 144 gates ∈ [0, 1]",
             fc=GATE_FC, ec=GATE_EC, lw=2.1, title_color=GATE_TXT, sub_color=GATE_TXT, title_size=9.0, sub_size=7.6, title_y=0.72, sub_y=0.31)
    draw_box(ax, c1_x, 5.96, c1_w, 0.58, "attn.proj + Residual Add", "Frozen linear projection (768 -> 768)", fc=FROZEN_FC, ec=FROZEN_EC, title_size=8.9, sub_size=7.6)
    draw_box(ax, c1_x, 6.82, c1_w, 0.58, "LayerNorm2 + MLP + Residual", "Frozen ViT FFN (768 -> 3072 -> 768)", fc=FROZEN_FC, ec=FROZEN_EC, title_size=8.9, sub_size=7.6)
    draw_box(ax, c1_x, 7.68, c1_w, 0.56, "Block-2 Skip Tap -> interm [B, 32, 32, 768]",
             "model.py keeps grad on interm for Enc CHG",
             fc="#eef2ff", ec="#6366f1", title_color="#312e81", sub_color="#4338ca", title_size=8.0, sub_size=7.2)

    arrow(ax, c1_cx, 2.34, c1_cx, 2.92)
    arrow(ax, c1_cx, 3.54, c1_cx, 3.82)
    arrow(ax, c1_cx, 4.44, c1_cx, 4.74, color=GATE_EC, lw=1.9)
    arrow(ax, c1_cx, 5.68, c1_cx, 5.96, color=GATE_EC, lw=1.9)
    arrow(ax, c1_cx, 6.54, c1_cx, 6.82)
    arrow(ax, c1_cx, 7.40, c1_cx, 7.68, ls=":")

    # ViT Neck
    draw_box(ax, c1_x, 9.25, c1_w, 0.72, "ViT Neck (Conv 1×1 + 3×3)", "Output I: [B, 768, 32, 32] -> [B, 1024, 768]", fc=FROZEN_FC, ec=FROZEN_EC, title_size=9.0, sub_size=7.6)
    arrow(ax, c1_cx, 8.24, c1_cx, 9.25)

    # Encoder Key Finding card
    draw_box(ax, 0.50, 10.45, 4.10, 0.80, "Key Finding: Encoder r = 0.125",
             "144 Encoder heads are nearly orthogonal across\n5 modalities (e.g., enc.L11.H0 switches by modality)",
             fc="#fff7ed", ec="#f97316", lw=1.5, title_color="#9a3412", sub_color="#7c2d12", title_size=8.8, sub_size=7.5, title_y=0.73, sub_y=0.31)

    # =========================================================================
    # COLUMN 2: NEW ModalityCHGBank (bottom) + Prompt & Sequence T (top) (X = 5.55 .. 9.65)
    # =========================================================================
    c2_x, c2_w = 5.75, 3.70
    c2_cx = c2_x + c2_w / 2.0

    # Lower group: ModalityCHGBank (y=0.50..5.88, highest inner box top = 5.20 -> 0.68 clearance!)
    draw_group(ax, 5.55, 0.50, 4.10, 5.38, "NEW: ModalityCHGBank", right_label="chg_bank.py", fc="#ecfdf5", ec="#10b981", lw=1.9, label_color="#065f46", label_size=9.4)

    draw_box(ax, c2_x, 0.74, c2_w, 0.84, "Pre-Block-0 Visual Fingerprint",
             "RGB stats (9) + patch_embed μ, σ (1536)\n-> [B, 1545]  (<0.1 ms, zero modality label)",
             fc=BANK_FC, ec=BANK_EC, title_color=BANK_TXT, sub_color=BANK_TXT, title_size=8.8, sub_size=7.4, title_y=0.72, sub_y=0.31)
    draw_box(ax, c2_x, 1.90, c2_w, 0.78, "Lightweight Router MLP",
             "LN -> 1545 -> 64 -> 5 -> softmax(logits / τ)\n5-Modality Auto-Routing Acc: 99.8%",
             fc=BANK_FC, ec=BANK_EC, title_color=BANK_TXT, sub_color=BANK_TXT, title_size=8.8, sub_size=7.4, title_y=0.72, sub_y=0.31)
    draw_box(ax, c2_x, 3.00, c2_w, 0.94, "Causal Gate Prototype Bank",
             "G_bank ∈ [0,1]^(5×200)  (1,000 floats = 4 KB)\nG(x) = Σ_k π_k(x) · G_bank[k]  ∈ [B, 200]",
             fc=BANK_FC, ec=BANK_EC, lw=2.0, title_color=BANK_TXT, sub_color=BANK_TXT, title_size=8.9, sub_size=7.4, title_y=0.72, sub_y=0.31)
    draw_box(ax, c2_x, 4.26, c2_w, 0.90, "Split & Inject Per-Sample Gates",
             "g_enc [B, 12, 12] -> ViT Encoder (144)\ng_dec [B, 56]     -> MaskDecoder (56)",
             fc="#a7f3d0", ec=BANK_EC, lw=1.9, title_color=BANK_TXT, sub_color=BANK_TXT, title_size=8.8, sub_size=7.5, title_y=0.72, sub_y=0.31)

    arrow(ax, c1_x + c1_w, 0.91, c2_x, 1.04, color=BANK_EC, lw=1.6, label="x", lx=5.08, ly=0.80)
    arrow(ax, c1_x + c1_w, 1.98, c2_x, 1.32, color=BANK_EC, lw=1.6, label="pe", lx=5.08, ly=1.82)
    arrow(ax, c2_cx, 1.58, c2_cx, 1.90, color=BANK_EC, lw=1.7)
    arrow(ax, c2_cx, 2.68, c2_cx, 3.00, color=BANK_EC, lw=1.7)
    arrow(ax, c2_cx, 3.94, c2_cx, 4.26, color=BANK_EC, lw=1.7)

    # g_enc injection -> ViT Encoder CHG Gate
    poly_arrow(ax, [(c2_x, 4.71), (5.10, 4.71), (5.10, 5.21), (c1_x + c1_w, 5.21)],
               color=BANK_EC, lw=2.1, label="g_enc (144)", lx=5.10, ly=5.55, lcolor=BANK_TXT, lsize=7.8)

    # Upper group: Prompt Encoder & Token Sequence T (y=6.20..9.95, highest box top = 9.32 -> 0.63 clearance!)
    draw_group(ax, 5.55, 6.20, 4.10, 3.75, "Prompt Encoder & Token Sequence T", fc="#f8fafc", ec="#64748b", label_size=9.2)

    draw_box(ax, c2_x, 6.42, c2_w, 0.68, "User Prompt (Box / Noisy Box / 1-Pt)",
             "PromptEncoder -> sparse_prompt [B, 2, 768]", fc="#e2e8f0", ec="#334155", title_size=8.6, sub_size=7.4)
    draw_box(ax, c2_x, 7.38, c2_w, 0.86, "Learned Fixed Token Templates (13)",
             "0: iou(1) | 1-4: mask(4) | 5-8: sem(4)\n★ 9-12: expert_tokens (4) ★",
             fc=MOE_FC, ec=MOE_EC, title_color=MOE_TXT, sub_color=MOE_TXT, title_size=8.6, sub_size=7.4, title_y=0.72, sub_y=0.31)
    draw_box(ax, c2_x, 8.54, c2_w, 0.78, "Concatenate -> Sequence T",
             "T (code: queries) shape [B, 15, 768]\n(Fresh template for every image)",
             fc=FROZEN_FC, ec=FROZEN_EC, title_size=8.8, sub_size=7.4, title_y=0.71, sub_y=0.31)

    arrow(ax, c2_cx, 7.10, c2_cx, 7.38, ls=":")
    arrow(ax, c2_cx, 8.24, c2_cx, 8.54)

    # Decoder Key Finding card (aligned with Encoder Key Finding card at y=10.45)
    draw_box(ax, 5.55, 10.45, 4.10, 0.80, "Key Finding: Decoder r = 0.459",
             "56 Decoder heads are 3.7× more shared across modalities\nUniversal interfering heads: final.t2i H0 & H2",
             fc="#eff6ff", ec="#3b82f6", lw=1.5, title_color="#1e3a8a", sub_color="#1e40af", title_size=8.8, sub_size=7.5, title_y=0.73, sub_y=0.31)

    # =========================================================================
    # COLUMN 3: MaskDecoder TwoWayTransformer (X = 10.55 .. 15.85)
    # =========================================================================
    c3_x, c3_w = 11.00, 4.40
    c3_cx = c3_x + c3_w / 2.0

    # Outer group (y=0.50..11.25)
    draw_group(ax, 10.55, 0.50, 5.30, 10.75, "MaskDecoder: TwoWayTransformer", right_label="transformer.py", fc="#f8fafc", ec="#475569", lw=1.7, label_size=9.5)

    # Inner group: TwoWayAttentionBlock (×2) (y=3.35..10.60, highest box top = 9.96 -> 0.64 clearance!)
    draw_group(ax, 10.78, 3.35, 4.84, 7.25, "TwoWayAttentionBlock (×2: Layer 0 & Layer 1)", fc="#ffffff", ec="#94a3b8", lw=1.3, label_size=9.0)

    # ① self_attn
    draw_box(ax, c3_x, 9.10, c3_w, 0.86, "① self_attn (Q=T, K=T, V=T) + ★ Gate (16) ★",
             "Updates T [15, 768] (expert tokens read prompt box)\n2 layers × 8 heads = 16 gates (in All-56)",
             fc=GATE_FC, ec=GATE_EC, lw=1.8, title_color=GATE_TXT, sub_color=GATE_TXT, title_size=8.7, sub_size=7.4, title_y=0.72, sub_y=0.31)

    # ② cross_attn_t2i
    draw_box(ax, c3_x, 7.90, c3_w, 0.90, "② cross_attn_t2i (Q=T, K=I, V=I) + ★ Gate (16) ★",
             "Updates T [15, 768] (T extracts lesion features from I)\n⚠ Pre-router (old 16-head CHG caused ~110 route flips)",
             fc=GATE_FC, ec=GATE_EC, lw=1.8, title_color=GATE_TXT, sub_color=GATE_TXT, title_size=8.6, sub_size=7.3, title_y=0.72, sub_y=0.31)

    # ③ Split: Non-Expert MLP | MoTE (4 Experts)
    draw_box(ax, c3_x, 5.72, 1.76, 1.84, "Non-Expert T\n(11 tokens)",
             "0..8, 13..14\nFrozen MLP\n768->2048->768\n+ Res + Norm3",
             fc=FROZEN_FC, ec=FROZEN_EC, title_size=8.4, sub_size=7.3, title_y=0.78, sub_y=0.34)
    draw_box(ax, c3_x + 1.94, 5.72, 2.46, 1.84, "③ MoTE (4 Experts)",
             "T[9:13] × W_gate -> [4, 4]\nCol argmax -> Linear(768->64)\n-> dte / dteall / proj -> [4, 768]\n★ Row max -> token_scores[4]\n★ moe_idx = argmax (Layer 1)",
             fc=MOE_FC, ec=MOE_EC, lw=1.8, title_color=MOE_TXT, sub_color=MOE_TXT, title_size=8.6, sub_size=7.2, title_y=0.84, sub_y=0.39)

    # ④ cross_attn_i2t
    draw_box(ax, c3_x, 4.35, c3_w, 0.96, "④ cross_attn_i2t (Q=I, K=T, V=T) + ★ Gate (16) ★",
             "Updates I [1024, 768] (T highlights foreground pixels in I)\n✓ Layer 1 is STRICTLY POST-ROUTER (Step 2B, 0 route flips!)",
             fc=GATE_FC, ec=GATE_EC, lw=2.1, title_color=GATE_TXT, sub_color=GATE_TXT, title_size=8.6, sub_size=7.3, title_y=0.72, sub_y=0.31)

    # Loop note inside inner group
    ax.text(c3_cx, 3.74, "↻ Repeat ① → ② → ③ → ④ for Layer 1  (Layer 1 overwrites moe_idx)",
            ha="center", va="center", fontsize=7.9, style="italic", color="#334155", zorder=7,
            bbox=dict(boxstyle="round,pad=0.22", fc="#f1f5f9", ec="#cbd5e1", alpha=1.0))

    # ⑤ final_attn_t2i
    draw_box(ax, 10.95, 1.72, 4.50, 1.24, "⑤ final_attn_t2i (Q=T, K=I, V=I) + ★ Gate (8) ★",
             "Updates T [15, 768] (final read of highlighted image I)\n✓ STRICTLY POST-ROUTER (Step 2B: L1.i2t + final = 16 heads)\n★ Houses universal interfering heads H0 & H2 across all 5 modalities!",
             fc=GATE_FC, ec=GATE_EC, lw=2.3, title_color=GATE_TXT, sub_color=GATE_TXT, title_size=8.6, sub_size=7.3, title_y=0.78, sub_y=0.34)

    # Decoder gate formula pill (neatly inside Col 3!)
    draw_box(ax, 10.82, 0.72, 4.76, 0.72,
             "Decoder CHG: 16(self) + 16(t2i) + 16(i2t) + 8(final) = 56",
             "Each gated head:  out = (attn @ v) · clamp(g, 0, 1)  before out_proj",
             fc="#fff7ed", ec="#fb923c", lw=1.2, title_color=GATE_TXT, sub_color="#7c2d12", title_size=7.6, sub_size=7.2, title_y=0.68, sub_y=0.28)

    # Internal arrows inside MaskDecoder
    arrow(ax, c3_cx, 9.10, c3_cx, 8.80)
    arrow(ax, c3_x + 0.88, 7.90, c3_x + 0.88, 7.56)
    arrow(ax, c3_x + 3.17, 7.90, c3_x + 3.17, 7.56)
    arrow(ax, c3_x + 0.88, 5.72, c3_x + 0.88, 5.31)
    arrow(ax, c3_x + 3.17, 5.72, c3_x + 3.17, 5.31)
    arrow(ax, c3_cx, 4.35, c3_cx, 2.96)

    # Cross-column inputs into MaskDecoder:
    # 1) Image I [1024, 768] cleanly routed ABOVE Column 2's Prompt group (y=10.18 highway!)
    poly_arrow(ax, [(c1_x + c1_w, 9.61), (4.95, 9.61), (4.95, 10.18), (9.92, 10.18), (9.92, 8.35), (c3_x, 8.35)],
               color="#334155", lw=1.6, label="Image I [1024, 768]", lx=7.60, ly=10.18, lsize=7.8)
    # 2) Sequence T [15, 768] cleanly routed into ① self_attn
    poly_arrow(ax, [(c2_x + c2_w, 8.93), (10.30, 8.93), (10.30, 9.53), (c3_x, 9.53)],
               color="#334155", lw=1.6, label="T [15, 768]", lx=10.30, ly=9.25, lsize=7.5)
    # 3) g_dec (56) cleanly injected from ModalityCHGBank into MaskDecoder
    poly_arrow(ax, [(c2_x + c2_w, 4.71), (c3_x, 4.71)],
               color=BANK_EC, lw=2.1, label="g_dec (56)", lx=10.10, ly=5.00, lcolor=BANK_TXT, lsize=7.8)

    # =========================================================================
    # COLUMN 4: Mask Head & Output Routing (X = 17.05 .. 21.15)
    # =========================================================================
    c4_x, c4_w = 17.28, 3.45
    c4_cx = c4_x + c4_w / 2.0

    draw_group(ax, 17.05, 0.50, 4.10, 10.75, "Mask Head & Routing", right_label="mask_decoder.py", fc="#f8fafc", ec="#475569", lw=1.7, label_size=9.2)

    draw_box(ax, c4_x, 9.25, c4_w, 1.25, "Upsample Image I + ViT Skip",
             "I [32×32] -> DeConv×4 -> [96, 128, 128]\n+ expert_emb_enc(I) + compress(interm)\n(preserves fine vessel/boundary detail)",
             fc=FROZEN_FC, ec=FROZEN_EC, title_size=8.8, sub_size=7.3, title_y=0.78, sub_y=0.35)

    draw_box(ax, c4_x, 7.72, c4_w, 1.05, "4 Expert Output MLPs",
             "Final T[9:13] -> 4 × MLP(768 -> 96)\n-> expert_hyper_in [B, 4, 96]",
             fc=MOE_FC, ec=MOE_EC, title_color=MOE_TXT, sub_color=MOE_TXT, title_size=8.8, sub_size=7.4, title_y=0.72, sub_y=0.32)

    draw_box(ax, c4_x, 6.12, c4_w, 1.12, "Pixelwise Inner Product",
             "[B, 4, 96] @ [B, 96, 128×128]\n-> 4 Candidate Masks [M_0, M_1, M_2, M_3]\nShape: [B, 4, 128, 128]",
             fc="#f1f5f9", ec="#334155", lw=1.7, title_size=8.9, sub_size=7.3, title_y=0.78, sub_y=0.34)

    draw_box(ax, c4_x, 4.35, c4_w, 1.15, "Original Side-Branch (Hard)",
             "M_out = M[moe_idx]  (discards 3 masks)\nNon-differentiable argmax -> route drift\n(Fixed by 2B post-router or 2C soft train)",
             fc="#fee2e2", ec="#dc2626", lw=1.5, title_color="#991b1b", sub_color="#7f1d1d", title_size=8.6, sub_size=7.2, linestyle="--", title_y=0.78, sub_y=0.34)

    draw_box(ax, c4_x, 2.25, c4_w, 1.62, "★ NEW: 2C Soft-Routing / GUIDER ★",
             "Train (2C):  w = softmax(token_scores / τ)\n  M_out = Σ_e w_e · M_e  (smooth gradient!)\nEval (GUIDER):  Dirichlet α = 1 + softplus(z)\n  -> Uncertainty, ECE ↓13-34%, Failure AUROC",
             fc=SOFT_FC, ec=SOFT_EC, lw=2.2, title_color=SOFT_TXT, sub_color=SOFT_TXT, title_size=8.6, sub_size=7.2, title_y=0.83, sub_y=0.38)

    draw_box(ax, c4_x, 0.72, c4_w, 1.08, "Upsample 512×512 & Pure Dice Loss",
             "Removed mismatched IoU MSE & 20×Focal\n5-Mod Mean (Bank + 2C):\nGT +1.89 | Noisy +3.37 | 1-Pt +6.50 pp",
             fc="#dcfce7", ec="#16a34a", lw=1.9, title_color="#14532d", sub_color="#166534", title_size=8.6, sub_size=7.2, title_y=0.79, sub_y=0.34)

    # Vertical connections inside Column 4 (with clean right-gutter bypass for [M0..M3] -> 2C Soft!)
    arrow(ax, c4_cx, 9.25, c4_cx, 8.77, ls=":")
    arrow(ax, c4_cx, 7.72, c4_cx, 7.24)
    # Candidate masks -> Original Hard (straight down center)
    arrow(ax, c4_cx, 6.12, c4_cx, 5.50, color="#dc2626", ls="--", lw=1.5)
    # Candidate masks -> 2C Soft/GUIDER (clean right gutter x=20.94, zero box crossing!)
    poly_arrow(ax, [(c4_x + c4_w, 6.68), (20.94, 6.68), (20.94, 3.06), (c4_x + c4_w, 3.06)],
               color=SOFT_EC, lw=1.9)
    # 2C Soft/GUIDER -> Upsample & Loss
    arrow(ax, c4_cx, 2.25, c4_cx, 1.80, color="#16a34a", lw=1.9)

    # =========================================================================
    # CLEAN 3-LANE BUS BETWEEN COLUMN 3 AND COLUMN 4 (X = 15.85 .. 17.05)
    # =========================================================================
    # Lane A (x=16.10): Final I from ④ cross_attn_i2t -> Upsample Image I
    poly_arrow(ax, [(c3_x + c3_w, 4.83), (16.10, 4.83), (16.10, 9.88), (c4_x, 9.88)],
               color="#334155", lw=1.6, label="Final I", lx=16.10, ly=9.10, lsize=7.8)

    # Lane B (x=16.45): Final T[9:13] from ⑤ final_attn_t2i -> 4 Expert Output MLPs
    poly_arrow(ax, [(15.45, 2.34), (16.45, 2.34), (16.45, 8.24), (c4_x, 8.24)],
               color="#334155", lw=1.6, label="T[9:13]", lx=16.45, ly=7.45, lsize=7.8)

    # Lane C (x=16.78): Side-Branch token_scores / moe_idx from ③ MoTE -> Output Routing!
    poly_arrow(ax, [(c3_x + c3_w, 6.45), (16.78, 6.45), (16.78, 3.06), (c4_x, 3.06)],
               color="#2563eb", lw=1.9, ls="-.",
               label="Side-Branch:\ntoken_scores\n/ moe_idx", lx=16.58, ly=3.95, lcolor="#1e3a8a", lsize=7.4)
    # Branch tap from Lane C -> Original Hard box (moe_idx)
    arrow(ax, 16.78, 4.92, c4_x, 4.92, color="#dc2626", lw=1.4, ls="--")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved architecture diagram to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
