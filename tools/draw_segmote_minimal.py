"""Draw a minimalist, paper-style SegMoTE architecture diagram (Image -> 0/1 Binary Mask) with only module/attention types, hyperparameters, and tensor shapes."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path(__file__).resolve().parents[1]
OUT_PATH = REPO / "outputs" / "multimodal_5mod_study" / "figures" / "fig_segmote_minimal.png"


def draw_box(ax, x, y, w, h, title, sub="", *, fc="#f1f5f9", ec="#475569", lw=1.5,
             tc="#0f172a", sc="#334155", ts=9.6, ss=8.1, ls="-", radius=0.14,
             zorder=3, ty=0.66, sy=0.28):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    ))
    cx = x + w / 2.0
    if sub:
        ax.text(cx, y + h * ty, title, ha="center", va="center",
                fontsize=ts, fontweight="bold", color=tc, zorder=zorder + 1)
        ax.text(cx, y + h * sy, sub, ha="center", va="center",
                fontsize=ss, color=sc, zorder=zorder + 1, linespacing=1.25)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=ts, fontweight="bold", color=tc, zorder=zorder + 1)


def draw_group(ax, x, y, w, h, label, *, fc="#f8fafc", ec="#94a3b8", lw=1.5,
               tc="#1e293b", ts=10.0, ls="--", zorder=1):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.22",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    ))
    ax.text(x + 0.18, y + h - 0.14, label, ha="left", va="top",
            fontsize=ts, fontweight="bold", color=tc, zorder=zorder + 1)


def arrow(ax, x1, y1, x2, y2, *, color="#334155", lw=1.6, ls="-", zorder=5,
          label=None, lx=None, ly=None, lcolor=None, lsize=7.8):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=12,
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    ))
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2.0
        my = ly if ly is not None else (y1 + y2) / 2.0
        ax.text(mx, my, label, ha="center", va="center", fontsize=lsize,
                fontweight="bold", color=lcolor or color, zorder=zorder + 2,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))


def poly_arrow(ax, pts, *, color="#334155", lw=1.6, ls="-", zorder=5,
               label=None, lx=None, ly=None, lcolor=None, lsize=7.8):
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, linewidth=lw, linestyle=ls, solid_capstyle="round",
                solid_joinstyle="round", zorder=zorder)
    ax.add_patch(FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle="-|>", mutation_scale=12,
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    ))
    if label and lx is not None and ly is not None:
        ax.text(lx, ly, label, ha="center", va="center", fontsize=lsize,
                fontweight="bold", color=lcolor or color, zorder=zorder + 2,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))


def main():
    fig, ax = plt.subplots(figsize=(19.2, 10.0), facecolor="white")
    ax.set_xlim(0, 19.2)
    ax.set_ylim(0, 10.0)
    ax.axis("off")

    # Palette
    IMG_FC, IMG_EC, IMG_TC = "#e2e8f0", "#334155", "#0f172a"
    BASE_FC, BASE_EC, BASE_TC = "#f1f5f9", "#64748b", "#1e293b"
    TOK_FC, TOK_EC, TOK_TC = "#dbeafe", "#2563eb", "#1e3a8a"
    MOE_FC, MOE_EC, MOE_TC = "#fef9c3", "#ca8a04", "#854d0e"
    SKIP_FC, SKIP_EC, SKIP_TC = "#ede9fe", "#7c3aed", "#4c1d95"
    SEL_FC, SEL_EC, SEL_TC = "#fee2e2", "#dc2626", "#991b1b"
    OUT_FC, OUT_EC, OUT_TC = "#dcfce7", "#16a34a", "#14532d"

    # Title
    ax.text(9.6, 9.66, "SegMoTE Architecture  (Image  →  0/1 Binary Mask)",
            ha="center", va="center", fontsize=15.5, fontweight="bold", color="#0f172a")

    # Minimal Legend
    ly = 9.08
    draw_box(ax, 2.30, ly, 2.15, 0.34, "Image Path (I)", fc=IMG_FC, ec=IMG_EC, tc=IMG_TC, ts=8.4)
    draw_box(ax, 4.70, ly, 2.15, 0.34, "Token Path (T)", fc=TOK_FC, ec=TOK_EC, tc=TOK_TC, ts=8.4)
    draw_box(ax, 7.10, ly, 2.30, 0.34, "MoTE (4 Experts)", fc=MOE_FC, ec=MOE_EC, tc=MOE_TC, ts=8.4)
    draw_box(ax, 9.65, ly, 2.30, 0.34, "Block-2 Skip Path", fc=SKIP_FC, ec=SKIP_EC, tc=SKIP_TC, ts=8.4)
    draw_box(ax, 12.20, ly, 2.25, 0.34, "Hard Select (moe_idx)", fc=SEL_FC, ec=SEL_EC, tc=SEL_TC, ts=8.4, ls="--")
    draw_box(ax, 14.70, ly, 2.20, 0.34, "0/1 Binary Mask", fc=OUT_FC, ec=OUT_EC, tc=OUT_TC, ts=8.4)

    # =========================================================================
    # COL 1: ViT-B Image Encoder (X = 0.40 .. 4.30)
    # =========================================================================
    draw_group(ax, 0.40, 0.65, 3.90, 8.15, "1. Image Encoder (ViT-B)", ec="#64748b")
    c1_x, c1_w = 0.68, 3.34
    c1_cx = c1_x + c1_w / 2.0

    draw_box(ax, c1_x, 7.52, c1_w, 0.72, "Input Image x", "[1, 3, 512, 512]", fc=IMG_FC, ec=IMG_EC, tc=IMG_TC)
    draw_box(ax, c1_x, 6.44, c1_w, 0.72, "PatchEmbed + PosEmb", "16×16, s=16  →  [1, 32, 32, 768]", fc=BASE_FC, ec=BASE_EC, tc=BASE_TC)

    # Inner ViT x12
    draw_group(ax, 0.58, 2.25, 3.54, 3.82, "ViT Block ×12", fc="#ffffff", ec="#94a3b8", lw=1.2, ts=9.2)
    draw_box(ax, 0.76, 4.78, 3.18, 0.76, "LN + Window / Global MHSA", "12H, Dk=64, W=14 (Global: L2,5,8,11)", fc=BASE_FC, ec=BASE_EC, tc=BASE_TC, ts=8.9, ss=7.6)
    draw_box(ax, 0.76, 3.68, 3.18, 0.72, "LN + FFN (MLP) + Res", "768 → 3072 → 768  |  [1, 32, 32, 768]", fc=BASE_FC, ec=BASE_EC, tc=BASE_TC, ts=8.9, ss=7.7)
    draw_box(ax, 0.76, 2.52, 3.18, 0.72, "Block-2 Tap → interm", "[1, 32, 32, 768]", fc=SKIP_FC, ec=SKIP_EC, tc=SKIP_TC, sc=SKIP_TC, ts=8.9, ss=7.9)

    draw_box(ax, c1_x, 0.96, c1_w, 0.78, "ViT Neck (Conv 1×1, 3×3)", "image_emb: [1, 768, 32, 32]", fc=IMG_FC, ec=IMG_EC, tc=IMG_TC)

    arrow(ax, c1_cx, 7.52, c1_cx, 7.16)
    arrow(ax, c1_cx, 6.44, c1_cx, 5.54)
    arrow(ax, c1_cx, 4.78, c1_cx, 4.40)
    arrow(ax, c1_cx, 3.68, c1_cx, 3.24, color=SKIP_EC, ls="--")
    arrow(ax, c1_cx, 2.25, c1_cx, 1.74)

    # =========================================================================
    # COL 2: Prompt & Sequence Assembly (X = 4.90 .. 8.50)
    # =========================================================================
    draw_group(ax, 4.90, 0.65, 3.60, 8.15, "2. Prompts & Assembly", ec="#64748b")
    c2_x, c2_w = 5.18, 3.04
    c2_cx = c2_x + c2_w / 2.0

    draw_box(ax, c2_x, 7.42, c2_w, 0.82, "PromptEncoder (Box / Pt)", "sparse [1,2,768] | dense [1,768,32,32]", fc=TOK_FC, ec=TOK_EC, tc=TOK_TC, sc=TOK_TC, ts=9.1, ss=7.5)
    draw_box(ax, c2_x, 6.18, c2_w, 0.84, "Learned Tokens (13)", "iou(1) | mask(4) | sem(4) | expert(4)", fc=MOE_FC, ec=MOE_EC, tc=MOE_TC, sc=MOE_TC, ts=9.1, ss=7.7)
    draw_box(ax, c2_x, 4.88, c2_w, 0.80, "Concat → Sequence T", "[1, 15, 768]  (T[9:13] = 4 experts)", fc=TOK_FC, ec=TOK_EC, lw=1.9, tc=TOK_TC, sc=TOK_TC, ts=9.2, ss=7.8)
    draw_box(ax, c2_x, 3.30, c2_w, 0.84, "Add dense + Flatten → I", "[1, 768, 32, 32] → [1, 1024, 768]", fc=IMG_FC, ec=IMG_EC, lw=1.9, tc=IMG_TC, ts=9.1, ss=7.8)
    draw_box(ax, c2_x, 0.96, c2_w, 0.84, "Enc(image_emb) + Compress", "expert_feat: [1, 96, 128, 128]", fc=SKIP_FC, ec=SKIP_EC, tc=SKIP_TC, sc=SKIP_TC, ts=8.9, ss=7.8)

    # Internal & Col 1 -> Col 2 arrows
    poly_arrow(ax, [(c2_x + c2_w, 7.83), (8.38, 7.83), (8.38, 5.28), (c2_x + c2_w, 5.28)], color=TOK_EC, lw=1.4)
    arrow(ax, c2_cx, 6.18, c2_cx, 5.68, color=MOE_EC)
    poly_arrow(ax, [(c2_x, 7.83), (5.04, 7.83), (5.04, 3.72), (c2_x, 3.72)], color="#64748b", lw=1.2, ls="--")

    # image_emb -> Flatten I & expert_feat
    poly_arrow(ax, [(c1_x + c1_w, 1.35), (4.60, 1.35), (4.60, 3.72), (c2_x, 3.72)], color=IMG_EC, lw=1.7)
    arrow(ax, 4.60, 1.35, c2_x, 1.35, color=SKIP_EC, lw=1.4, ls="--")
    # Block-2 interm -> expert_feat
    poly_arrow(ax, [(3.94, 2.88), (4.48, 2.88), (4.48, 1.54), (c2_x, 1.54)], color=SKIP_EC, lw=1.5, ls="--")

    # =========================================================================
    # COL 3: MaskDecoder TwoWayTransformer (X = 9.15 .. 13.85)
    # =========================================================================
    draw_group(ax, 9.15, 0.65, 4.70, 8.15, "3. MaskDecoder (TwoWayTransformer)", ec="#475569", lw=1.6)
    m_x, m_w = 9.52, 3.96
    m_cx = m_x + m_w / 2.0

    # Inner TwoWayBlock x2
    draw_group(ax, 9.35, 2.22, 4.30, 6.08, "TwoWayBlock ×2  (Layer 0 → Layer 1)", fc="#ffffff", ec="#94a3b8", lw=1.3, ts=9.2)

    draw_box(ax, m_x, 7.08, m_w, 0.72, "Self-Attn  (Q=K=V=T)", "8H, Dk=96  →  T [1, 15, 768]", fc=TOK_FC, ec=TOK_EC, tc=TOK_TC, sc=TOK_TC, ts=9.2, ss=7.9)
    draw_box(ax, m_x, 6.02, m_w, 0.72, "Cross-Attn T→I  (Q=T, K=V=I)", "8H, Dk=48  →  T [1, 15, 768]", fc=TOK_FC, ec=TOK_EC, tc=TOK_TC, sc=TOK_TC, ts=9.2, ss=7.9)

    # Split: FFN (11 tokens) | MoTE (T[9:13])
    draw_box(ax, m_x, 3.92, 1.54, 1.68, "FFN (11 tok)", "0..8, 13..14\n768→2048→768", fc=BASE_FC, ec=BASE_EC, tc=BASE_TC, ts=8.8, ss=7.6, ty=0.73, sy=0.33)
    draw_box(ax, m_x + 1.72, 3.92, 2.24, 1.68, "MoTE (T[9:13], 4E)", "W_gate [4×4] → col argmax\n4×(768→64→768)\nrow max → token_scores[4]\nmoe_idx = argmax (L1)", fc=MOE_FC, ec=MOE_EC, lw=1.9, tc=MOE_TC, sc=MOE_TC, ts=8.8, ss=7.4, ty=0.82, sy=0.37)

    draw_box(ax, m_x, 2.52, m_w, 0.74, "Cross-Attn I→T  (Q=I, K=V=T)", "8H, Dk=48  →  I [1, 1024, 768]", fc=IMG_FC, ec=IMG_EC, tc=IMG_TC, ts=9.2, ss=7.9)

    # Final Cross-Attn T->I
    draw_box(ax, m_x, 0.96, m_w, 0.84, "Final Cross-Attn T→I + Norm", "8H, Dk=48  →  T[9:13] [1, 4, 768]", fc=TOK_FC, ec=TOK_EC, lw=1.8, tc=TOK_TC, sc=TOK_TC, ts=9.2, ss=7.9)

    # Col 2 -> Col 3 arrows
    poly_arrow(ax, [(c2_x + c2_w, 5.28), (8.78, 5.28), (8.78, 7.44), (m_x, 7.44)], color=TOK_EC, lw=1.7, label="T", lx=8.78, ly=6.55, lcolor=TOK_TC)
    poly_arrow(ax, [(c2_x + c2_w, 3.72), (8.98, 3.72), (8.98, 6.38), (m_x, 6.38)], color=IMG_EC, lw=1.7, label="Img I", lx=8.98, ly=5.05, lsize=7.4)

    # Internal Col 3 arrows
    arrow(ax, m_cx, 7.08, m_cx, 6.74, color=TOK_EC)
    arrow(ax, m_x + 0.77, 6.02, m_x + 0.77, 5.60, color=BASE_EC)
    arrow(ax, m_x + 2.84, 6.02, m_x + 2.84, 5.60, color=MOE_EC, lw=1.7)
    arrow(ax, m_x + 0.77, 3.92, m_x + 0.77, 3.26, color=BASE_EC)
    arrow(ax, m_x + 2.84, 3.92, m_x + 2.84, 3.26, color=MOE_EC, lw=1.7)
    arrow(ax, m_cx, 2.52, m_cx, 1.80, color=TOK_EC)

    # =========================================================================
    # COL 4: Mask Head -> 0/1 Binary Matrix (X = 14.70 .. 18.75)
    # =========================================================================
    draw_group(ax, 14.70, 0.65, 4.05, 8.15, "4. Mask Head → 0/1 Matrix", ec="#475569", lw=1.6)
    c4_x, c4_w = 14.96, 3.53
    c4_cx = c4_x + c4_w / 2.0

    draw_box(ax, c4_x, 7.42, c4_w, 0.84, "DeConv ×4 + expert_feat", "I [32×32] → [1, 96, 128, 128]", fc=IMG_FC, ec=IMG_EC, tc=IMG_TC, ts=9.2, ss=7.9)
    draw_box(ax, c4_x, 6.18, c4_w, 0.78, "4× Expert MLP (3-layer)", "768 → 96  →  [1, 4, 96]", fc=MOE_FC, ec=MOE_EC, tc=MOE_TC, sc=MOE_TC, ts=9.2, ss=7.9)
    draw_box(ax, c4_x, 4.86, c4_w, 0.84, "Inner Product (MatMul)", "[1,4,96] @ [1,96,128²] → [1, 4, 128, 128]", fc=BASE_FC, ec=IMG_EC, lw=1.7, tc=IMG_TC, ts=9.2, ss=7.6)
    draw_box(ax, c4_x, 3.52, c4_w, 0.84, "Hard Select  M[moe_idx]", "[1, 4, 128, 128] → [1, 1, 128, 128]", fc=SEL_FC, ec=SEL_EC, lw=1.8, ls="--", tc=SEL_TC, sc=SEL_TC, ts=9.2, ss=7.9)
    draw_box(ax, c4_x, 2.22, c4_w, 0.80, "Bilinear Interp + Sigmoid", "[1, 1, H, W]  ∈  (0, 1)", fc=TOK_FC, ec=TOK_EC, tc=TOK_TC, sc=TOK_TC, ts=9.2, ss=7.9)
    draw_box(ax, c4_x, 0.92, c4_w, 0.86, "Threshold  (prob > 0.5)", "Output: [H, W] ∈ {0, 1} Binary Mask", fc=OUT_FC, ec=OUT_EC, lw=2.3, tc=OUT_TC, sc=OUT_TC, ts=9.6, ss=8.1)

    # Col 4 internal arrows
    poly_arrow(ax, [(c4_x + c4_w, 7.84), (18.63, 7.84), (18.63, 5.28), (c4_x + c4_w, 5.28)], color=IMG_EC, lw=1.5)
    arrow(ax, c4_cx, 6.18, c4_cx, 5.70, color=MOE_EC, lw=1.6)
    arrow(ax, c4_cx, 4.86, c4_cx, 4.36, color=SEL_EC, lw=1.7)
    arrow(ax, c4_cx, 3.52, c4_cx, 3.02, color=TOK_EC, lw=1.7)
    arrow(ax, c4_cx, 2.22, c4_cx, 1.78, color=OUT_EC, lw=2.0)

    # =========================================================================
    # CLEAN 3-LANE BUS (Col 3 -> Col 4) + Bottom Skip Highway (Col 2 -> Col 4)
    # =========================================================================
    # 1) Final I -> DeConv x4 (x=14.08)
    poly_arrow(ax, [(m_x + m_w, 2.89), (14.08, 2.89), (14.08, 7.84), (c4_x, 7.84)],
               color=IMG_EC, lw=1.7, label="Final I", lx=14.08, ly=7.20, lsize=7.4)
    # 2) Final T[9:13] -> 4x Expert MLP (x=14.32)
    poly_arrow(ax, [(m_x + m_w, 1.38), (14.32, 1.38), (14.32, 6.57), (c4_x, 6.57)],
               color=TOK_EC, lw=1.7, label="T[9:13]", lx=14.32, ly=5.65, lcolor=TOK_TC, lsize=7.4)
    # 3) Side-branch moe_idx -> Hard Select (x=14.54)
    poly_arrow(ax, [(m_x + m_w, 4.76), (14.54, 4.76), (14.54, 3.94), (c4_x, 3.94)],
               color=SEL_EC, lw=1.9, ls="--", label="moe_idx", lx=14.42, ly=4.42, lcolor=SEL_TC, lsize=7.4)

    # 4) Bottom Skip Highway: expert_feat (Col 2) -> DeConv x4 (Col 4 right edge)
    poly_arrow(ax, [(c2_cx, 0.96), (c2_cx, 0.34), (18.92, 0.34), (18.92, 8.05), (c4_x + c4_w, 8.05)],
               color=SKIP_EC, lw=1.5, ls="--", label="expert_feat [1, 96, 128, 128]", lx=11.50, ly=0.34, lcolor=SKIP_TC, lsize=7.8)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved minimalist SegMoTE architecture diagram to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
