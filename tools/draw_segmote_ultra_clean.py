"""Draw an ultra-clean, 11-block core SegMoTE architecture diagram (Image -> 0/1 Mask Matrix)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path(__file__).resolve().parents[1]
OUT_PATH = REPO / "outputs" / "multimodal_5mod_study" / "figures" / "fig_segmote_ultra_clean.png"


def draw_box(ax, x, y, w, h, title, sub="", *, fc="#f1f5f9", ec="#475569", lw=1.6,
             tc="#0f172a", sc="#334155", ts=10.5, ss=8.8, ls="-", radius=0.16,
             zorder=3, ty=0.65, sy=0.28):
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
                fontsize=ss, color=sc, zorder=zorder + 1, linespacing=1.22)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=ts, fontweight="bold", color=tc, zorder=zorder + 1)


def draw_group(ax, x, y, w, h, label, *, fc="#f8fafc", ec="#94a3b8", lw=1.4,
               tc="#334155", ts=10.2, ls="--", zorder=1):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.22",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    ))
    ax.text(x + 0.18, y + h - 0.14, label, ha="left", va="top",
            fontsize=ts, fontweight="bold", color=tc, zorder=zorder + 1)


def arrow(ax, x1, y1, x2, y2, *, color="#334155", lw=1.8, ls="-", zorder=5,
          label=None, lx=None, ly=None, lcolor=None, lsize=8.6):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=13,
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    ))
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2.0
        my = ly if ly is not None else (y1 + y2) / 2.0
        ax.text(mx, my, label, ha="center", va="center", fontsize=lsize,
                fontweight="bold", color=lcolor or color, zorder=zorder + 2,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))


def poly_arrow(ax, pts, *, color="#334155", lw=1.8, ls="-", zorder=5,
               label=None, lx=None, ly=None, lcolor=None, lsize=8.6):
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, linewidth=lw, linestyle=ls, solid_capstyle="round",
                solid_joinstyle="round", zorder=zorder)
    ax.add_patch(FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle="-|>", mutation_scale=13,
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    ))
    if label and lx is not None and ly is not None:
        ax.text(lx, ly, label, ha="center", va="center", fontsize=lsize,
                fontweight="bold", color=lcolor or color, zorder=zorder + 2,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))


def main():
    fig, ax = plt.subplots(figsize=(15.6, 8.2), facecolor="white")
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    # Clean Minimal Palette
    IMG_FC, IMG_EC, IMG_TC = "#e2e8f0", "#334155", "#0f172a"
    TOK_FC, TOK_EC, TOK_TC = "#dbeafe", "#2563eb", "#1e3a8a"
    MOE_FC, MOE_EC, MOE_TC = "#fef9c3", "#ca8a04", "#854d0e"
    SEL_FC, SEL_EC, SEL_TC = "#fee2e2", "#dc2626", "#991b1b"
    OUT_FC, OUT_EC, OUT_TC = "#dcfce7", "#16a34a", "#14532d"

    # Title
    ax.text(7.8, 7.82, "SegMoTE Core Architecture",
            ha="center", va="center", fontsize=16.5, fontweight="bold", color="#0f172a")

    # =========================================================================
    # LEFT COLUMN: Inputs & ViT-B Encoder (X = 0.45 .. 4.05)
    # =========================================================================
    lx, lw = 0.55, 3.45
    lcx = lx + lw / 2.0

    draw_box(ax, lx, 6.20, lw, 0.88, "Input Image x", "[1, 3, 512, 512]", fc=IMG_FC, ec=IMG_EC, tc=IMG_TC)
    draw_box(ax, lx, 4.55, lw, 1.05, "ViT-B Encoder (×12)", "12H, Dk=64  |  Patch 16×16\n→  I  [1, 1024, 768]", fc="#f1f5f9", ec="#475569", tc="#0f172a", ty=0.70, sy=0.29)
    draw_box(ax, lx, 1.50, lw, 1.15, "Prompt + 13 Tokens", "Box / Point + Fixed Templates\n→  T  [1, 15, 768]  (T[9:13]: 4E)", fc=TOK_FC, ec=TOK_EC, tc=TOK_TC, sc=TOK_TC, ty=0.70, sy=0.29)

    arrow(ax, lcx, 6.20, lcx, 5.60, color=IMG_EC)

    # =========================================================================
    # CENTER COLUMN: MaskDecoder (X = 4.95 .. 9.65)
    # =========================================================================
    draw_group(ax, 4.95, 0.45, 4.70, 6.95, "MaskDecoder (TwoWayTransformer)", ec="#475569", lw=1.6, ts=10.6)
    cx, cw = 5.30, 4.00
    ccx = cx + cw / 2.0

    # Inner TwoWayBlock ×2
    draw_group(ax, 5.12, 1.85, 4.36, 5.05, "TwoWayBlock ×2  (L0 → L1)", fc="#ffffff", ec="#94a3b8", lw=1.3, ts=9.6)

    draw_box(ax, cx, 5.65, cw, 0.78, "Self-Attn  (T → T)", "8H, Dk=96", fc=TOK_FC, ec=TOK_EC, tc=TOK_TC, sc=TOK_TC)
    draw_box(ax, cx, 4.52, cw, 0.78, "Cross-Attn  (T → I)", "8H, Dk=48", fc=TOK_FC, ec=TOK_EC, tc=TOK_TC, sc=TOK_TC)
    draw_box(ax, cx, 3.30, cw, 0.88, "MoTE Router  (T[9:13], 4E)", "W_gate [4×4]  |  768→64→768  →  moe_idx", fc=MOE_FC, ec=MOE_EC, lw=2.0, tc=MOE_TC, sc=MOE_TC, ts=10.2, ss=8.4)
    draw_box(ax, cx, 2.12, cw, 0.78, "Cross-Attn  (I → T)", "8H, Dk=48", fc=IMG_FC, ec=IMG_EC, tc=IMG_TC)

    # Final Cross-Attn
    draw_box(ax, cx, 0.72, cw, 0.82, "Final Cross-Attn  (T → I)", "8H, Dk=48  →  T[9:13] [1, 4, 768]", fc=TOK_FC, ec=TOK_EC, lw=1.8, tc=TOK_TC, sc=TOK_TC)

    # Left -> Center arrows
    poly_arrow(ax, [(lx + lw, 5.07), (4.68, 5.07), (4.68, 4.91), (cx, 4.91)], color=IMG_EC, label="I", lx=4.74, ly=5.26)
    poly_arrow(ax, [(lx + lw, 2.08), (4.36, 2.08), (4.36, 6.04), (cx, 6.04)], color=TOK_EC, label="T", lx=4.36, ly=3.95, lcolor=TOK_TC)

    # Center internal arrows
    arrow(ax, ccx, 5.65, ccx, 5.30, color=TOK_EC)
    arrow(ax, ccx, 4.52, ccx, 4.18, color=MOE_EC)
    arrow(ax, ccx, 3.30, ccx, 2.90, color=IMG_EC)
    arrow(ax, ccx, 2.12, ccx, 1.54, color=TOK_EC)

    # =========================================================================
    # RIGHT COLUMN: Mask Head -> 0/1 Matrix (X = 10.65 .. 15.15)
    # =========================================================================
    draw_group(ax, 10.65, 0.45, 4.50, 6.95, "Mask Head → 0/1 Matrix", ec="#475569", lw=1.6, ts=10.6)
    rx, rw = 10.92, 3.96
    rcx = rx + rw / 2.0

    # Top split: DeConv x4 (I) | 4x MLP (T[9:13])
    draw_box(ax, rx, 5.64, 1.90, 0.92, "DeConv ×4", "[1, 96, 128, 128]", fc=IMG_FC, ec=IMG_EC, tc=IMG_TC, ts=10.0, ss=8.2)
    draw_box(ax, rx + 2.06, 5.64, 1.90, 0.92, "4× Expert MLP", "768→96  [1,4,96]", fc=MOE_FC, ec=MOE_EC, tc=MOE_TC, sc=MOE_TC, ts=10.0, ss=8.2)

    draw_box(ax, rx, 4.44, rw, 0.84, "Inner Product", "4 Masks  [1, 4, 128, 128]", fc="#f1f5f9", ec=IMG_EC, lw=1.7, tc=IMG_TC)
    draw_box(ax, rx, 3.18, rw, 0.84, "Hard Select  M[moe_idx]", "[1, 1, 128, 128]", fc=SEL_FC, ec=SEL_EC, lw=1.9, ls="--", tc=SEL_TC, sc=SEL_TC)
    draw_box(ax, rx, 1.94, rw, 0.82, "Interp + Sigmoid  (> 0.5)", "[1, 1, H, W]  →  Binary", fc=TOK_FC, ec=TOK_EC, tc=TOK_TC, sc=TOK_TC)
    draw_box(ax, rx, 0.72, rw, 0.84, "0/1 Mask Matrix", "[H, W] ∈ {0, 1}", fc=OUT_FC, ec=OUT_EC, lw=2.4, tc=OUT_TC, sc=OUT_TC, ts=11.0, ss=9.2)

    # Right internal arrows
    arrow(ax, rx + 0.95, 5.64, rx + 0.95, 5.28, color=IMG_EC)
    arrow(ax, rx + 3.01, 5.64, rx + 3.01, 5.28, color=MOE_EC)
    arrow(ax, rcx, 4.44, rcx, 4.02, color=SEL_EC)
    arrow(ax, rcx, 3.18, rcx, 2.76, color=TOK_EC)
    arrow(ax, rcx, 1.94, rcx, 1.56, color=OUT_EC, lw=2.1)

    # =========================================================================
    # CENTER -> RIGHT CLEAN 3-LINE CONNECTION
    # =========================================================================
    # 1) Final I (Cross-Attn I->T -> DeConv x4)
    poly_arrow(ax, [(cx + cw, 2.51), (9.95, 2.51), (9.95, 6.10), (rx, 6.10)],
               color=IMG_EC, lw=1.8, label="Final I", lx=9.95, ly=5.55, lsize=8.2)

    # 2) Final T[9:13] (Final Cross-Attn -> top of 4x Expert MLP, clean gap below header!)
    poly_arrow(ax, [(cx + cw, 1.13), (10.25, 1.13), (10.25, 6.84), (rx + 3.01, 6.84), (rx + 3.01, 6.56)],
               color=TOK_EC, lw=1.8, label="T[9:13]", lx=12.10, ly=6.84, lcolor=TOK_TC, lsize=8.2)

    # 3) Side-branch moe_idx (MoTE -> Hard Select, nearly straight!)
    poly_arrow(ax, [(cx + cw, 3.60), (rx, 3.60)],
               color=SEL_EC, lw=2.1, ls="--", label="moe_idx", lx=10.15, ly=3.87, lcolor=SEL_TC, lsize=8.4)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved ultra-clean SegMoTE architecture diagram to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
