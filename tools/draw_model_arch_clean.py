"""Draw a clean, single-flow Chinese model architecture diagram from Input Image & ViT to Final Segmentation Mask, marking every modification clearly."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path(__file__).resolve().parents[1]
OUT_PATH = REPO / "outputs" / "multimodal_5mod_study" / "figures" / "fig_model_arch_clean.png"

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Droid Sans Fallback", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def draw_box(ax, x, y, w, h, title, sub="", *, fc="#f8fafc", ec="#64748b", lw=1.5,
             tc="#0f172a", sc="#475569", ts=9.8, ss=8.1, ls="-", radius=0.14,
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
                fontsize=ss, color=sc, zorder=zorder + 1, linespacing=1.28)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=ts, fontweight="bold", color=tc, zorder=zorder + 1)


def draw_group(ax, x, y, w, h, title, *, fc="#f8fafc", ec="#94a3b8", lw=1.5,
               tc="#1e293b", ts=10.2, ls="--", zorder=1):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.22",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    ))
    ax.text(x + 0.20, y + h - 0.16, title, ha="left", va="top",
            fontsize=ts, fontweight="bold", color=tc, zorder=zorder + 1)


def arrow(ax, x1, y1, x2, y2, *, color="#475569", lw=1.6, ls="-", zorder=5,
          label=None, lx=None, ly=None, lcolor=None, lsize=8.0):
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
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92))


def poly_arrow(ax, pts, *, color="#475569", lw=1.6, ls="-", zorder=5,
               label=None, lx=None, ly=None, lcolor=None, lsize=8.0):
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
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92))


def badge(ax, x, y, text, *, fc="#ffedd5", ec="#ea580c", tc="#9a3412", ts=7.8, ha="left", zorder=7):
    ax.text(x, y, text, ha=ha, va="center", fontsize=ts, fontweight="bold", color=tc, zorder=zorder,
            bbox=dict(boxstyle="round,pad=0.22", fc=fc, ec=ec, lw=1.2))


def main():
    fig, ax = plt.subplots(figsize=(19.6, 10.8), facecolor="white")
    ax.set_xlim(0, 19.6)
    ax.set_ylim(0, 10.8)
    ax.axis("off")

    # Color Palette
    GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC = "#f1f5f9", "#64748b", "#1e293b", "#475569"
    ORG_FC, ORG_EC, ORG_TC, ORG_SC = "#ffedd5", "#ea580c", "#9a3412", "#c2410c"
    GRN_FC, GRN_EC, GRN_TC, GRN_SC = "#dcfce7", "#16a34a", "#14532d", "#166534"
    BLU_FC, BLU_EC, BLU_TC, BLU_SC = "#dbeafe", "#2563eb", "#1e3a8a", "#1d4ed8"
    YEL_FC, YEL_EC, YEL_TC, YEL_SC = "#fef9c3", "#ca8a04", "#854d0e", "#a16207"
    PUR_FC, PUR_EC, PUR_TC = "#f3e8ff", "#9333ea", "#6b21a8"
    RED_FC, RED_EC, RED_TC = "#fee2e2", "#dc2626", "#991b1b"

    # =========================================================================
    # TITLE & LEGEND
    # =========================================================================
    ax.text(9.8, 10.42, "SegMoTE + CHG 完整模型架构图（从 ViT 编码到最终掩码图像）",
            ha="center", va="center", fontsize=16.5, fontweight="bold", color="#0f172a")
    ax.text(9.8, 10.04, "主干权重全部冻结（灰色），彩色模块与标注为我们的全部修改（2A / 2B / 2C / Encoder-144 / 多模态路由库）",
            ha="center", va="center", fontsize=9.8, color="#475569")

    ly = 9.48
    draw_box(ax, 1.45, ly, 3.05, 0.36, "灰色 = 冻结原版主干", fc=GRAY_FC, ec=GRAY_EC, tc=GRAY_TC, ts=8.7)
    draw_box(ax, 4.75, ly, 3.65, 0.36, "橙色 = 新增 CHG 头门控 (共 200 头)", fc=ORG_FC, ec=ORG_EC, tc=ORG_TC, ts=8.7, lw=1.8)
    draw_box(ax, 8.65, ly, 3.25, 0.36, "黄色 = 原版 MoTE (4 专家)", fc=YEL_FC, ec=YEL_EC, tc=YEL_TC, ts=8.7)
    draw_box(ax, 12.15, ly, 3.15, 0.36, "蓝色 = 2C 可微软融合", fc=BLU_FC, ec=BLU_EC, tc=BLU_TC, ts=8.7, lw=1.8)
    draw_box(ax, 15.55, ly, 2.75, 0.36, "绿色 = 多模态扩展 / 输出", fc=GRN_FC, ec=GRN_EC, tc=GRN_TC, ts=8.7, lw=1.8)

    # =========================================================================
    # STAGE 1 (LEFT): 输入图像 -> ViT-B Image Encoder (X = 0.45 .. 4.95)
    # =========================================================================
    draw_group(ax, 0.45, 0.45, 4.55, 8.75, "阶段一：ViT-B 图像编码器", fc="#f8fafc", ec="#64748b", lw=1.6)
    c1_x, c1_w = 0.75, 3.95
    c1_cx = c1_x + c1_w / 2.0

    # Top-down inside Stage 1
    draw_box(ax, c1_x, 7.95, c1_w, 0.72, "输入医学图像 x", "形状 [3, 512, 512]（支持 5 种模态）", fc="#e2e8f0", ec="#334155")
    draw_box(ax, c1_x, 6.90, c1_w, 0.68, "切块 Patch Embed + 位置编码", "16×16 切块 → [32×32, 768]", fc=GRAY_FC, ec=GRAY_EC)

    # Inner ViT Block x12
    draw_group(ax, 0.65, 3.30, 4.15, 3.25, "ViT Block × 12 层", fc="#ffffff", ec="#94a3b8", lw=1.3, ts=9.2)
    draw_box(ax, 0.88, 5.45, 3.69, 0.62, "Multi-Head Self-Attention", "12 个注意力头（冻结权重）", fc=GRAY_FC, ec=GRAY_EC, ts=9.2, ss=7.9)
    draw_box(ax, 0.88, 4.35, 3.69, 0.80, "★ 修改 1：新增 Encoder CHG Gate ★",
             "每个头输出乘标量 g ∈ [0, 1]（进入 proj 前）\n12 层 × 12 头 = 144 个门控",
             fc=ORG_FC, ec=ORG_EC, lw=2.2, tc=ORG_TC, sc=ORG_SC, ts=9.0, ss=7.8, ty=0.71, sy=0.29)
    draw_box(ax, 0.88, 3.48, 3.69, 0.58, "MLP + 残差连接（+ Block 2 跳连）", "修改：训练期保留跳连梯度传回浅层 Gate", fc=GRAY_FC, ec=GRAY_EC, ts=8.9, ss=7.6)

    draw_box(ax, c1_x, 2.22, c1_w, 0.72, "ViT Neck 特征整理", "输出图像特征 I：[1024, 768]（32×32 展平）", fc=GRAY_FC, ec=GRAY_EC, ts=9.4, ss=7.9)

    # Optional ModalityCHGBank compact box at bottom of Stage 1
    draw_box(ax, c1_x, 0.68, c1_w, 1.05, "★ 扩展：ModalityCHGBank（多模态路由）",
             "从原图 x + Patch 提取轻量指纹 → 自动识别模态\n从 5×200 门控库(4KB)合成当前图的 200 个 Gate",
             fc=GRN_FC, ec=GRN_EC, lw=1.9, tc=GRN_TC, sc=GRN_SC, ts=8.8, ss=7.6, ty=0.73, sy=0.31)

    arrow(ax, c1_cx, 7.95, c1_cx, 7.58)
    arrow(ax, c1_cx, 6.90, c1_cx, 6.07)
    arrow(ax, c1_cx, 5.45, c1_cx, 5.15, color=ORG_EC, lw=1.9)
    arrow(ax, c1_cx, 4.35, c1_cx, 4.06, color=ORG_EC, lw=1.9)
    arrow(ax, c1_cx, 3.48, c1_cx, 2.94)

    # Clean dashed arrow from ModalityCHGBank up to Encoder Gate (left margin x=0.54)
    poly_arrow(ax, [(c1_x, 1.20), (0.55, 1.20), (0.55, 4.75), (0.88, 4.75)],
               color=GRN_EC, lw=1.6, ls="--")

    # =========================================================================
    # STAGE 2 (MIDDLE): MaskDecoder TwoWayTransformer (X = 5.75 .. 13.05)
    # =========================================================================
    draw_group(ax, 5.75, 0.45, 7.35, 8.75, "阶段二：MaskDecoder 双向交互 + MoTE（标注 2A / 2B / 2C 修改位置）", fc="#f8fafc", ec="#475569", lw=1.7)

    # Top input bar inside Stage 2: Token Sequence T
    draw_box(ax, 6.00, 7.95, 6.85, 0.72, "组装 Token 序列 T：[15, 768]",
             "13 个固定模板（其中 T[9:13] 是 4 个专家 Token） +  2 个用户提示框 Prompt Token",
             fc="#e2e8f0", ec="#334155", ts=9.4, ss=7.9)

    # Inner blocks on left side of Stage 2 (X = 6.00, W = 3.85), annotations cleanly on right side (X = 10.05 .. 12.90)!
    m_x, m_w = 6.00, 3.85
    m_cx = m_x + m_w / 2.0
    note_x = 10.05

    # ① self_attn
    draw_box(ax, m_x, 6.80, m_w, 0.76, "① self_attn（T 读框）", "Q=T, K=T, V=T  |  2 层 × 8 头",
             fc=ORG_FC, ec=ORG_EC, lw=1.8, tc=ORG_TC, sc=ORG_SC, ts=9.3, ss=7.9)
    badge(ax, note_x, 7.18, "★ 2C 全开：+16 Gate", fc=ORG_FC, ec=ORG_EC, tc=ORG_TC, ts=8.0)

    # ② cross_attn_t2i
    draw_box(ax, m_x, 5.72, m_w, 0.78, "② cross_attn_t2i（T 看图 I）", "Q=T, K=I, V=I  |  2 层 × 8 头",
             fc=ORG_FC, ec=ORG_EC, lw=1.8, tc=ORG_TC, sc=ORG_SC, ts=9.3, ss=7.9)
    badge(ax, note_x, 6.11, "旧版 16 Gate 在这(易翻路由)\n★ 2C 全开后：可安全加 16 Gate", fc=RED_FC, ec=RED_EC, tc=RED_TC, ts=7.7)

    # ③ MoTE 路由器
    draw_box(ax, m_x, 4.55, m_w, 0.84, "③ MoTE 路由器（仅 T[9:13]）",
             "4 专家打分 → token_scores[4] & moe_idx\n（非专家 Token 走普通冻结 MLP）",
             fc=YEL_FC, ec=YEL_EC, lw=2.0, tc=YEL_TC, sc=YEL_SC, ts=9.2, ss=7.7, ty=0.71, sy=0.29)
    badge(ax, note_x, 5.10, "● 2A：锁死路由诊断 (0 翻转)\n● 2C：保留带梯度的 scores", fc=PUR_FC, ec=PUR_EC, tc=PUR_TC, ts=7.7)

    # --- 红色路由分界线 ---
    ax.plot([5.92, 12.92], [4.22, 4.22], color="#e11d48", linewidth=1.6, linestyle="--", zorder=4)
    ax.text(9.42, 4.22, " 路由分界线（上方改 Gate 会影响选专家 | 下方绝对 0 翻转） ",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#be123c", zorder=6,
            bbox=dict(boxstyle="round,pad=0.18", fc="#fff1f2", ec="#fda4af", lw=1.0))

    # ④ cross_attn_i2t
    draw_box(ax, m_x, 3.08, m_w, 0.80, "④ cross_attn_i2t（T 写回图 I）", "Q=I, K=T, V=T  |  2 层 × 8 头\n[循环] ①→②→③→④ 共跑 2 层 (L0 & L1)",
             fc=ORG_FC, ec=ORG_EC, lw=2.1, tc=ORG_TC, sc=ORG_SC, ts=9.2, ss=7.6, ty=0.72, sy=0.29)
    badge(ax, note_x, 3.60, "★ 2B：L1 加 8 Gate (0 翻转!)\n★ 2C 全开：L0+L1 共 +16 Gate", fc=GRN_FC, ec=GRN_EC, tc=GRN_TC, ts=7.7)

    # ⑤ final_attn_t2i
    draw_box(ax, m_x, 1.85, m_w, 0.84, "⑤ final_attn_t2i（T 最后看图 I）",
             "Q=T, K=I, V=I  |  1 层 × 8 头\n（含全模态通用干扰头 H0 & H2）",
             fc=ORG_FC, ec=ORG_EC, lw=2.2, tc=ORG_TC, sc=ORG_SC, ts=9.2, ss=7.7, ty=0.71, sy=0.29)
    badge(ax, note_x, 2.40, "★ 2B：加 8 Gate (合 16 头，\n   收益直接翻倍 +0.365 pp!)", fc=GRN_FC, ec=GRN_EC, tc=GRN_TC, ts=7.7)

    # Bottom Decoder Gate summary box
    draw_box(ax, 6.00, 0.68, 6.85, 0.80,
             "Decoder CHG 总计：16 (self) + 16 (t2i) + 16 (i2t) + 8 (final) = 56 个门控",
             "加上 ViT Encoder 的 144 个门控 = 全模型共 200 个标量门控（冻结主干 100M 权重不动）",
             fc="#fff7ed", ec="#fb923c", lw=1.4, tc=ORG_TC, sc="#7c2d12", ts=8.8, ss=7.8, ty=0.68, sy=0.28)

    # Vertical arrows inside Stage 2
    arrow(ax, m_cx, 7.95, m_cx, 7.56)
    arrow(ax, m_cx, 6.80, m_cx, 6.50)
    arrow(ax, m_cx, 5.72, m_cx, 5.39)
    arrow(ax, m_cx, 4.55, m_cx, 3.88)
    arrow(ax, m_cx, 3.08, m_cx, 2.69)

    # Clean connectors Stage 1 -> Stage 2
    # Image I -> ② cross_attn_t2i
    poly_arrow(ax, [(c1_x + c1_w, 2.58), (5.32, 2.58), (5.32, 6.11), (m_x, 6.11)],
               color="#334155", lw=1.8, label="图像 I", lx=5.32, ly=4.55, lsize=8.2)
    # ModalityCHGBank -> Decoder gates (dashed green)
    poly_arrow(ax, [(c1_x + c1_w, 1.08), (6.00, 1.08)],
               color=GRN_EC, lw=1.7, ls="--", label="56 Gate", lx=5.35, ly=1.32, lcolor=GRN_TC, lsize=7.7)

    # =========================================================================
    # STAGE 3 (RIGHT): 生成 4 张候选图 -> 2C 软融合 -> 最终掩码图像 (X = 13.95 .. 19.15)
    # =========================================================================
    draw_group(ax, 13.95, 0.45, 5.20, 8.75, "阶段三：掩码生成与 2C 输出融合", fc="#f8fafc", ec="#475569", lw=1.7)
    c3_x, c3_w = 14.25, 4.60
    c3_cx = c3_x + c3_w / 2.0

    # Upsample I
    draw_box(ax, c3_x, 7.75, c3_w, 0.92, "图像特征 I 上采样 ×4",
             "最终 I [32×32] → 反卷积 [96, 128, 128]\n+ 叠加 ViT Block 2 高分辨率跳连",
             fc=GRAY_FC, ec=GRAY_EC, ts=9.3, ss=7.9, ty=0.71, sy=0.29)

    # 4 Expert MLPs
    draw_box(ax, c3_x, 6.40, c3_w, 0.88, "4 个专家输出 MLP",
             "最终 T[9:13] 分别过 4 个 MLP → [4, 96]\n（4 位“画师”各自的画笔参数）",
             fc=YEL_FC, ec=YEL_EC, tc=YEL_TC, sc=YEL_SC, ts=9.3, ss=7.9, ty=0.71, sy=0.29)

    # Pixelwise Inner Product -> 4 Candidate Masks
    draw_box(ax, c3_x, 5.00, c3_w, 0.92, "逐像素内积 → 4 张候选掩码",
             "[4, 96] @ [96, 128×128]\n得到 4 张候选图：[M_0, M_1, M_2, M_3]",
             fc="#f1f5f9", ec="#334155", lw=1.7, ts=9.4, ss=8.0, ty=0.71, sy=0.29)

    # ⑥ Output Routing (THE BIG 2C MODIFICATION!)
    draw_box(ax, c3_x, 2.38, c3_w, 2.08, "★ 修改 2：⑥ 输出选图（2C 核心改动）★",
             "【原版硬选】M_out = M[moe_idx]（直接扔掉另 3 张）\n   缺点：argmax 不可微，导致上游改 Gate 路由乱跳\n"
             "───────────────────────────\n"
             "【2C 软融合】w = softmax(token_scores / τ)\n   M_out = Σ w_e · M_e（4 张图按分数加权融合）\n   优点：全程可微，推理还可用 GUIDER 算不确定性",
             fc=BLU_FC, ec=BLU_EC, lw=2.4, tc=BLU_TC, sc=BLU_SC, ts=9.2, ss=7.6, ty=0.87, sy=0.41)

    # Final Mask Image!
    draw_box(ax, c3_x, 0.68, c3_w, 1.15, "最终分割掩码图像 [512 × 512]",
             "上采样至原图尺寸 + 纯 Dice Loss 训练\nISIC +1.42 pp | 5 模态均值：GT +1.89 / 1点 +6.50 pp",
             fc=GRN_FC, ec=GRN_EC, lw=2.2, tc=GRN_TC, sc=GRN_SC, ts=10.0, ss=8.0, ty=0.70, sy=0.29)

    # Internal arrows in Stage 3
    arrow(ax, c3_cx, 7.75, c3_cx, 7.28, ls=":")
    arrow(ax, c3_cx, 6.40, c3_cx, 5.92)
    arrow(ax, c3_cx, 5.00, c3_cx, 4.46, color=BLU_EC, lw=2.0)
    arrow(ax, c3_cx, 2.38, c3_cx, 1.83, color=GRN_EC, lw=2.2)

    # =========================================================================
    # CLEAN 3-LANE BUS BETWEEN STAGE 2 AND STAGE 3 (X = 13.10 .. 13.95)
    # =========================================================================
    # 1) Final I from ④ cross_attn_i2t -> Upsample I (x=13.30)
    poly_arrow(ax, [(m_x + m_w, 3.18), (13.28, 3.18), (13.28, 8.21), (c3_x, 8.21)],
               color="#334155", lw=1.6, label="最终 I", lx=13.48, ly=7.55, lsize=7.9)

    # 2) Final T[9:13] from ⑤ final_attn_t2i -> 4 Expert MLPs (x=13.56)
    poly_arrow(ax, [(m_x + m_w, 1.96), (13.56, 1.96), (13.56, 6.84), (c3_x, 6.84)],
               color="#334155", lw=1.6, label="T[9:13]", lx=13.56, ly=5.85, lsize=7.9)

    # 3) Side-Branch token_scores / moe_idx from ③ MoTE -> ⑥ Output Routing (x=13.80)
    poly_arrow(ax, [(m_x + m_w, 4.66), (13.80, 4.66), (13.80, 3.42), (c3_x, 3.42)],
               color=BLU_EC, lw=2.0, ls="-.", label="支线:\nscores /\nmoe_idx", lx=13.62, ly=4.18, lcolor=BLU_TC, lsize=7.5)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved clean model architecture diagram to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
