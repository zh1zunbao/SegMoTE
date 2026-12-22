"""Draw a super clean, minimalist Chinese 4-column comparison diagram for Old CHG vs Step 2A vs Step 2B vs Step 2C."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path(__file__).resolve().parents[1]
OUT_PATH = REPO / "outputs" / "multimodal_5mod_study" / "figures" / "fig_2a2b2c_simple.png"

# Configure crisp Chinese font
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Droid Sans Fallback", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, title, sub="", *, fc="#f8fafc", ec="#94a3b8", lw=1.4,
        tc="#1e293b", sc="#475569", ts=10.0, ss=8.5, ls="-", radius=0.14, zorder=3,
        ty=0.67, sy=0.28):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    cx = x + w / 2.0
    if sub:
        ax.text(cx, y + h * ty, title, ha="center", va="center",
                fontsize=ts, fontweight="bold", color=tc, zorder=zorder + 1)
        ax.text(cx, y + h * sy, sub, ha="center", va="center",
                fontsize=ss, color=sc, zorder=zorder + 1, linespacing=1.28)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=ts, fontweight="bold", color=tc, zorder=zorder + 1)


def arrow(ax, x1, y1, x2, y2, *, color="#64748b", lw=1.6, ls="-", zorder=4):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=12,
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    ))


def main():
    fig, ax = plt.subplots(figsize=(18.4, 11.4), facecolor="white")
    ax.set_xlim(0, 18.4)
    ax.set_ylim(0, 11.4)
    ax.axis("off")

    # Colors
    GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC = "#f1f5f9", "#94a3b8", "#334155", "#64748b"
    ORG_FC, ORG_EC, ORG_TC, ORG_SC = "#ffedd5", "#ea580c", "#9a3412", "#c2410c"
    RED_FC, RED_EC, RED_TC, RED_SC = "#fee2e2", "#dc2626", "#991b1b", "#b91c1c"
    PUR_FC, PUR_EC, PUR_TC, PUR_SC = "#f3e8ff", "#9333ea", "#6b21a8", "#7e22ce"
    GRN_FC, GRN_EC, GRN_TC, GRN_SC = "#dcfce7", "#16a34a", "#166534", "#15803d"
    BLU_FC, BLU_EC, BLU_TC, BLU_SC = "#dbeafe", "#2563eb", "#1e3a8a", "#1d4ed8"
    YEL_FC, YEL_EC, YEL_TC, YEL_SC = "#fef9c3", "#ca8a04", "#854d0e", "#a16207"

    # Title
    ax.text(9.2, 11.02, "一眼看懂我们的改进：旧版 CHG  vs  2A  vs  2B  vs  2C",
            ha="center", va="center", fontsize=17.0, fontweight="bold", color="#0f172a")
    ax.text(9.2, 10.62, "四列都是完全一样的 SegMoTE Decoder 6 步流程（输入：图像特征 I + 15 个 Token 序列 T），只标出“改了哪里”",
            ha="center", va="center", fontsize=10.2, color="#475569")

    # Simple Legend
    ly = 10.06
    box(ax, 1.45, ly, 2.75, 0.36, "灰色 = 冻结不动", fc=GRAY_FC, ec=GRAY_EC, tc=GRAY_TC, ts=8.8)
    box(ax, 4.45, ly, 3.30, 0.36, "橙色 = 加了 CHG 门控 Gate", fc=ORG_FC, ec=ORG_EC, tc=ORG_TC, ts=8.8, lw=1.8)
    box(ax, 8.00, ly, 2.85, 0.36, "红色 = 硬路由跳变坑", fc=RED_FC, ec=RED_EC, tc=RED_TC, ts=8.8, lw=1.8)
    box(ax, 11.10, ly, 2.75, 0.36, "紫色 = 锁死路由诊断", fc=PUR_FC, ec=PUR_EC, tc=PUR_TC, ts=8.8, lw=1.8)
    box(ax, 14.10, ly, 2.95, 0.36, "蓝色 = 可微软融合 (2C)", fc=BLU_FC, ec=BLU_EC, tc=BLU_TC, ts=8.8, lw=1.8)

    # Column geometry (4 clean columns)
    col_w = 4.05
    col_xs = [0.55, 4.95, 9.35, 13.75]

    # Row Y positions (top to bottom)
    y_hdr = 9.20
    y_r1 = 8.15   # ① self_attn
    y_r2 = 7.05   # ② cross_attn_t2i
    y_r3 = 5.88   # ③ MoTE 路由器
    # --- dashed divider line at y = 5.48 ---
    y_r4 = 4.38   # ④ cross_attn_i2t
    y_r5 = 3.25   # ⑤ final_attn_t2i
    y_r6 = 2.02   # ⑥ 输出选图
    y_sum = 0.42  # 底部总结卡

    rh = 0.82
    rh_r6 = 0.90
    rh_sum = 1.28

    # Dashed Router Boundary Line across all 4 columns!
    ax.plot([0.35, 18.05], [5.52, 5.52], color="#e11d48", linewidth=1.6, linestyle="--", zorder=2)
    ax.text(9.2, 5.52, "  路由分界线（上方改 Gate 会影响选哪个专家  |  下方改 Gate 绝对不会翻路由）  ",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#be123c", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", fc="#fff1f2", ec="#fda4af", lw=1.1))

    # Column definitions
    columns = [
        {
            "hdr": ("旧版 CHG（问题在哪？）", "Gate 加在路由前面 → 路由乱跳", RED_FC, RED_EC, RED_TC, RED_SC),
            "r1": ("① self_attn (T 读框)", "原版冻结，未加 Gate", GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC, 1.3),
            "r2": ("② cross_attn_t2i  ★ 加 16 Gate", "在路由前面改特征！", ORG_FC, ORG_EC, ORG_TC, ORG_SC, 2.2),
            "r3": ("③ MoTE 路由器  ⚠ 路由乱跳", "moe_idx 翻转 ~106 次！", RED_FC, RED_EC, RED_TC, RED_SC, 2.2),
            "r4": ("④ cross_attn_i2t (T 写回图 I)", "原版冻结，未加 Gate", GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC, 1.3),
            "r5": ("⑤ final_attn_t2i (T 再看图 I)", "原版冻结，未加 Gate", GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC, 1.3),
            "r6": ("⑥ 输出选图（原版硬选）", "直接取 M[moe_idx]，扔掉另 3 张\n（argmax 不可微）", GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC, 1.4),
            "sum": ("结果：梯度被打断，学不动",
                    "ISIC 3-seed 平均：+0.183 pp\n翻转的 111 张图反而掉 -0.30 pp\n没翻转的 268 张图涨 +0.33 pp",
                    "#fff1f2", "#e11d48", "#881337", "#9f1239"),
        },
        {
            "hdr": ("Step 2A（锁死路由诊断）", "验证是不是“路由乱跳”惹的祸", PUR_FC, PUR_EC, PUR_TC, PUR_SC),
            "r1": ("① self_attn (T 读框)", "原版冻结，未加 Gate", GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC, 1.3),
            "r2": ("② cross_attn_t2i  ★ 加 16 Gate", "位置不变，还是这 16 个头", ORG_FC, ORG_EC, ORG_TC, ORG_SC, 2.0),
            "r3": ("③ MoTE 路由器 【强制锁死】", "固定用原版 moe_idx（0 次翻转）", PUR_FC, PUR_EC, PUR_TC, PUR_SC, 2.2),
            "r4": ("④ cross_attn_i2t (T 写回图 I)", "原版冻结，未加 Gate", GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC, 1.3),
            "r5": ("⑤ final_attn_t2i (T 再看图 I)", "原版冻结，未加 Gate", GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC, 1.3),
            "r6": ("⑥ 输出选图（锁死硬选）", "按原版固定好的 moe_idx 选图\n（训练/测试不再跳变）", GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC, 1.4),
            "sum": ("结果：破案了！确实是路由漂移",
                    "诊断立竿见影：0 次路由翻转\n同一批门控锁死后 +0.14 → +0.22 pp\n但实战要跑两次前向，太麻烦",
                    "#faf5ff", "#9333ea", "#581c87", "#6b21a8"),
        },
        {
            "hdr": ("Step 2B（挪到路由后面）", "不锁路由，直接把 Gate 挪到下方！", GRN_FC, GRN_EC, GRN_TC, GRN_SC),
            "r1": ("① self_attn (T 读框)", "原版冻结，未加 Gate", GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC, 1.3),
            "r2": ("② cross_attn_t2i (T 看图 I)", "不动！不碰路由上游", GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC, 1.3),
            "r3": ("③ MoTE 路由器  ✓ 纹丝不动", "天生 0 次翻转，零额外开销！", GRN_FC, GRN_EC, GRN_TC, GRN_SC, 2.1),
            "r4": ("④ cross_attn_i2t  ★ L1 加 8 Gate", "Layer 1 在路由后面，放心加！", ORG_FC, ORG_EC, ORG_TC, ORG_SC, 2.2),
            "r5": ("⑤ final_attn_t2i  ★ 加 8 Gate", "全在路由后面（共 16 Gate）", ORG_FC, ORG_EC, ORG_TC, ORG_SC, 2.2),
            "r6": ("⑥ 输出选图（原版硬选）", "取 M[moe_idx]，但上游零翻转\n（梯度 100% 干净）", GRAY_FC, GRAY_EC, GRAY_TC, GRAY_SC, 1.4),
            "sum": ("结果：同样 16 个头，收益直接翻倍！",
                    "ISIC 3-seed 平均：+0.365 pp (2×)\n路由翻转：0 次\n还发现了全模态通用干扰头 H0 / H2",
                    "#f0fdf4", "#16a34a", "#14532d", "#166534"),
        },
        {
            "hdr": ("Step 2C（硬选改软融合）", "打通梯度，所有头都能一起加！", BLU_FC, BLU_EC, BLU_TC, BLU_SC),
            "r1": ("① self_attn  ★ 加 16 Gate", "现在上游也能放心加 Gate！", ORG_FC, ORG_EC, ORG_TC, ORG_SC, 2.0),
            "r2": ("② cross_attn_t2i  ★ 加 16 Gate", "路由上游梯度也完全平滑", ORG_FC, ORG_EC, ORG_TC, ORG_SC, 2.0),
            "r3": ("③ MoTE 路由器  ★ 留梯度分数", "输出带梯度的 token_scores[4]", YEL_FC, YEL_EC, YEL_TC, YEL_SC, 2.1),
            "r4": ("④ cross_attn_i2t  ★ 加 16 Gate", "Layer 0 + Layer 1 全加 Gate", ORG_FC, ORG_EC, ORG_TC, ORG_SC, 2.0),
            "r5": ("⑤ final_attn_t2i  ★ 加 8 Gate", "Decoder 全部 56 头全开！", ORG_FC, ORG_EC, ORG_TC, ORG_SC, 2.0),
            "r6": ("⑥ 输出选图  ★ Softmax 软融合", "w = softmax(token_scores / τ)\nM_out = Σ w_e · M_e（全程可微！）", BLU_FC, BLU_EC, BLU_TC, BLU_SC, 2.4),
            "sum": ("结果：全面解放，突破原版上限！",
                    "Decoder 56 头：+0.76 pp\n再加 ViT Encoder 144 头 = 200 头：\nISIC +1.42 pp（超原版 Oracle 上限）",
                    "#eff6ff", "#2563eb", "#1e3a8a", "#1d4ed8"),
        },
    ]

    for idx, col in enumerate(columns):
        x = col_xs[idx]
        cx = x + col_w / 2.0

        # Subtle column background frame
        ax.add_patch(FancyBboxPatch(
            (x - 0.12, 0.28), col_w + 0.24, 9.58,
            boxstyle="round,pad=0.02,rounding_size=0.20",
            facecolor="#fcfcfd", edgecolor="#e2e8f0", linewidth=1.2, zorder=0,
        ))

        # Column Header
        ht, hs, hfc, hec, htc, hsc = col["hdr"]
        box(ax, x, y_hdr, col_w, 0.62, ht, hs, fc=hfc, ec=hec, tc=htc, sc=hsc, lw=1.8, ts=10.6, ss=8.3)

        # 6 Pipeline Blocks
        for ry, key, bh in [
            (y_r1, "r1", rh),
            (y_r2, "r2", rh),
            (y_r3, "r3", rh),
            (y_r4, "r4", rh),
            (y_r5, "r5", rh),
            (y_r6, "r6", rh_r6),
        ]:
            t, s, fc, ec, tc, sc, lw = col[key]
            box(ax, x, ry, col_w, bh, t, s, fc=fc, ec=ec, tc=tc, sc=sc, lw=lw, ts=9.4, ss=8.1)

        # Vertical arrows connecting the 6 blocks
        arrow(ax, cx, y_r1, cx, y_r2 + rh)
        arrow(ax, cx, y_r2, cx, y_r3 + rh)
        arrow(ax, cx, y_r3, cx, y_r4 + rh)
        arrow(ax, cx, y_r4, cx, y_r5 + rh)
        arrow(ax, cx, y_r5, cx, y_r6 + rh_r6)

        # Side-branch indicator from ③ MoTE -> ⑥ Output
        side_x = x + col_w + 0.09
        side_color = "#2563eb" if idx == 3 else ("#9333ea" if idx == 1 else ("#dc2626" if idx == 0 else "#16a34a"))
        ax.plot([x + col_w, side_x, side_x], [y_r3 + rh / 2, y_r3 + rh / 2, y_r6 + rh_r6 / 2],
                color=side_color, lw=1.6, ls="-.", zorder=4)
        arrow(ax, side_x, y_r6 + rh_r6 / 2, x + col_w, y_r6 + rh_r6 / 2, color=side_color, lw=1.6, ls="-.")

        # Bottom summary card
        st, ss, sfc, sec, stc, ssc = col["sum"]
        box(ax, x, y_sum, col_w, rh_sum, st, ss, fc=sfc, ec=sec, tc=stc, sc=ssc, lw=1.8, ts=9.6, ss=8.2, ty=0.77, sy=0.33)

    # Evolution arrows between column headers (Old -> 2A -> 2B -> 2C)
    for i in range(3):
        x_from = col_xs[i] + col_w + 0.04
        x_to = col_xs[i + 1] - 0.04
        arrow(ax, x_from, y_hdr + 0.31, x_to, y_hdr + 0.31, color="#0f172a", lw=2.0)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved simple 2A/2B/2C diagram to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
