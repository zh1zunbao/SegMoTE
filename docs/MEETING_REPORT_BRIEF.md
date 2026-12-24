# 组会汇报讲稿与 PPT 分页指南（约 10～12 分钟）

> [!TIP]
> **汇报核心基调（最重要的一句话定位）**：
> 不要把自己讲成“调参把 SegMoTE 刷高了 1 个点”，而是讲成 **“从诊断一个路由失效现象出发 → 发现视觉基础模型跨模态的底层因果规律 → 提出 KB 级零遗忘多模态/多专家路由框架（`ModalityCHGBank-PE272`）→ 揭示其与 LoRA 在精度、校准与防遗忘上的正交互补（`CHG-Guided LoRA`）”**。老师听了会觉得逻辑层层递进、非常扎实！

---

## Slide 1：背景与核心痛点（1 分钟）
- **讲什么**：
  - 我们在冻结医学分割基础模型 **SegMoTE（~1 亿参数，ViT-B + 4 专家 MoTE）** 的前提下，研究用 **CHG（Causal Head Gating，仅给每个注意力头乘一个可学开关 $g \in [0,1]$）** 做极轻量领域适配，并结合 **GUIDER（Dirichlet 融合/不确定性估计）** 提升临床可靠性。
  - **最初遇到的问题**：直接套用原版 CHG（只在 Decoder `cross_attn_t2i` 加 16 个门控），在 ISIC 上几乎没用（只涨 **`+0.18 pp`**）。
- **配图**：[fig_model_arch_clean.png](file:///home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig_model_arch_clean.png)（简略指一下左 ViT、中 Decoder+MoTE、右 4 选 1 掩码）。

---

## Slide 2：第一步破案——为什么旧版 CHG 学不动？（Step 2A → 2B → 2C）（1.5 分钟）
- **配图**：[fig_2a2b2c_simple.png](file:///home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig_2a2b2c_simple.png)（四列对比图，老师一眼看懂！）
- **口播要点**：
  1. **找到病根（硬路由漂移）**：旧版 16 个门控加在 `MoTE` 路由器**前面**，一改门控导致 ~106 张测试图选专家结果离散跳变（翻路由的 111 张图反而掉 `-0.30 pp`，抵消了没翻路由的 `+0.33 pp`）。
  2. **Step 2A（锁死路由验证）**：强行锁死路由后翻转归零、方差大降，实锤是路由漂移惹的祸。
  3. **Step 2B（挪到路由后）**：**同样只要 16 个参数**，挪到 `L1.MoTE` 后面（`L1.i2t + final.t2i`），天生 **0 翻转**，收益直接翻倍（**`+0.18 → +0.37 pp`**），放开 Decoder 全部 56 头到 **`+0.58 pp`**。
  4. **Step 2C（硬选改软融合）**：把输出端不可微的 `argmax` 硬丢弃改成 `softmax(token_scores / τ)` 软加权融合 4 张图，打通全模型平滑梯度，Decoder 56 头升至 **`+0.76 pp`**。

---

## Slide 3：性能大爆发——打开 ViT Encoder 的 144 个头（1.5 分钟）
- **配图**：[fig_model_arch_clean.png](file:///home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig_model_arch_clean.png)（重点圈出左侧橙色 144 Gate）+ Table 2 关键数字。
- **口播要点**：
  - 既然 2C 打通了全模型梯度，我们把门控扩展到左侧 **ViT-B 图像编码器的 12 层 × 12 头 = 144 个头**（并修复了 Block-2 高分辨率跳连被 `.detach()` 截断梯度的问题），全模型合计 **200 个标量参数（占原模型 0.0002%）**。
  - **ISIC2016（3 种子严格复现）**：单开 ViT 144 头就贡献 **`+1.29 pp`**；全模型 200 头达到 **`93.08% ± 0.08% (+1.42 pp)`**，叠加软路由 **`93.20% (+1.54 pp)`**——**直接超越原版 SegMoTE 的 4 专家 Oracle 天花板（`93.09%`）！**
  - **CHG × GUIDER 协同**：在 ISIC 上净化干扰头后，4 专家认知分歧变得忠实于真实误差，**免训练失败检测 AUROC 从 `0.611` 飙升至 `0.832 (+22.1 pp)`**，校准误差 ECE 下降 **31%**。

---

## Slide 4：核心科学发现——五模态“双层因果头规律”（2 分钟，全篇最高光！）
- **配图**：[fig1_5x5_transfer_and_corr.png](file:///home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig1_5x5_transfer_and_corr.png) + [fig2_200head_modality_heatmap.png](file:///home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig2_200head_modality_heatmap.png)
- **口播要点**：
  - 我们将基准扩充到 **5 大完全不同的医学成像物理模态**（皮肤镜 ISIC、腹部 MRI、腹部 CT、乳腺超声 BUSI、结肠内镜 Kvasir，MRI/CT 严格按病人零泄漏划分），其中 **CT 肝脏 vs MRI 肝脏** 构成“同器官不同成像物理”的严格对照。
  - **发现一（普遍负迁移）**：5×5 跨模态直接迁移 **18/20 组掉点**；哪怕**同器官的 CT 肝 → MRI 肝**也暴跌 **`-4.21 pp`**（CT → 超声更是暴跌 **`-10.95 pp`**），证明冲突源于**底层成像物理机制**。
  - **发现二（10/10 模态对严格成立的双层规律）**：
    - **ViT Encoder 144 头跨模态近乎正交（平均 `r = 0.125`）**——底层视觉头高度模态专属（例如 `enc.L11.H0` 在放射影像 MRI/CT 是强促进头 `0.81~0.96`，在非放射影像 ISIC/超声/内镜却是强干扰头 `0.00~0.13`）；
    - **MaskDecoder 56 头跨模态高度共享（平均 `r = 0.459`，是 Encoder 的 3.7 倍，10 对区间零重叠）**，且发现了跨全部 5 模态的通用干扰头 `dec.final.t2i.H2 / H0`。

---

## Slide 5：方法创新——“Encoder 按模态分工 + Decoder 按专家分工”（`ModalityCHGBank-PE272`）（1.5 分钟）
- **配图**：[fig3_unified_multimodal_bars.png](file:///home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig3_unified_multimodal_bars.png) + Table 3B（专家分化数字）。
- **口播要点**：
  - 既然 Encoder 高度模态专属，把 5 模态硬混在一起训一套静态 200 头（`Joint Static-200`）会被冲突摊薄（5 模态均值仅 `+0.85 pp`，CT 还倒跌 `-0.32 pp`）。
  - **我们的统一方案 `ModalityCHGBank-PE272`**：
    1. **Encoder 按模态分工**：在 ViT Block 0 前提取轻量视觉指纹（`<0.1 ms`），自动路由到 `5 × 272` 原型库（**单模态仅 1.06 KB**），**测试时零模态标签，5 模态自动路由准确率 `99.78%`**。
    2. **Decoder 按专家分工**：把 `L0.t2i / L1.t2i / final.t2i` 拆成 **4 专家 × 8 头**独立门控——实测发现 4 位专家在紧邻路由器的 `L1.t2i` 发生了**强烈反向分工（两两相关性 `r = -0.147`，0 vs 1 彻底拆头）**！
  - **效果**：单套统一模型在 5 模态均值上实现 **GT `+1.90 pp` / Noisy `+3.36 pp` / 单点 `+7.57 pp`**，在困难提示上**大幅反超 5 个独立单模态专用模型**，且全部 5 模态 ECE 统一下降 13%–34%。

---

## Slide 6：正面硬刚 LoRA——精度、正交互补、校准与零遗忘（2 分钟）
- **配图**：[fig4_lowdata_chg_vs_lora.png](file:///home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig4_lowdata_chg_vs_lora.png) + Table 1 & Table 4 精华对比表。
- **口播要点（非常客观诚实，老师最欣赏这种科学态度）**：
  - 在 5 模态完全相同的均衡 `prompt_mix` 下，我们同台对比了 `Bank-PE272`（1,360 门控参数）、`Joint Dec-LoRA r=4`（141K，104×）、`Joint Full-LoRA r=4`（362K，267×）以及合体版 **`CHG-Guided LoRA`**（`PE272 + Dec-LoRA`）：
  1. **纯有监督裸分**：`Joint Full-LoRA` 最高（GT `92.11%` / 1-pt `88.71%`），`Bank-PE272`（仅 1,360 参）为 `91.01% / 84.11%`——**我们诚实确认 CHG 无法替代 LoRA 拼纯新特征上限**。
  2. **正交互补性（`CHG-Guided LoRA`）**：在 `Dec-LoRA` 上只叠 1,360 个 CHG 门控（不动 ViT 权重），**6/6 项提示全面反超纯 `Dec-LoRA`**，拿回 `Full-LoRA` 在 GT 框上 55% 的额外增益，并在 Kvasir 拿全场第 1（`89.77%`）。
  3. **拯救不确定性与校准（重大发现！）**：纯 `Dec-LoRA` 直接把 **失败检测 AUROC 打崩到随机猜测（`0.499`）**；叠入 CHG 的 `CHG-Guided LoRA` 将其**救回 `0.596 (+9.7 pp)`** 并拿下**全场最低 ECE（`0.0185`）**；纯 `Bank-PE272` 保持适配模型最高 AUROC（`0.603`）。
  4. **零遗忘扩展与极致体积**：用新模态继续微调 4 epoch 后，LoRA 在 4 个老模态上遗忘 **`-1.5 ~ -2.75 pp`**；而 `Bank-PE272` 新增模态仅需 **1.06 KB**（比 LoRA 小 **519×～1,333×**），老模态严格 **`0.00 pp` 遗忘**，大批量推理仅增加 `+1.4%` 延迟。

---

## Slide 7：下一步计划（搬到新服务器后，两条腿走路）（1 分钟）
1. **近期收口第一篇论文（视觉基础模型通用化）**：
   - 在新服务器上花 3～5 天，将「双层因果律 + `ModalityCHGBank` + `CHG-Guided LoRA`」迁移到 **MedSAM / SAM2** 等主流视觉基础模型验证普适性，补齐 3-Seed，瞄准 **MICCAI / ECCV / CVPR / IEEE TMI**。
2. **中长期拓展至通用大模型（已做好前置调研）**：
   - 将同一套“**混合架构因果头分工 + `CHG-Guided LoRA` 缓解微调过自信（ECE）与通用能力遗忘**”思想，先用 1 天 Go/No-Go 探针验证于 **Qwen3.5-27B**（48 层 Gated DeltaNet + 16 层 Full GQA 混合架构，仅 2,688 门控 ≈ 5.4 KB）及无内置门控对照组（Qwen2.5 / Llama-3.1），探索冲刺 **NeurIPS / ICLR**。

---

## 导师高频追问 Q&A 速查（提前防卡壳）

- **Q1：为什么 CHG 裸分打不过 LoRA？那发论文的价值在哪？**
  > 答：LoRA 用了 100×～267× 参数重写权重矩阵、能学新特征，单次联合训练上限高是必然的。CHG 的核心价值不是硬拼单次裸分，而是**三件 LoRA 做不到的事**：① 揭示“Encoder 模态正交 vs Decoder 共享 + 专家反向分工”的**机制可解释性**；② **1.06 KB/模态、严格 0 遗忘**的持续多模态扩展（LoRA 一增量微调就忘 `-2.75 pp`）；③ 与 LoRA **正交互补**，能把纯 LoRA 打崩的失败检测 AUROC（`0.499`）救回 `0.596` 并压出全场最低 ECE。
- **Q2：只做 SegMoTE 会不会太窄？审稿人问别的模型行不行怎么办？**
  > 答：我们的底层发现（ViT 144 头跨模态正交 vs Decoder 共享）依托的是通用 SAM ViT-B 架构，并不绑定 SegMoTE；下一步迁到新服务器后，第一件事就是在 MedSAM / SAM2 上做跨基座验证，把论文范围拔高到通用 Promptable 视觉基础模型。
- **Q3：测试时你们怎么知道图片是 CT 还是超声？用到了模态标签吗？**
  > 答：**完全没有用到测试模态标签。** 我们在 ViT Block 0 前做了一个极轻量的视觉指纹路由器（RGB 统计 + 冻结 `patch_embed` 均值/标准差，耗时 `<0.1 ms`），5 个独立测试集上自动识别准确率达到 **`99.78%`**（MRI/CT/超声均为 100%）。
- **Q4：新模态没见过怎么办？为什么不做 Zero-Shot 未见模态？**
  > 答：我们恰恰用 5×5 迁移实验（哪怕同器官 CT 肝→MRI 肝都掉 `-4.21 pp`）证明了不同物理成像模态的底层头近乎正交，强做零样本在临床和逻辑上都不靠谱；临床真正可行的是 **Few-Shot 1 KB 零遗忘热插拔**——新模态只需几十张标注图（实测 BUSI 42 张图即可涨 `+1.54 pp`）花 1 分钟训出 1.06 KB 新槽位插进 Bank，老模态 0 遗忘。
