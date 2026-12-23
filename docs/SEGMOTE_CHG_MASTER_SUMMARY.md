# SegMoTE × CHG 研究全记录总文档（从 2A 到五模态 `ModalityCHGBank`）

> [!TIP]
> **这份文档怎么用？**
> 这是一份**“随时可翻阅的防忘总手册”**。每次忘了之前做过什么、某个方法是怎么实现的、实验结果好不好，直接看这一份就行：
> - **想 30 秒恢复记忆**：只看下面的「一页速查表」。
> - **想看模型结构与改动位置**：看第 0 节的中文总架构图。
> - **想回忆每一步具体怎么改的、效果如何**：按顺序看第 1～8 节（每一步都按“为什么做 → 方法原理 → 实测效果 → 结论”固定格式写清楚）。

---

## 一页速查表（从起点到现在的全过程）

| 阶段 | 方法名称 | 核心改动（人话版） | 可训参数量 | 关键效果（已验证） | 一句话结论 |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **起点** | 原版 SegMoTE Baseline | 完全冻结的 SAM ViT-B + MoTE 4 专家 | `0` | ISIC `0.9166` / 5 模态均值 `0.8930` | 起点基线（ISIC 4 专家 Oracle 上限 `0.9309`） |
| **旧坑** | 旧版 CHG (`t2i_16`) | 在 Decoder 路由前的 `cross_attn_t2i` 加 16 个门控 | `16` | ISIC `+0.183 pp`（路由翻转 ~106 次） | 门控在路由前面，导致选专家乱跳、学不动 |
| **1** | **Step 2A（锁死路由）** | 门控不动，强行把 `MoTE` 选出的 `moe_idx` 锁死 | `16` | 翻转降为 **0 次**；诊断单 seed `+0.14 → +0.22 pp` | **破案成功**：证实“硬路由漂移”在拖后腿，但推理要跑两次太麻烦 |
| **2** | **Step 2B（路由后置）** | 把同样 16 个门控从路由前面**挪到路由后面**（`L1.i2t + final.t2i`） | `16` | ISIC **`+0.365 pp`**（直接翻倍，**0 翻转**）；全 Dec 56 头 `+0.58 pp` | **关键转折**：同等参数收益翻倍，且发现 `final.t2i` 藏着强干扰头 |
| **3** | **Step 2C（可微软路由）** | 把输出端不可微的硬选 `M[moe_idx]` 改为 `softmax(scores/τ)` 软融合 4 张图 | `56` | Decoder 56 头 ISIC 升至 **`+0.76 pp`**、MRI `+0.61 pp` | **彻底打通梯度**：路由前后所有头都能平滑一起学 |
| **4** | **Step 3A / 3B（专家专属 / 动态）** | 3A：4 专家各配独立门控（96 参数）；3B：小网络看图动态生成门控 | `96` / `28K` | 3A 噪声框 Decoder 最强；3B 在 MRI 单点暴涨 **`+9.73 pp`** | 打破头共享提升抗噪，动态门控大幅提升弱提示能力 |
| **5** | **全模型 200 头（加 ViT Encoder）** | 给 ViT 12 层×12 头再加 **144 个门控**（+ Dec 56 = 200）并保留跳连梯度 | **`200`** | ISIC 3-seed **`0.9308 (+1.42 pp)`**，软路由 **`0.9320` 超 Oracle！** 动态达 `0.9343` / MRI 单点 **`+13.33 pp`** | **性能大爆发**：原来最大的金矿在 ViT Encoder 的 144 个头里！ |
| **6** | **CHG × GUIDER 协同** | 用 4 专家候选 logits 构造 Dirichlet 证据分布，融合并算不确定性 | `200`（免训） | ISIC 失败检测 AUROC **`0.611 → 0.832 (+22.1 pp)`**；5 模态 ECE 全部下降 **13%–34%** | CHG 净化干扰头后，4 专家分歧变得忠实于真实误差，1+1 > 2 |
| **7** | **五模态规律发现** | 扩充到 皮肤镜 / MRI / CT / 超声 / 结肠镜 5 大模态做 5×5 迁移 | `200 / 模态` | **18/20 跨模态负迁移**（同器官 CT肝→MRI肝掉 **`-4.21 pp`**）；**10/10 模态对满足 Encoder `r=0.125` vs Decoder `r=0.459`** | **顶会级科学发现**：底层视觉头高度模态专属，高层解码头跨模态共享 |
| **8** | **`ModalityCHGBank`（多模态统一）** | 用 Block-0 前轻量视觉指纹自动识别模态（99.8%），从 `5×200` 库（4KB）合成门控 | `1,000` 原型 + 轻量路由 | **单模型零模态标签**，5 模态均值：GT **`+1.89 pp`**（反超 5 个单模态模型）、Noisy **`+3.37 pp`**、1-pt **`+6.50 pp`** | **完美闭环**：彻底消除多模态冲突，单模型追平并反超多模型上限 |
| **9** | **`ModalityCHGBank-PE272`（模态+专家双分工）** | ViT-144 按模态分工 + Decoder `t2i/final` 改 4 专家专属（`128` 参数，总 `272`） | `5×272` (5.3 KB) | 硬路由抗噪/单点再飙升（Noisy **`+3.36 pp`**、1-pt **`+5.89 pp`**）；Soft GT 创新高 **`+2.01 pp`**；5/5 模态 AUROC 全涨 | **假说成立**：4 专家在 `L1.t2i` 发生强烈反向分化（`r = -0.147`），显著增强硬路由鲁棒性与 GUIDER 不确定性 |
| **10** | **5 模态 CHG vs LoRA & `CHG-Guided LoRA`** | 同台对比稳路由 `Bank-PE272`、`Joint Dec/Full LoRA-r4` 与 `Bank-PE272 + Dec-LoRA` 合体，加测遗忘与耗时 | `1.36K` vs `141K/362K` | 裸分 `Full-LoRA` 最高（GT `92.11%`/1-pt `88.71%`）；但纯 Dec-LoRA 把 AUROC 崩到 `0.499` 且增量遗忘达 `-2.75 pp`；**`CHG-Guided LoRA` 全项超越纯 Dec-LoRA、救回 AUROC (`+9.7 pp`)、拿下全场最低 ECE (`0.0185`)** | **彻底定调**：CHG 不能替代 LoRA 拼单次裸分上限，但与 LoRA 正交互补，且在**零遗忘 1KB 扩展**和**保不确定性/校准**上完胜 |
| **对照** | **单模态 CHG-200 vs LoRA-r4** | 10%~100% 低样本量下公平对比 200 参数 CHG 与 141K 参数 LoRA | `200` vs `141K` | LoRA 单域上限更高（707× 参数）；CHG 胜在 0.8KB 极致轻量、零推理开销与因果可解释性 | 验证低样本规律：CHG 42 张图即可稳拿 `+1.5~2.5 pp` |

---

## 0. 背景与架构防忘（1 分钟复习）

1. **SegMoTE 原模型怎么跑？**
   - 输入医学图像 `x [3, 512, 512]` 经过 **ViT-B Image Encoder（12 层 × 12 头 = 144 个注意力头）**，变成图像特征 `I [1024, 768]`。
   - 把 13 个固定模板 Token（其中第 `9..12` 行是 **4 个专家 Token `T[9:13]`**）和用户画的提示框（2 个 Token）拼成序列 `T [15, 768]`。
   - `I` 和 `T` 进入 **MaskDecoder（2 层双向 Transformer + 1 层 Final Attention，共 56 个注意力头）** 来回交互。
   - 在每层的中间，**`③ MoTE 路由器`** 会给 4 个专家打分，算出连续分数 `token_scores[4]`，并取最大值下标 **`moe_idx = argmax(token_scores)`** 作为一条**支线开关**。
   - 最后，`I` 上采样后和 4 个专家 MLP 做内积，一次性画出 **4 张候选掩码 `[M_0, M_1, M_2, M_3]`**，原版直接靠支线开关 **`M[moe_idx]` 硬选 1 张、扔掉另外 3 张**。
2. **什么是 CHG（Causal Head Gating，因果头门控）？**
   - **完全冻结 SegMoTE 的 ~1 亿主干权重**。
   - 只在多头注意力进入 `out_proj` 之前，给每个注意力头 $h$ 乘上一个可学习的标量门控 $g_h \in [0, 1]$：`x_h ← x_h · clamp(g_h, 0, 1)`。
   - 效果直观理解：有些预训练注意力头在医学图像上专门关注毛发、尺标、伪影，是在“帮倒忙”（干扰头），CHG 把它们的 $g_h$ 学成接近 `0` 关掉，把有用的头保持在 `1`。

![SegMoTE + CHG 完整模型架构图](/home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig_model_arch_clean.png)

---

## 1. 起点诊断：为什么最初的 CHG 效果不好？

- **最初的做法**：只在 Decoder 的 2 层 `cross_attn_t2i`（每层 8 头）加了 **16 个门控**，且训练脚本沿用了与单专家输出尺度不匹配的 IoU MSE + 20×Focal 损失，只在 ISIC（基线本来就高达 `0.9166`）上测。
- **我们查出的两大病根**：
  1. **硬路由漂移（Route Drift）**：`cross_attn_t2i` 位于 **`③ MoTE 路由器` 的前面**！只要改了门控，`T[9:13]` 的数值一变，就会导致约 **106～116 张测试图**的 `moe_idx` 发生离散跳变（从专家 A 突然切到专家 B）。因为 `argmax` 不可微，梯度完全不知道“改门控会切专家”这件事——实测 ISIC 上没翻路由的 268 张图涨了 **`+0.33 pp`**，而翻了路由的 111 张图反而暴跌 **`-0.30 pp`**，两者抵消后只剩 **`+0.183 pp`**。
  2. **管得太窄**：全模型有 **200 个注意力头**（ViT Encoder 144 头 + MaskDecoder 56 头），旧版只动了其中 16 个头（8%），既漏掉了 Decoder 最后一层 `final_attn_t2i`，也完全没碰占主要特征提取能力的 ViT Encoder。
  3. **损失函数修复**：先移除失配的 IoU MSE 与 20×Focal，统一改为干净的 **纯 Soft Dice Loss**。

---

## 2. Step 2A & Step 2B：先破案（锁路由），再挪位置（路由后置）

![旧版 CHG vs 2A vs 2B vs 2C 极简对比图](/home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig_2a2b2c_simple.png)

### Step 2A：锁死路由诊断（验证“硬路由漂移”猜想）
- **为什么做**：先确认到底是不是“选专家乱跳”拖垮了旧版 CHG。
- **方法怎么做**：
  - 门控位置完全不变（还是路由前 `cross_attn_t2i` 的 16 个头）。
  - 先用原版冻结 SegMoTE 跑一遍，记下每张图原本选好的路由结果（`fixed_moe_idx` / `fixed_gates_token`）。
  - 在加了 CHG 门控后，强行把 `③ MoTE` 锁死在原版路由结果上，不许它乱跳。
- **效果怎么样（ISIC2016，3 种子严格对照）**：
  - **零重训诊断**（直接把旧版已存门控锁死路由）：路由翻转从 `111 / 116` 次直接降为 **0 次**，单 seed Dice 立刻从 `0.9180 → 0.9188`（`+0.08 pp`）、`0.9185 → 0.9192`（`+0.07 pp`），简单图不再掉点。
  - **锁死路由重训（3 种子）**：均值 `0.91853 ± 0.00047`（`+0.195 pp`，方差明显变小，0 翻转）。
- **结论**：**破案了！** 路由漂移确实是拖后腿的元凶。但 2A 推理时必须先跑一遍原版模型拿路由、再跑一遍 CHG，开销翻倍且天花板仍受限于只有 16 个前置头，因此立刻推进到 2B。

### Step 2B：把门控挪到路由后面（Post-Router Safe Zone）
- **为什么做**：既然路由前面的门控会惹毛路由器，那把门控直接放到 **Layer 1 的 `③ MoTE` 路由器之后** 不就天生 0 翻转、且只需跑一次前向了吗？
- **方法怎么做**：
  - 查看架构图中的红色“路由分界线”：Layer 1 算完 `moe_idx` 之后，还有两个注意力层——**Layer 1 的 `④ cross_attn_i2t`（8 头）** 和 **`⑤ final_attn_t2i`（8 头）**，合起来**恰好也是 16 个头**（命名为 `post_router_16`）。
  - 同时也测试了放开整个 Decoder 全部 4 类注意力层共 **56 个头**（`decoder_all_56`：`16 self + 16 t2i + 16 i2t + 8 final`）。
- **效果怎么样（ISIC2016，3 种子均值）**：
  - **`2B_post_router_16`（同样只要 16 个参数！）**：Test Dice 从 `0.91658 → 0.92023`（**`+0.365 pp`**），相比旧版 16 头（`+0.183 pp`）**收益直接翻倍**！难图（Baseline `<0.85` 的 32 张图）平均暴涨 **`+6.69 pp`**（旧版仅 `+2.54 pp`），且 **0 次路由翻转**！
  - **`2B_decoder_all_56`（56 参数）**：Test Dice 推进到 **`0.92239`（`+0.581 pp`）**，难图均增 **`+8.93 pp`**，95% CI 全部严格大于 0。
- **意外的大发现**：后面做头权重分析时发现，SegMoTE 解码器里最强的几个干扰头（`final_attn_t2i` 的 **H0、H2、H4**）全都藏在最后一层里，旧版 CHG 完全漏掉了它们！

---

## 3. Step 2C：可微分软路由（把“硬选 1 张”改成“软融合 4 张”）

- **为什么做**：在 2B 里虽然 `decoder_all_56` 涨到了 `+0.58 pp`，但如果把路由前面的头也全打开，依然会有 ~164 次路由翻转。我们希望**彻底消灭 `argmax` 带来的梯度断点**，让路由前后的所有注意力头都能端到端平滑优化。
- **方法怎么做**：
  - 在 `TwoWayAttentionBlock`（[transformer.py](file:///mnt/data2/wmq/guider/SegMoTE/segment_anything/modeling/transformer.py#L439)）里保留带梯度的 `last_token_scores_grad`。
  - 在 `MaskDecoder`（[mask_decoder.py](file:///mnt/data2/wmq/guider/SegMoTE/segment_anything/modeling/mask_decoder.py#L128-L133)）最后输出端，用温度软路由替代不可微的 `M[moe_idx]`：
    $$w = \text{softmax}\left(\frac{\text{token\_scores}}{\tau}\right), \qquad M_{\text{out}} = \sum_{e=0}^{3} w_e \cdot M_e$$
  - 这样 4 张候选掩码按路由器打分平滑加权，梯度可以顺着 `M_e` 和 `w_e` 一路无损反传回全模型所有门控！
- **效果怎么样（仅 Decoder 56 头）**：
  - **ISIC2016**：从 `0.9224` 进一步升至 **`0.9242`（`+0.76 pp`）**。
  - **CHAOS MRI（腹部肝脏，按病人严格划分）**：GT 框 **`0.9264`（`+0.61 pp`）**，噪声框 **`+1.39 pp`**，单点提示 **`+6.27 pp`**。

---

## 4. Step 3A & Step 3B：打破 4 专家头共享 & 动态门控

- **为什么做**：之前 4 个专家 Token 共用同一套注意力头门控（3A 想验证“给 4 个专家各配一套门控”行不行）；另外所有图片共用一套静态门控无法应对不同难度/不同提示的图片（3B 想验证“按输入图动态生成门控”行不行）。
- **方法怎么做**：
  - **Step 3A（专家专属门控 `per_expert_96`）**：在 `t2i` 和 `final_t2i` 中，对 `T[9:13]` 这 4 个专家 Token 分别配 4 组独立头门控（`4 × 8 × 3 = 96` 个参数），实现“专家 0 用头 A、专家 1 用头 B”。
  - **Step 3B（输入条件动态门控 `dynamic_56`）**：用一个极小 MLP（`~28K` 参数）读取当前图像的全局特征，实时预测当前样本专属的门控偏移量 $\Delta g(x)$。
- **效果怎么样（仅 Decoder）**：
  - **Step 3A（96 参数）**：在两套数据集的**±15% 噪声框**上全部拿到 Decoder 最强——ISIC **`+0.71 pp`**、CHAOS MRI **`+1.71 pp`**！证明打破专家头共享确实显著提升抗噪鲁棒性。
  - **Step 3B（动态门控）**：在 CHAOS MRI 的**单点提示（`point_1`）**上直接暴涨 **`+9.73 pp`**（`0.6860 → 0.7833`），ISIC 单点也涨 `+0.48 pp`。

---

## 5. 真正的大突破：全模型 200 头 CHG（打开 ViT Encoder 的 144 个头）

- **为什么做**：前面所有实验都只改了 Decoder（最多 56 个头），完全没碰最重的 **ViT-B Image Encoder（12 层 × 12 头 = 144 个头）**。如果自然图像预训练的 SAM ViT 在看医学图像时，底层视觉头就在提取毛发、伪影等干扰特征，那只在 Decoder 擦屁股永远治标不治本！
- **方法怎么做**：
  1. 在 [image_encoder.py](file:///mnt/data2/wmq/guider/SegMoTE/segment_anything/modeling/image_encoder.py#L55-L106) 给 12 个 ViT Block 的 `attn.proj` 全部挂上 `forward_pre_hook`，增加 **12 × 12 = 144 个标量门控**；加上 Decoder 56 头，全模型共 **200 个标量门控**（仅占 1 亿参数的 **0.0002%**！）。
  2. 修复 [model.py](file:///mnt/data2/wmq/guider/SegMoTE/model.py#L54) 中原本写死的 `interm_embeddings[0].detach().clone()`，在训练期保留 Block 2 高分辨率跳连的梯度图，让边界梯度能直达浅层 ViT 门控。
  3. 训练时使用 **2C 软路由 + 纯 Dice Loss**；同时也做了严谨的因果分类对照（$G^+$ 促进型 / $G^-$ 抑制型）。
- **效果怎么样（直接起飞！）**：
  - **ISIC2016（仅 200 个标量参数，3 种子严格复现）**：
    - 只开 Encoder 144 头就暴涨 **`+1.29 pp`**（`0.9166 → 0.9295`），证明大头收益确实在 Encoder！
    - **全模型 200 头（静态，3 种子均值）**：硬路由 **`0.9308 ± 0.0008`（`+1.42 pp`）**，三个种子的 95% CI 全部显著大于 `+0.73 pp`！
    - **叠加 2C 软路由**：达到 **`0.9320 ± 0.0009`（`+1.54 pp`）**——**正式超过原版 SegMoTE 的 4 专家 Oracle 天花板（`0.9309`）！**（也就是说，哪怕原版每次作弊偷看标准答案选最好的专家，也打不过只加了 200 个开关的 CHG！）
    - **全模型 200 头 + 动态门控（`full200_dynamic`）**：ISIC 最高冲到 **`0.9343`（`+1.78 pp`）**，噪声框 `+1.27 pp`；CHAOS MRI 噪声框 **`+2.74 pp`**、单点提示暴涨 **`+13.33 pp`（`0.6860 → 0.8193`）**！

---

## 6. CHG × GUIDER 协同（精度 + 校准 + 失败预警 1+1 > 2）

- **为什么做**：项目一开始还尝试了 GUIDER（基于 Dirichlet 证据理论融合多专家输出并估计不确定性），但原版 SegMoTE 直接接 GUIDER 效果一般。我们想验证：当 CHG 先把干扰头清干净之后，再接 GUIDER 会发生什么？
- **方法怎么做**：
  - 推理期零额外训练，取出 4 个专家的候选分割 logits $z_e$，构造 Dirichlet 证据参数 $\alpha = 1 + \text{softplus}(z)$，按证据权重融合 4 路掩码，同时把 4 个专家之间的分歧度量作为逐像素/整图不确定性（Epistemic Uncertainty），用于校准概率（ECE）和检测分割失败案例（AUROC）。
- **效果怎么样**：
  - **精度严格叠加**：CHAOS MRI 上，CHG 先把基线从 `0.9203 → 0.9242`，GUIDER 再稳定推到 **`0.9269`**（`+0.27 pp`，CI `[+0.10, +0.45]` 统计显著）；ISIC 上达到 `0.9316`（3 种子均值 `0.9320`）。
  - **临床可靠性飞跃**：ISIC 上，**免训练失败案例检测 AUROC 从 `0.611` 飙升至 `0.832`（`+22.1 pp`！）**；在后续全部 **5 个医学模态**上，校准误差（ECE）无一例外全部大幅下降 **13.4% ～ 33.7%**！
  - **机理原因**：原版模型因为有干扰头搅局，4 个专家在好图上瞎吵架、在坏图上盲目自信；CHG 关掉干扰头后，4 专家的分歧变得高度忠实于真实分割难度！

---

## 7. 五模态扩张与顶会级科学发现：“双层因果头规律”

- **为什么做**：只测 ISIC（皮肤镜）和 CHAOS MRI（肝脏）两个模态太单薄，且前期发现两者直接迁移会掉点（`-1.15 ~ -5.58 pp`）。为了把规律做实、验证是不是普适的医学成像规律，我们把基准扩充到了 **5 大完全不同的成像物理模态**（全部严格划分独立测试集，MRI/CT 按病人划分零泄漏）：
  1. **ISIC**：光学皮肤镜 RGB（皮肤病变，Test 379）
  2. **CHAOS_MRI**：腹部磁共振（肝脏，Test 4 病人 174 切片）
  3. **CHAOS_CT**：腹部 X 射线 CT（**同样是肝脏，与 MRI 做严格同器官跨模态对照！** Test 4 病人 389 切片）
  4. **BUSI**：乳腺超声灰度散斑（乳腺肿块，Test 129）
  5. **Kvasir-SEG**：结肠内镜 RGB（结肠息肉，Test 120）

- **实验结果一：单模态全模型 200 头全面开花**
  - 仅用 200 个标量，全部 5 个模态都显著涨点：Kvasir **`+4.59 pp`**、BUSI **`+2.36~2.78 pp`**、ISIC **`+1.37~1.57 pp`**、CHAOS MRI 单点 **`+7.87 pp`**、CHAOS CT 噪声框 **`+3.48 pp`** / 单点 **`+5.42 pp`**。

- **实验结果二：5×5 跨模态迁移矩阵实锤“普遍负迁移”**
  ![5x5 跨模态迁移矩阵与 Encoder vs Decoder 相关性](/home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig1_5x5_transfer_and_corr.png)
  - 20 个跨模态迁移对中，**18 个出现负迁移**！
  - 最硬核的证据：**`CHAOS_CT`（肝脏）→ `CHAOS_MRI`（同样是肝脏！）** 直接暴跌 **`-4.21 pp`**，CT → 超声更是暴跌 **`-10.95 pp`**！这证明冲突的根源不是器官不同，而是**底层成像物理机制不同**。

- **实验结果三：全部 10/10 模态对无一例外服从“双层因果头规律”**
  ![200 头五模态热力图与层级分歧](/home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig2_200head_modality_heatmap.png)
  - **ViT Encoder 144 头**：跨 5 模态的 Pearson 相关性平均只有 **`r = 0.125`**（范围 `[-0.062, +0.277]`）——**几乎正交，高度模态专属**！
  - **MaskDecoder 56 头**：跨 5 模态相关性平均高达 **`r = 0.459`**（范围 `[+0.297, +0.563]`）——**是 Encoder 的 3.7 倍，且 10 对模态区间零重叠！**
  - **精确定位两类关键头**：
    - **跨全部 5 模态的通用干扰头**：`dec.final.t2i.H2`（5 模态均值 **`0.046`**）、`dec.final.t2i.H0`（均值 **`0.102`**）——无论什么医学图像都应该关掉。
    - **典型模态冲突头**：如 `enc.L11.H0` 在放射影像（MRI `0.813` / CT `0.955`）是强促进头，在非放射影像（ISIC `0.000` / 超声 `0.000` / 内镜 `0.130`）却变成强干扰头！

---

## 8. 最终统一解法：`ModalityCHGBank` & 诚实对比 LoRA

### 8.1 `ModalityCHGBank`：一套模型打通 5 大模态（零标签自动路由）
- **为什么做**：既然 Encoder 144 头高度模态专属，那么把 5 个模态混在一起硬训一套静态 200 头（`joint_static_200`）一定会被拉扯妥协（实测 5 模态均值只能涨 `+0.85 pp`，CT 甚至倒跌 `-0.32 pp`）。我们需要一个**单套统一模型、测试时不用告诉它这是 CT 还是超声、却能追平甚至超过 5 个独立模型**的方案。
- **方法怎么做（[chg_bank.py](file:///mnt/data2/wmq/guider/SegMoTE/chg_bank.py)）**：
  1. **维护一个小巧的门控原型库**：$G_{\text{bank}} \in [0, 1]^{5 \times 200}$，总共只有 **1,000 个浮点数（4 KB！）**。
  2. **Pre-Block-0 轻量视觉指纹路由器**：在进入 ViT Block 0 之前，直接从原图 `x` 提取 9 维 RGB 颜色统计 + 从冻结的 `patch_embed` 提取 1536 维空间均值/标准差 = 1545 维指纹（耗时 `< 0.1 ms`），过极轻 MLP（`LN → 1545 → 64 → 5 → softmax`）自动输出当前图像的模态概率 $\pi_k(x)$。
  3. **按样本实时合成并注入**：$G(x) = \sum_{k=1}^5 \pi_k(x) \cdot G_{\text{bank}}[k] \in [B, 200]$，拆成 144 个注入 ViT Encoder、56 个注入 MaskDecoder。
- **效果怎么样（5 模态 × 3 种提示全面碾压！）**：
  ![五模态统一模型对比柱状图](/home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig3_unified_multimodal_bars.png)
  - **自动路由准确率**：测试时零模态标签，5 模态平均路由准确率高达 **99.8%**（ISIC 99%，MRI/CT/超声/内镜全部 100%！）。
  - **GT 框（5 模态均值）**：硬路由 **`+1.83 pp`** / 软路由 **`+1.89 pp`**——远超 `joint_static_200`（`+0.85 pp`），并且**正式反超 5 个独立单模态专用模型的均值（`+1.81 pp`）**！（其中 ISIC 冲上 **`0.9349`（`+1.83 pp`）**！）
  - **±15% 噪声框（5 模态均值）**：硬路由 **`+2.92 pp`**（5/5 模态 95% CI 全部严格 > 0！）/ 软路由 **`+3.37 pp`**，反超 5 个独立模型均值（`+2.37 pp`）足足 **`+1.00 pp`**！
  - **单点提示（5 模态均值）**：硬路由 **`+5.21 pp`** / 软路由 **`+6.50 pp`**（MRI 暴涨 **`+14.76 pp`**、Kvasir **`+9.62 pp`**、CT **`+6.46 pp`**），反超 5 个独立模型（`+4.44 pp`）足足 **`+2.06 pp`**！

### 8.2 诚实评估：CHG（200 参数）vs Decoder LoRA-r4（141,312 参数）
![低样本量 CHG vs LoRA 曲线](/home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/fig4_lowdata_chg_vs_lora.png)
- **我们做了什么对照**：在 BUSI（超声）和 Kvasir（内镜）的 `10% / 25% / 50% / 100%` 训练数据量下，公平对比 **Full-200 CHG（200 参数）** 和 **Decoder LoRA rank=4（141,312 参数，是 CHG 的 707 倍）**。
- **诚实结果**：
  - **LoRA 的优势**：在单模态有监督场景下，LoRA 的绝对分割上限确实更高（如 100% 数据下 BUSI `0.9101` vs CHG `0.8887`，Kvasir `0.9112` vs CHG `0.8667`），因为 LoRA 有 707 倍参数量直接重写 Q/K/V/O 权重矩阵，相当于学了新特征；而 CHG 只做“开关调节”，不创造新特征。
  - **CHG 不可替代的四大优势（也是论文真正的卖点）**：
    1. **极致参数与零推理延迟**：每模态仅 **200 个浮点数（0.8 KB）**，推理零额外矩阵乘，甚至可以把 `g=0` 的头剪枝加速；42 张小样本就能稳拿 `+1.5~2.5 pp`。
    2. **机制可解释性与科学发现**：LoRA 是黑盒，CHG 揭示了医学大模型 **“Encoder 模态正交 vs Decoder 跨模态共享”** 的底层规律并定位具体干扰头。
    3. **无冲突多模态扩展**：`ModalityCHGBank` 仅用 4 KB 原型库即可支持多模态无标签切换、零灾难性遗忘。
    4. **与 LoRA 正交可结合**：完全可以先用 CHG 关掉模态干扰头，再对保留的有效头加轻量 LoRA（**CHG-Guided LoRA**），兼得两家之长！

### 8.3 最新合体实验：Encoder 按模态分工 + Decoder 按专家分工（`ModalityCHGBank-PE272`）
- **为什么做**：把 ViT Encoder 144 头（按模态路由）与 Step 3A 的 Per-Expert 4×8 专属门控（按专家分工）结合，验证“双分工”是否优于 Decoder 共享门控的 `Full-200` / `Bank-200`。
- **方法怎么做**：
  - 在 [transformer.py](file:///mnt/data2/wmq/guider/SegMoTE/segment_anything/modeling/transformer.py) 中新增 `decoder_all_pe_128`：保留 `self_attn` 和 `i2t` 的 32 个共享头，把 `L0.t2i`、`L1.t2i`、`final.t2i` 全部改为 `4 专家 × 8 头 = 96` 专属门控（合计 Decoder `128` + ViT `144` = **`272` 参数**；5 模态原型库 `5 × 272 = 1,360` 浮点数 ≈ **5.3 KB**）。
  - 在 GPU 1 上用完全一致的数据与超参完成 5 模态单域与统一多模态对比（脚本：[run_enc_per_expert_study.py](file:///mnt/data2/wmq/guider/SegMoTE/tools/run_enc_per_expert_study.py)，数据：[results.json](file:///mnt/data2/wmq/guider/SegMoTE/outputs/enc_per_expert_study/results.json)）。
- **核心结果（5 模态均值）**：
  - **4 专家确实强烈分工，没有塌缩**：在紧邻路由器的 `L1.t2i` 层，4 个专家两两门控的 L1 差异高达 **`0.504`**、最大分化达到 **`1.000`**（0 vs 1 彻底分化），两两相关性为负值 **`r = -0.147`**（说明 4 位画师真的把 8 个注意力头拆分着看了！）。
  - **硬路由抗噪与单点提示显著更强**：
    - 单域 `Enc144+AllPE128 (272)` 相比 `Full-200`：硬路由噪声框 **`+0.54 pp`**（`0.8826` vs `0.8772`），硬路由单点 **`+0.84 pp`**（`0.8218` vs `0.8135`），且 6/6 项全胜 `Enc144+PE96 (240)`。
    - 统一多模态 **`Bank-PE272`** 相比 `Bank-200`：硬路由噪声框 **`0.8871 (+3.36 pp)`** vs `0.8827 (+2.92 pp)`（**`+0.44 pp`**），硬路由单点 **`0.8280 (+5.89 pp)`** vs `0.8212 (+5.21 pp)`（**`+0.68 pp`**，并救回了 `Bank-200` 在 BUSI 单点上的掉点 `0.7289 → 0.7530`）。
  - **软路由 GT 框与 GUIDER 不确定性全面创新高**：Soft `gt_bbox` 5 模态均值达到 **`0.9131 (+2.01 pp)`**（超越 `Bank-200` 的 `0.9119`）；GUIDER 失败检测 AUROC 在 **全部 5/5 模态上无一例外全部提升**（均值 `0.580 → 0.614`），Dirichlet 校准后 Dice 达 **`0.9130`**、ECE 降至 **`0.0198`**。
  - **诚实边界**：干净 GT 框硬路由与 `Bank-200` 基本持平（`0.9111` vs `0.9113`），软路由单点略低 `-0.16 pp`（`0.8324` vs `0.8340`，因为单专家本身变强缩小了硬/软差距）。

### 8.4 终极对照实验：5 模态统一 CHG vs Joint LoRA vs `CHG-Guided LoRA`（含遗忘与延迟实测）
- **为什么做**：回答两个最关键的审稿人问题——① 在 5 模态统一设定下，CHG 对比同等训练条件的联合 LoRA（Decoder LoRA 与 Full ViT+Decoder LoRA）到底谁强？② CHG 和 LoRA 是互斥还是互补？
- **实验设定（GPU 3，A800 80GB，脚本 [run_multimodal_chg_vs_lora.py](file:///mnt/data2/wmq/guider/SegMoTE/tools/run_multimodal_chg_vs_lora.py)，数据 [results.json](file:///mnt/data2/wmq/guider/SegMoTE/outputs/multimodal_chg_vs_lora/results.json)）**：
  - 全部 4 个模型使用完全一致的 5 模态均衡样本池（每模态 800 张）与完全相同的 `prompt_mix`（GT / Noisy / 1-pt 各 1/3，6 epoch × 200 step，纯 Dice Loss，软路由训练）。
  - 同时修稳了 `ModalityCHGBank-PE272` 的 Stage-1 冻结路由器：5 模态测试路由准确率恢复至 **`99.78%`**（`CHAOS_MRI` `92.53% → 100.00%`！），`bank_pe272_stable` 的 `point_1` 直接跃升至 **`84.11% (+7.21 pp)` Hard / `84.48% (+7.57 pp)` Soft**。
- **核心结果（5 模态均值）**：
  - **纯分割精度上限**：`Joint_Full_LoRA_r4`（362K 参数，267×）最高（GT `92.11%` / Noisy `90.76%` / 1-pt `88.71%`），`Joint_Dec_LoRA_r4`（141K，104×）次之（`91.79% / 90.27% / 87.40%`），纯 `bank_pe272_stable`（仅 1,360 门控参数）为 `91.01% / 88.60% / 84.11%`。**结论诚实明确：CHG 不能替代 LoRA 拼纯有监督裸分上限。**
  - **正交互补性（`CHG-Guided LoRA = Bank-PE272 + Dec_LoRA_r4`）**：仅叠加 1,360 个 CHG 门控（不动 ViT 权重），在全部 3 种提示（Hard & Soft 6/6 项）上**全面超越纯 `Joint_Dec_LoRA_r4`**（`91.96% / 90.39% / 87.49%` Hard，`92.05% / 90.50% / 87.69%` Soft），在 Kvasir 拿下全场第 1（`89.77%`），并用不改 ViT 权重拿回了 `Full_LoRA` 在 GT 框上 55% 的额外增益。
  - **GUIDER 不确定性与校准（重大亮点！）**：纯 `Joint_Dec_LoRA_r4` 会把失败检测 AUROC **直接打崩到随机猜测（`0.499`）**；而叠入 CHG 的 `chg_guided_lora` **将 AUROC 救回 `0.596`（`+9.7 pp`）并拿到全场最低校准误差 ECE（`0.01847`）**；纯 `bank_pe272_stable` 保持全适配模型最高 AUROC（`0.603`）。
  - **增量扩展防遗忘与极致存储**：用新模态（Kvasir 4 epoch）继续适配后，`Joint_Dec_LoRA_r4` 和 `Joint_Full_LoRA_r4` 在另外 4 个老模态上发生明显灾难性遗忘（Noisy 平均暴跌 `-1.67 / -1.48 pp`，最差单个老模态掉 **`-2.75 pp`**）；而 `ModalityCHGBank-PE272` 仅需新增 **1.06 KB**（比 LoRA 小 **519×～1,333×**），老模态遗忘严格为 **`0.00 pp`**，且 `bs=8` 仅增加 `+1.40%` 延迟（`20.79 ms/img` vs `Full-LoRA` `21.89 ms/img`）。

---

## 9. 核心代码与报告索引（GitHub 分支 `feat/chg-attention-gating`）

- **架构图与详细报告**：
  - 简洁端到端中文架构图：[model_arch_clean.md](file:///home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/model_arch_clean.md)
  - 2A / 2B / 2C 四列极简对比图：[chg_2a2b2c_diagram.md](file:///home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/chg_2a2b2c_diagram.md)
  - 第一版通宵实验报告（ISIC + MRI）：[overnight_chg_report.md](file:///home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/overnight_chg_report.md)
  - 第二版五模态实验报告：[multimodal_5mod_report.md](file:///home/wmq/.gemini/antigravity/brain/cb446c76-f899-42ab-8999-291461bc88a4/multimodal_5mod_report.md)
- **模型核心代码修改**：
  - ViT Encoder 144 门控：[image_encoder.py](file:///mnt/data2/wmq/guider/SegMoTE/segment_anything/modeling/image_encoder.py#L52-L135)
  - MaskDecoder 56 门控 & 2A/2B/2C 支持：[transformer.py](file:///mnt/data2/wmq/guider/SegMoTE/segment_anything/modeling/transformer.py#L105-L553)
  - 输出端 2C 软路由 & 4 专家导出：[mask_decoder.py](file:///mnt/data2/wmq/guider/SegMoTE/segment_anything/modeling/mask_decoder.py#L102-L143)
  - Block-2 跳连梯度保留：[model.py](file:///mnt/data2/wmq/guider/SegMoTE/model.py#L54-L112)
  - 多模态指纹路由原型库：[chg_bank.py](file:///mnt/data2/wmq/guider/SegMoTE/chg_bank.py#L14-L97)
- **实验脚本与原始数据**：
  - 2A & 2B 脚本：[run_chg_2a_2b.py](file:///mnt/data2/wmq/guider/SegMoTE/tools/run_chg_2a_2b.py) → [chg_2a_2b/results.json](file:///mnt/data2/wmq/guider/SegMoTE/outputs/chg_2a_2b/results.json)
  - 第一版通宵套件：[run_overnight_chg_suite.py](file:///mnt/data2/wmq/guider/SegMoTE/tools/run_overnight_chg_suite.py) / [run_overnight_chg_part2.py](file:///mnt/data2/wmq/guider/SegMoTE/tools/run_overnight_chg_part2.py) → [overnight_chg_suite/results.json](file:///mnt/data2/wmq/guider/SegMoTE/outputs/overnight_chg_suite/results.json)
  - 第二版五模态套件：[run_5modality_chg_study.py](file:///mnt/data2/wmq/guider/SegMoTE/tools/run_5modality_chg_study.py) → [multimodal_5mod_study/results.json](file:///mnt/data2/wmq/guider/SegMoTE/outputs/multimodal_5mod_study/results.json)

---

## 10. 下一步最值得推进的方向

1. **未见模态零样本泛化（Leave-One-Modality-Out）**：用 4 个模态训练 `ModalityCHGBank`，直接测试第 5 个训练期从未见过的模态，验证软路由混合已有门控原型的泛化能力。
2. **CHG-Guided LoRA（把 CHG 和 LoRA 结合起来）**：验证在多模态场景下，先用 `ModalityCHGBank` 压掉模态干扰头、再叠加轻量 LoRA，能否同时拿到“LoRA 级的高单域上限 + CHG 级的多模态零冲突”。
