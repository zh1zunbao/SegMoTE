# 新服务器 AI 助手一键交接 Prompt

把下面整段代码块复制粘贴给你在新服务器上的 AI 助手（或新对话第一条消息），即可 100% 无缝接续当前全部进度：

```markdown
你正在接手我的博士科研项目 **SegMoTE × CHG（Causal Head Gating）**，代码已经从 GitHub 克隆到当前工作区（仓库 `zh1zunbao/SegMoTE`，分支 `feat/chg-attention-gating`），之前跑完的实验结果与核心小权重已解压回 `outputs/` 目录。

请先阅读仓库里的三份核心文档快速恢复 100% 上下文（不要瞎猜历史结果，以文档和 `outputs/*/results.json` 为准）：
1. `docs/SEGMOTE_CHG_MASTER_SUMMARY.md`（从 2A/2B/2C、全模型 200 头、五模态双层因果律、`ModalityCHGBank-PE272` 到 5 模态 CHG vs LoRA 的完整防忘手册）
2. `docs/PAPER_MAIN_TABLES.md`（Table 1～Table 4 论文级主表与消融表，全部数字均已从磁盘核实）
3. `docs/MEETING_REPORT_BRIEF.md`（最近一次组会汇报结构与核心叙事）

核心已验证结论速览：
- 我们在冻结 SegMoTE (~100M) 上先后解决了路由前硬跳变问题（Step 2A/2B/2C），将 CHG 扩展到全模型 200 头（ViT Encoder 144 + MaskDecoder 56），在 ISIC2016 上仅用 200 标量达到 93.08% Hard / 93.20% Soft（超过原版 4 专家 Oracle 93.09%）。
- 扩充至 5 大医学模态（ISIC、CHAOS_MRI、CHAOS_CT、BUSI、Kvasir）后，发现 18/20 跨模态直接迁移为负迁移（同器官 CT 肝→MRI 肝 -4.21 pp），且 10/10 模态对严格服从“ViT Encoder 144 头跨模态近乎正交 (r=0.125) vs MaskDecoder 56 头跨模态共享 (r=0.459)”的双层因果律。
- 提出 `ModalityCHGBank-PE272`（`chg_bank.py` + `transformer.py` 中的 `decoder_all_pe_128`）：Encoder 144 头靠 Block-0 前轻量视觉指纹自动按模态路由（测试零模态标签，路由准确率 99.78%），Decoder `t2i/final.t2i` 按 4 专家分工（`L1.t2i` 发生负相关分化 `r=-0.147`）；每模态增量仅 1.06 KB、严格 0.00 pp 遗忘，5 模态均值 GT +1.90 / Noisy +3.36 / 1-pt +7.57 pp。
- 5 模态正面对比 `Joint Dec/Full LoRA-r4`：纯 LoRA 裸分上限更高（267× 参数），但纯 Dec-LoRA 把 GUIDER 失败检测 AUROC 打崩到 0.499 且增量适配老模态遗忘 -1.5~-2.75 pp；合体 `CHG-Guided LoRA`（PE272 + Dec-LoRA）6/6 项全胜纯 Dec-LoRA、把 AUROC 救回 0.596 (+9.7 pp) 并拿下全场最低 ECE (0.0185)。

环境与代码踩坑备忘：
- 若使用 PyTorch 2.15，脚本开头务必加 `torch.set_num_threads(1)` 以避免 CPU OpenMP `F.interpolate` SIGSEGV。
- `transformers` 5.x 加载 `segmote.pth` 时注意 `text_model.text_model.*` 前缀重映射（`tools/run_overnight_chg_suite.py` 的 `build_model` 已处理）。
- 低内存原则：不要把全部 FP32 ViT embedding 缓存在 CPU RAM 里。

请先检查当前新服务器的 GPU 型号/数量、conda 环境、数据集和 `outputs/` 文件是否完整就绪，然后告诉我状态。接下来我计划推进两条线之一（等我确认后再动手）：
- 线 1（视觉第一篇论文收口）：在 MedSAM / SAM2 上复现“Encoder 正交 vs Decoder 共享 + ModalityCHGBank + CHG-Guided LoRA”，撕掉单基座标签，补 3-Seed 并准备投稿；
- 线 2（大模型延伸探针）：在 Qwen3.5-27B（48 层 Gated DeltaNet + 16 层 GQA，2,688 门控 ≈ 5.4 KB，需先装 `peft / bitsandbytes / flash-linear-attention / causal-conv1d`）及对照模型上跑 1 天 Go/No-Go 探针（TruthfulQA + GSM8K-2K ECE + MMLU 遗忘），验证 `CHG-Guided LoRA` 缓解 LLM 微调过自信与遗忘的效果。
```
