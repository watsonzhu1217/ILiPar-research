# 05 本轮结论与下一步审核点

基准 `15a35b9944cc11ed698324566dcc13b9481a8dac`；分支 `audit/05-provenance-readiness`。本轮仅新增独立脚本、JSON 和七份报告；未改 `LiPar-main/`、`LiPar-main_new/`、数据、权重或已有报告，未训练、未重建、未提交/推送/合并。证据见 [MODEL_RUNTIME_BLOCKERS.md](MODEL_RUNTIME_BLOCKERS.md)、[IMPROVED_MODEL_SMOKE_REPORT.md](IMPROVED_MODEL_SMOKE_REPORT.md)、[REPARAM_EQUIVALENCE_REPORT.md](REPARAM_EQUIVALENCE_REPORT.md)、[PREPROCESSING_VERSION_DIFF.md](PREPROCESSING_VERSION_DIFF.md)、[SOURCE_CLASS_CONFOUNDING_AUDIT.md](SOURCE_CLASS_CONFOUNDING_AUDIT.md)、[WINDOW_PROVENANCE_FEASIBILITY.md](WINDOW_PROVENANCE_FEASIBILITY.md)。

## 决策摘要

1. **运行证实**：六个选定历史 checkpoint 全部 `weights_only=True`、`strict=True` 加载成功；单批次 CUDA 前向及五张真实测试图的 logits 形状和有限性均通过（`smoke_results.json`，探针 `improved_model_probe.py:170-203`）。这是最小推理就绪，不是论文精度复现。
2. **代码+运行证实**：原训练脚本把 `(logits,timetime)` 送入 CrossEntropyLoss/`torch.max`；ST 模型 CPU 输入与内部 CUDA 隐状态冲突；DW 训练文件还存在 `_075` 训练/_100 保存路径/保存语句注释（`MODEL_RUNTIME_BLOCKERS.md` 所列源码行及 `runtime_diagnostics.json`）。若正式重训，需先审核独立调用层适配，不改网络算法。
3. **运行证实的待解决问题**：五个模型在预设融合容差内；`ParST_100` 的随机批次融合前后 logits 超差，定向结果表明第三空间分支差异放大（`REPARAM_EQUIVALENCE_REPORT.md`、`runtime_diagnostics.json`）。现阶段不能把六个全部称为严格等价，亦不能据少量样本归因融合公式。
4. **代码证实+推测风险**：主正常类来自独立正常 CSV，四个攻击类来自各自攻击 CSV，四源内正常窗口 `0_1..0_4` 未进入主五类训练/测试；全源 `QuantileTransformer.fit_transform` 在划分前且各源单独执行（`SOURCE_CLASS_CONFOUNDING_AUDIT.md`、`img_generator_seq.py:15-23,40-63`）。这构成来源混淆与统计交叉使用的风险，影响量未验证。

## 待用户与 ChatGPT 审核的后续顺序（本轮不执行）

| 优先级 | 审核事项 | 预期动作与批准边界 |
| --- | --- | --- |
| P0 | 先审核这次独立脚本及七份报告 | 核对 `git diff main...HEAD` 为零、`git status --short` 仅新目录；确认是否要提交当前审计分支。未经确认不提交/推送。 |
| P0 | 批准只读流式窗口 manifest | 按 `WINDOW_PROVENANCE_FEASIBILITY.md` 先给 I/O、输出体积和抽样验证方案，再读约 1.42 GB CSV；本轮未跑。 |
| P0 | 定向复核 `ParST_100` 融合差异 | 用事先固定的少量输入、各 CBRblock 钩子/CPU 对照查明误差来源，不改容差、不改源码。新测试范围需审核。 |
| P1 | `0_i` 跨来源正常误报检查 | 先预注册每组样本数、选择规则、阈值；冻结权重，只读评估，历史结果单列。正式性能评估需另行批准。 |
| P1 | 设计新数据版本 | 只有溯源与时间/会话分布确认后，才讨论训练集单独拟合归一化、时间隔离与图像重建；保留旧数据并记录新版本哈希。 |
| P2 | 正式训练/消融 | 在数据方案、调用层补丁、Git commit 与实验注册审核后另行授权。当前禁止启动。 |

## 代码 diff 与工作树

本分支从 `main` 的 `15a35b9944cc11ed698324566dcc13b9481a8dac` 建立；本轮没有修改已跟踪源文件，`git diff main...HEAD` 应为空。新增文件位于 `05_provenance_readiness/`：`improved_model_probe.py`、`runtime_diagnostics.py`、`smoke_results.json`、`runtime_diagnostics.json` 及本目录七份 `.md`。源树算法 diff 为 **0**；这些文件保持未跟踪，等待审核决定是否暂存与提交。准确状态以本轮结束时 `git status --short` 输出为准。

## Unresolved Questions

- 两棵树的实际历史运行配置、六个权重的训练来源与数据版本仍无完整实验登记。
- 现有 PNG 到原始报文/时间戳的逐张映射、跨来源泛化及统计混淆影响尚未定量验证。
- `ParST_100` 融合超差的根本原因、不同硬件上的复现性和速度统一口径尚未确认。
