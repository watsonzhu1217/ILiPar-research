# 06 阶段决策建议与停止点

本轮基于已保存且已推送的第 05 轮提交 `55f70d5dc00104f51e88aaa3a383bcdf71a866b0`，在**仅本地** `audit/06-targeted-validation` 分支新增诊断材料。第 06 轮尚未提交、推送或合并；历史模型源码、权重、CSV、PNG 和论文未改。下述证据分别见 [FUSION_NUMERICAL_DIAGNOSIS.md](FUSION_NUMERICAL_DIAGNOSIS.md)、[SOURCE_NORMAL_STRESS_TEST.md](SOURCE_NORMAL_STRESS_TEST.md) 和 [PROVENANCE_SCAN_EXECUTION_PLAN.md](PROVENANCE_SCAN_EXECUTION_PLAN.md)。

## 本轮决策要点

1. **运行证实**：ParST_100 在默认 CUDA/cuDNN 允许 TF32 时，原随机批次融合前后 logits 误差超出第 05 轮预设容差；关闭 cuDNN TF32 后，同批次进入容差，五张真实图两设置下均进入容差且预测类别不变（`fusion_numerical_results.json`）。明显放大从未融合的 `branch3.conv5[0]` 1×1 卷积开始，而三个 CBRblock 的部署核/偏置与等效计算值逐元素一致、局部 CPU FP64 对照约 `10⁻¹⁵`（`STpar_new.py:326-333`；`fusion_bridge_results.json`、`fusion_numerical_results.json`）。**建议**：下一轮若使用部署模型，应把数值模式和容差作为实验配置记录；目前不改网络算法，也不把本轮结果扩展为全输入域证明。
2. **运行证实**：按预先冻结的 500 张样本清单，主正常组两模型均预测 Normal 100/100；四个攻击源的 `0_i` 正常组，DW 各组预测 Normal 10–23/100，ST 4–9/100（`sample_manifest.json`、`source_normal_results.json`）。**建议**：把跨来源正常窗口误报与旧主测试精度并列展示为不同来源条件的探索性证据；先核实 `0_i` 原始行/时间戳及攻击上下文，再设计正式外部分布评估。此差异不足以单独证明模型使用来源信息。
3. **已规划未执行**：完整 CSV 溯源需读约 1.423 GB；若再独立哈希则读约 2.845 GB，输出预计 120–250 MB。前缀 500,000 行有界解析外推 40.36 秒仅是读解析基线，完整流程暂按 3–30 分钟和至少 500 MB 新空间规划（`scan_estimate_results.json`、`PROVENANCE_SCAN_EXECUTION_PLAN.md`）。**建议**：由用户另行批准后先做一来源流式试跑，再决定全量执行。

## 等待审核的顺序

| 顺序 | 审核问题 | 本轮边界 |
| --- | --- | --- |
| 1 | 审核第 06 轮四份报告、五个独立脚本和结果 JSON；确认采样规则、置信区间解释和数值诊断 | 不提交、不推送第 06 轮，等待你与 ChatGPT。 |
| 2 | 是否批准单来源流式溯源试跑及随后全量扫描 | 本轮只读前缀 21.06 MB，没有扫描全部 1.423 GB。 |
| 3 | 是否把跨来源正常窗口作为正式消融/稳健性检查，及如何控制采集场景 | 本轮仅各源 100 张；不调权重/阈值，不估正式独立测试性能。 |
| 4 | 是否冻结新的时间隔离、训练集拟合归一化的数据协议 | 需先完成来源映射与各类时间分布、边界计数；不以旧 99.99% 精度选择划分。 |

## Git 与代码 diff

`audit/05-provenance-readiness` 已推送到私有 `origin`，远端分支和本地提交均为 `55f70d5dc00104f51e88aaa3a383bcdf71a866b0`；`main` 仍为 `15a35b9944cc11ed698324566dcc13b9481a8dac`（本轮 `git ls-remote origin refs/heads/...` 输出）。第 06 轮只在 `06_targeted_validation/` 增加脚本、JSON 和本轮四份报告；对已跟踪历史代码的 `git diff` 为零，当前文件保持未跟踪供审核。精确文件清单和大小以本轮结束时 `git status --short --untracked-files=all`、`Get-ChildItem 06_targeted_validation -File` 为准。

## Unresolved Questions

- 超差是否出现在更广输入/其他硬件及 cuDNN 底层选择，尚未验证；不能把禁用 TF32 视为全局模型修复结论。
- `0_i` 每张图的原始标签、攻击事件邻近程度和会话归属尚待流式映射；当前来源差异的因果机制未证实。
- 完整溯源时长、实际输出规模及能否恢复旧图像逐像素生成状态，需后续小范围试跑确认。
