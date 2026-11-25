# 08 新数据协议建议与停止点

**阶段结论**：第 07 轮完整行级核对后，本轮进一步证明四攻击来源各有同一段 **891,068 条、全 R 的原始和处理后记录**；共同尾段虽然报文相同，却因 27 行窗口偏移和候选图像编码出现不同 PNG 像素。报文级候选归属有 **12,436** 个跨来源、跨集合位置（train/val 9,323；val/test 3,113；直接 train/test 0），四源大间隔后没有攻击窗口。证据文件为 `tail_identity_results.json`、`tail_label_results.json`、`cross_source_pixel_results.json`、`phase_class_results.json`、`cross_split_overlap_results.json`；详细解释见本轮其他四份报告。

## 待审核的新协议原则（本轮不实施）

1. **先定义共享流量组。** 对四份尾段使用同一个 canonical raw-stream ID 与相对行号。相同底层报文及其派生的所有 27 行窗口必须进入同一集合，或在新数据版本中只保留一个经过记录的标准副本；不能只靠 PNG/CSV 文件名去重。若保留四份副本用于来源编码研究，应在统计上识别其配对关系且不可跨 train/val/test。依据 `tail_identity_results.json` 和 `cross_split_overlap_results.json`。
2. **再决定切分时间与会话。** 四个大间隔可作为待核实的阶段边界，不自动当成独立会话。先恢复采集元数据；按可证明的采集会话或连续时间段分组，并在边界预设隔离区，检查窗口共享原始报文为零、时间邻近性、跨文件共同尾段组一致。隔离长度应来自数据时间相关性，不从模型精度倒推（`phase_class_results.json`；`LiPar-main/DataProcessing/img_generator_seq.py:40-63`）。
3. **先核对五类，再冻结比例。** 共同尾段/后段只有正常窗口，单独留作五类闭集测试会令攻击类缺失；必须列出每集合 Normal、DoS、Fuzzy、Gear、RPM 的可用窗口数、各来源正常比例和会话覆盖。独立正常源与四攻击来源中的全 R 窗口均应在正常类协议中明确定义；旧 `0_i` 不能默默排除（`phase_class_results.json`、`07_window_provenance_validation/SOURCE_LABEL_VALIDATION.md`）。
4. **统一且仅训练集拟合归一化。** 新切分先在原始/清洗记录级确定，`QuantileTransformer` 等转换器只在训练记录上 `fit`，val/test 只 `transform`；保存 scaler、依赖版本、训练行清单和哈希。新 9×9×3 PNG 及 manifest 必须写到**独立带版本的数据目录**，保留旧 CSV/PNG/权重与历史结果。现有 `img_generator_seq.py:15-23` 的逐来源全文件拟合不能靠移动旧图片修正。
5. **定义正式评估前的门槛。** 先审查去重映射、各类数量、来源/阶段分布、训练/测试隔离区和图像重建小样本一致性；明确当前历史图像仍属候选映射。正式训练和消融需另外授权、记录 Git commit、数据版本、种子和完整命令。旧 99.99% 等结果只标注为旧协议基线，不与新协议结果伪装为同条件比较。

## 本轮 Git 与执行边界

第 07 轮已提交并推送 `audit/07-window-provenance`，完整 SHA `499c2fec0fb2b818d488e5a63f7a53275cdf90f6`，远端分支核验一致；`main` 未改。第 08 轮位于新的**仅本地** `audit/08-shared-tail-investigation`，五份报告、独立只读脚本和小型 JSON 位于 `08_shared_tail_investigation/`；逐样本明细与差异明细在由根 `.gitignore:38` 排除的 `outputs/`。**本轮不提交、推送、合并，不创建正式训练集或运行训练；到此等待用户与 ChatGPT 审核。**

## Unresolved Questions

- 四份文件共有尾段的制作来源与会话身份缺少元数据；大 gap 只能作描述性阶段边界。
- 旧图像的确切 scaler/依赖版本缺失，历史 PNG 到原始行的精确逐像素重建未完成。
- 共同尾段之外的跨来源重复、可支持五类且有严格时间隔离的新 split 数量，需独立数据方案验证。
