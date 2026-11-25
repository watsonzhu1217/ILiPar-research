# 原始记录与窗口标签质量规则（待冻结）

| 项目 | 历史证据 | 新协议规则与可信度 |
| --- | --- | --- |
| 显式 R/T | `LiPar-main/DataProcessing/data_process.py:10-19` 从攻击原始文件取标签列；`07_window_provenance_validation/*_provenance_summary.json:counts.label_mismatch_rows=0` | 原始末字段 R/T 优先；缺失或其他值标为异常，不能默认为 R。显式字段可信度高，攻击语义仍取决于原数据标注。 |
| 短行与 DLC | `data_process.py:8-19` 的列选择与 `fillna` 将缺失数据字节补 `00`，还可能填 Label=R；`dos_provenance_summary.json:counts.ragged_raw_rows_padded=31188`；共同尾段每源 9,620 行为 6 字段（`08_shared_tail_investigation/tail_identity_results.json`） | 保留原始字段数、DLC 和填充掩码；按 DLC 检查有效数据字节，不把填充 `00` 当真实载荷。短行若末字段显式 R/T，保留其标签；缺失标签单列待审。可信度需按显式/填充分层。 |
| 历史填充标签 | `data_process.py:17-19` 明写 `Label: 'R'` 的 `fillna`；第 07 轮只证实旧原始/处理后配对一致 | 旧 R 可是原始显式 R，也可能是填充结果；新协议必须区分。缺失标签记录不进入正式监督五分类，除非人工核验。 |
| 独立正常源 | `data_process_normal.py:8-25` 给每行插入 R；`normal_provenance_summary.json:counts.pseudoheader_rows=1`，`normal_windows.tsv:global_window=1` 含首行伪表头 | 正常源 R 是按文件来源赋予，不是原始显式标签。新协议首行伪表头隔离且保留异常记录；受影响旧首窗不直接搬进新集。 |
| 窗口标签 | `img_generator_seq.py:40-63` 每 27 行任一 T 即攻击，否则正常，攻击与源内正常独立编号 | 先按可信原始标签形成 27 行完整窗口；任何异常/未知标签使窗口进入隔离池。正常统一定义为 27 条均可信 R；攻击类由所属攻击源与至少一条可信 T 构成，不以文件名独自定攻击。 |

预处理后 CSV 的九个数值字段与旧 PNG 候选窗口只用于历史审计。新协议应保留 `(源、原始行、清洗行、全局窗口、组 ID、阶段、标签可信度、异常码)`，不覆盖旧文件。上述是设计规则，未清洗、未重新生成图像。短行总数及异常详情逐源见 `07_window_provenance_validation/{source}_provenance_summary.json` 与 `{source}_anomalies.json`。

## Unresolved Questions

- 全源缺失标签与 DLC 不一致报文的精确窗口级剔除量尚未按新规则计算；现有候选计数仍基于历史标签。
