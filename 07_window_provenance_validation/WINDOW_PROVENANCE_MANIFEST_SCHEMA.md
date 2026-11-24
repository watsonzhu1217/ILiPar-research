# 07 窗口溯源清单结构与证据等级

**基准**：第 06 轮提交 `933c5db5faee9d3725a1eb00e235bcbe59dab38f`；本地分支 `audit/07-window-provenance`。五个完整 TSV 位于 `07_window_provenance_validation/outputs/{normal,dos,fuzzy,gear,rpm}_windows.tsv`，由根 `.gitignore:38` 的 `**/outputs/` 排除；Git 只保留本目录小型脚本、摘要 JSON、异常计数与哈希。输入 CSV/PNG/权重均只读。

## 数据源目录

`provenance_stream.py:32-38,172-193` 固定源 ID 与真实路径，扫描摘要 `*_provenance_summary.json` 同时记录绝对及仓库相对路径、原始/处理后 CSV 的 SHA-256、TSV 与抽样数值文件哈希。五个对应关系：

| 源 ID / 任务类 | 原始 CSV（前缀 `LiPar-main/OriginalDataset/`） | 处理后 CSV（前缀 `LiPar-main/DataProcessing/PreprocessedData/`） | 图像组 |
| --- | --- | --- | --- |
| normal / 0 | `normal.csv` | `normal_dataset.csv` | `train|val|test/0` |
| dos / 1 | `DoS_Attack_dataset.csv` | `DoS_dataset.csv` | 含 T `train|val|test/1`；全 R `0_train|0_val|0_test/0_1` |
| fuzzy / 2 | `Fuzzy_Attack_dataset.csv` | `Fuzzy_dataset.csv` | 同规则，`2` 与 `0_2` |
| gear / 3 | `Spoofing_the_drive_gear_dataset.csv` | `Gear_dataset.csv` | 同规则，`3` 与 `0_3` |
| rpm / 4 | `Spoofing_the_RPM_gauge_dataset.csv` | `RPM_dataset.csv` | 同规则，`4` 与 `0_4` |

历史代码依据：`LiPar-main/DataProcessing/data_process.py:6,9-13,16-41`、`data_process_normal.py:5,8-25`、`img_generator_seq.py:11-20,30-63`。当前旧脚本的硬编码 `F:` 路径与现存路径不一致（`img_generator_seq.py:12,35-36`）；因此上表是**逐行与数量实测支持的现存候选链**，不是找到当年的运行日志。

## TSV 每行语义

表头在 `provenance_stream.py:39-48`；每行对应一个完整的**连续非重叠 27 原始记录窗口**，按 `img_generator_seq.py:40-63` 推导并流式实现于 `provenance_stream.py:225-359`。关键列：

- `source_id` 与 `global_window`：源内从 1 起的全局 27 行块编号。第 `w` 块的原始 CSV 物理行是 `27(w−1)+1..27w`；处理后 CSV 有 1 行表头，物理行是 `27(w−1)+2..27w+1`。实际起止行也逐块写在 `raw_start_line/raw_end_line/processed_start_line/processed_end_line`。
- `raw_first_timestamp/raw_last_timestamp`：原始首尾字段原文；`valid_first_timestamp/valid_last_timestamp` 排除疑似正常源伪表头及不可解析值。攻击原始文件时间戳在第 0 列，正常文件在第 1 列；预处理选列不保留时间戳（`data_process.py:9`、`data_process_normal.py:8`；解析 `provenance_stream.py:275-324`）。
- `T_count/R_count`：每块从**原始行按历史缺值规则重建**的标签计数；任一 T 则 `expected_class` 为来源攻击类，否则 0。`image_group` 区分 `attack`、`source_normal`、`main_normal`。`within_group_index` 是各组**独立递增**编号，攻击类 PNG 文件名绝不能当成全局窗口号（`img_generator_seq.py:30-32,55-63`；`provenance_stream.py:326-350`）。
- `candidate_split/candidate_png`：根据现存三个目录的数字文件名范围推定并检查存在性（`provenance_stream.py:87-137,338-346`）。这是**候选**路径，不意味着逐像素已证明。各目录的文件数、首尾编号、连续性见对应源的 `directory_ranges` 摘要。
- `pseudoheader_count`、时间戳异常和原始/处理后标签、字段不一致计数逐窗口记录；按源累计数与前 20 个行号实例在 `{source}_anomalies.json`（`provenance_stream.py:81-85,238-304,360-418`）。为避免把 CAN 报文片段加入未来 Git 提交，含原始字段片段的详细异常 JSON 另存于 Git 排除的 `outputs/{source}_anomalies_detailed.json`，父目录摘要已去除 `raw_prefix/processed_prefix`。大于 1 秒的间隔单列为时间结构，不自动判为坏数据。

原始攻击 CSV 存在短行。历史 `pd.read_csv(..., header=None, usecols=...)` 与 `fillna` 将缺尾列补零、缺 Label 补 R（`data_process.py:9,16-26`）；审计工具按位置补齐到 12 列再核对 9 个特征与标签（`provenance_stream.py:244-273`）。第 37 行 DoS 例子及首版安全停止记录见 [PROVENANCE_EXECUTION_REPORT.md](PROVENANCE_EXECUTION_REPORT.md)。正常原始第 1 行的 `,0,1,...,10` 被单独标记为伪表头，**仍按旧脚本纳入窗口，不静默删去**（`OriginalDataset/normal.csv:1`；`data_process_normal.py:8`；`normal_anomalies.json`）。

## 旁路审计文件

`outputs/{source}_sample_numeric.jsonl` 保存冻结清单匹配到的每源 100 个窗口的处理后 27×9 数值，供 50 张有界像素秩检验；不是新数据集。`outputs/sample_provenance_map.jsonl` 有 500 条候选映射、最近 T 窗口与时间距；`outputs/per_image_predictions.jsonl` 有两模型各 500 条 logits/概率。其路径、大小和 SHA-256 在 `normal_context_summary.json`、`per_image_prediction_summary.json`，大文件仍由 Git 排除。

**证据分层**：旧脚本窗口规则是源码证实；十份 CSV 的逐行字段/标签核对、650,307 个窗口与目录存在性是运行证实；500 张图到窗口仍为按编号恢复的候选映射；50 张图的单调像素抽样为必要一致性检查，不能代替历史 QuantileTransformer 的精确像素重建；来源特征与模型误报之间的因果关系未证实。

## Unresolved Questions

- 旧图像生成时的 sklearn 版本、分位转换器拟合状态、运行命令与路径变更没有留档，尚不能精确重建每张 PNG 的全部像素。
- 由大时间间隔推测采集会话边界仍需原始元数据；不能只凭 gap 自动分会话。
