# 原始末列标签 × DLC 全量审计

## 方法与可复核输入

审计分支 `data/14-full-build-final-audit`，基准 HEAD `50778d4685d51e196b73d746d6d154d4dab00a88`。执行：

```powershell
.\.venv-ilipar-dw\Scripts\python.exe -B data/14_full_build_final_audit/raw_label_dlc_audit.py
.\.venv-ilipar-dw\Scripts\python.exe -B data/14_full_build_final_audit/append_frozen_count_checks.py
```

第 07 轮在 [`provenance_stream.py`](../../07_window_provenance_validation/provenance_stream.py) 第 255–256、315 行将不足 12 列的行补齐，再以第 12 列或 R 计数。新 [`raw_label_dlc_audit.py`](raw_label_dlc_audit.py) 第 51–73 行则从四份攻击 CSV 的实际末列读取显式 R/T，并检验 `字段数 = DLC+4`；独立正常源仍按来源赋予 R，第一物理行伪表头单列。脚本按原始物理行每 27 行配对一条第 07 轮 TSV 记录，核对窗口号、行区间、T_count、R_count；同时复算固定列结果以确认 TSV 能由旧规则重现（第 75–151 行）。四份攻击 CSV、正常 CSV 与五份 TSV 均完成流式扫描，原始 CSV SHA 与冻结配置、TSV SHA 与第 07 轮摘要一致。原始路径及每份 SHA 见 [`RAW_LABEL_DLC_CROSS_AUDIT.json`](RAW_LABEL_DLC_CROSS_AUDIT.json) `sources.*.raw_csv/raw_sha256/window_tsv/window_tsv_sha256`，冻结配置是 [`frozen_protocol_v1.json`](../../11_dataset_builder_pilot/frozen_protocol_v1.json)。

## DLC × 原始显式标签

| 来源 | DLC<8：R | DLC<8：T | DLC=8：R | DLC=8：T | 完整窗口 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DoS | 31,188 | 0 | 3,047,062 | 587,521 | 135,769 |
| Fuzzy | 87,836（2: 34,382；5: 53,451；6: 3） | 0 | 3,259,177 | 491,847 | 142,180 |
| Gear | 40,165 | 0 | 3,805,725 | 597,252 | 164,560 |
| RPM | 41,476 | 0 | 3,925,329 | 654,897 | 171,174 |

四攻击源短 DLC 共 **200,665 行，全部显式 R**；显式 T 全为 DLC=8。独立正常源另有 DLC2/R 10,129、DLC5/R 50,606、DLC8/R 928,136，首行伪表头 1 行（JSON `dlc_by_explicit_label`）。全部 17,558,347 行、650,307 个完整窗口已扫描，四攻击源没有无效标签/字段行；实际运行 71.854 秒（同 JSON `elapsed_seconds`）。这是当前五份文件的完整观察，不是对其他原始文件格式的保证。

## 窗口与冻结计数

**五来源所有完整窗口的 T_count、R_count 不一致数均为 0。** train、val、test、embargo、独立正常源 quality_reject、四攻击源共同尾段及跨尾段边界窗口均为 0；各来源逐阶段覆盖与计数在 JSON `phase_window_counts/phase_mismatch_windows`。每个攻击源的共同尾段边界跨窗 1 个，后续共同尾段完整窗口 DoS/Fuzzy/RPM 各 33,002、Gear 33,001，均无标签差异。完整不一致明细 [`outputs/window_mismatches.tsv`](outputs/window_mismatches.tsv) 只有 142 B 表头，SHA-256 `51d52621ad12eb0c6c43eb90650726b6bfa5163967b3fb39ee34733040e0eed3`；该文件在 Git 排除的 `outputs/` 中。

冻结配置的各来源 `expected_counts` 37 个非空格及 `expected_total_counts` 15 个 train/val/test 格，与末列重算值的差均为 0（JSON `per_source_revised_minus_expected_counts`、`revised_minus_frozen`）。例如冻结总计仍为 train 正常 164,301、DoS 25,303、Fuzzy 32,550、Gear 41,765、RPM 45,076；val/test 的全部数值见 JSON `revised_total_counts`。这次发现的解析写法差异**没有改变当前冻结数据的窗口标签或数量**。旧报告 `label_mismatch_rows=0` 本身不足以证明这一结论；本结论来自本轮按末列重新读取的全量核验。

小型审计 JSON SHA-256：`b4c4c188d5431a1dac14b25cc050769364f5bb6e21130dbdaf4e42bb3268108b`。未修改任何 CSV、TSV、PNG、冻结配置或模型。
