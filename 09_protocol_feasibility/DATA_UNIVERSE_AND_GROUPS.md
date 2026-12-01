# 数据全集与原始流分组

基准提交 `a59c92293898a063b5b6e81beb5164ca2c24ec87`；本轮只读 `07_window_provenance_validation/outputs/*_windows.tsv`，用 `protocol_counts.py` 校验各 TSV SHA 与对应 `{source}_provenance_summary.json:sha256.manifest`。运行：`& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\09_protocol_feasibility\protocol_counts.py'`。完整计数与原始 CSV 哈希在 `protocol_counts.json:sources`。

| 组 | 原始文件 | 原始行 | 可确定阶段 | 本轮候选用途 |
| --- | --- | ---: | --- | --- |
| N | `LiPar-main/OriginalDataset/normal.csv` | 988,872 | 连续正常来源；首行伪表头单列 | 正常类；36,624 个旧完整窗口，首窗含伪表头 |
| D-pre | `LiPar-main/OriginalDataset/DoS_Attack_dataset.csv` | 间隔前 2,774,703 行 | 描述性前段；102,766 完整窗 | DoS 与源内正常 |
| F-pre | `LiPar-main/OriginalDataset/Fuzzy_Attack_dataset.csv` | 间隔前 2,947,792 行 | 描述性前段；109,177 完整窗 | Fuzzy 与源内正常 |
| G-pre | `LiPar-main/OriginalDataset/Spoofing_the_drive_gear_dataset.csv` | 间隔前 3,552,074 行 | 描述性前段；131,558 完整窗 | Gear 与源内正常 |
| R-pre | `LiPar-main/OriginalDataset/Spoofing_the_RPM_gauge_dataset.csv` | 间隔前 3,730,634 行 | 描述性前段；138,171 完整窗 | RPM 与源内正常 |
| S-tail | 上述四攻击文件的末段 | 各 891,068 行 | 同一个 canonical raw-stream group；全 R | 只定义一次身份，不可作为四个独立来源 |

S-tail 的身份键定义为 `(canonical_stream='shared-tail-08', relative_raw_row_1_based)`。四源物理行分别为 `2,774,704 / 2,947,793 / 3,552,075 / 3,730,635 + relative_row - 1`；处理后 CSV 物理行再加 1。此映射来自 `08_shared_tail_investigation/tail_identity_results.json` 的全尾段逐行字节一致核验，而非 PNG 文件名或哈希。四份尾段时间戳、CAN ID、DLC、数据字节、标签均一致；处理后字段也逐行相同。四份相同流在原 CSV 的 27 行窗口偏移分别为 `21/13/8/17`，因此**原报文身份相同不等于旧 PNG 相同**（`08_shared_tail_investigation/phase_class_results.json`、`cross_source_pixel_results.json`）。

前段的组 ID 分别为 `dos-pre/fuzzy-pre/gear-pre/rpm-pre`，按各自原始物理行与全局窗口号记录；它们是否还共享其他长序列尚未证实。`>1 s` 间隔仅作为本轮描述性阶段界限，不自动称为新采集会话（`07_window_provenance_validation/{source}_anomalies.json`）。独立正常源首行伪表头和旧首窗依照第 07 轮记录保留，未来新协议须明确剔除或隔离，而不能静默复用旧标签（`normal_anomalies.json`、`normal_windows.tsv:global_window=1`）。

## Unresolved Questions

- 前段跨文件重叠及采集会话元数据缺失；不能把五个文件名直接当作五个独立会话。
- S-tail 内部是否还包含相同内容的重复报文，不由四份文件之间的同一性证明排除。
