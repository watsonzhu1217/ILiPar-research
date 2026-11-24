# 07 流式扫描执行报告

**环境/边界**：Windows，`.venv-ilipar-dw` Python 3.11.9；只用标准库逐行读原始/处理后 CSV 和枚举文件名，没有安装依赖、训练或重建数据。扫描开始前 `C:` 可用空间 `168,745,238,528 B`（`[System.IO.DriveInfo]::new('C').AvailableFreeSpace`）；`git check-ignore -v 07_window_provenance_validation/outputs/normal_windows.tsv` 命中根 `.gitignore:38 **/outputs/`。基准提交 `933c5db5faee9d3725a1eb00e235bcbe59dab38f`，第 07 轮分支未提交/推送。

逐源精确命令（从工作区根目录）：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\07_window_provenance_validation\provenance_stream.py' --source normal
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\07_window_provenance_validation\provenance_stream.py' --source dos
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\07_window_provenance_validation\provenance_stream.py' --source fuzzy
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\07_window_provenance_validation\provenance_stream.py' --source gear
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\07_window_provenance_validation\provenance_stream.py' --source rpm
```

`provenance_stream.py:22-31,59-79,172-193,361-436` 检查每源运行不超过 30 分钟、RSS 不超过 512 MiB、输出盘至少保留 500 MiB；Windows `GetProcessMemoryInfo` 记录峰值工作集。先正常、DoS 单源试跑，再依据实测约 47 秒/38 MB/峰值约 25 MB、零关键不一致，继续其余三源。数据文件 SHA-256、绝对路径、目录范围、实际耗时、内存、输出体积在各 `{source}_provenance_summary.json`；异常样本在 `{source}_anomalies.json`。摘要中 `elapsed_including_hash_seconds` 包含末尾输入/输出 SHA-256 计算。

| 来源 | 配对原始/处理后数据行 | 27 行完整窗口 | 含 T / 全 R | 末尾余行 | 耗时含哈希 | 峰值工作集 | TSV 字节 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | 988,872 / 988,872 | 36,624 | 0 / 36,624 | **24** | 11.23 s | 23.90 MiB | 8,028,581 |
| DoS | 3,665,771 / 3,665,771 | 135,769 | 40,207 / 95,562 | 8 | 36.25 s | 23.31 MiB | 30,366,876 |
| Fuzzy | 3,838,860 / 3,838,860 | 142,180 | 47,769 / 94,411 | 0 | 39.73 s | 23.38 MiB | 32,029,226 |
| Gear | 4,443,142 / 4,443,142 | 164,560 | 70,090 / 94,470 | 22 | 48.20 s | 23.48 MiB | 36,772,233 |
| RPM | 4,621,702 / 4,621,702 | 171,174 | 76,637 / 94,537 | 4 | 51.32 s | 23.75 MiB | 38,049,943 |

合计 **17,558,347 对数据行、650,307 个完整窗口、约 186.72 秒、145,246,859 B TSV**。五源均 `status=passed`：原始/处理后标签及九个特征逐行不一致均为 0；按独立编号推定的 PNG 缺失 0；每源冻结的 100 张图片均找到候选窗口；无不可解析、倒退或重复时间戳（五份 `*_provenance_summary.json:counts/critical_findings`）。这些是**运行证实的行/数量/路径核对**，不是逐像素图像来源证明。

**历史审计勘误。** `04_data_split_audit/DATA_SPLIT_AUDIT.md:43` 将正常源余行写成 0；实际 `988872−36624×27=24`，本轮 `normal_provenance_summary.json:counts.remainder_rows=24`。既有完整窗口数与图像数 36,624 不变；旧报告作为历史证据保留，未覆盖。

**第一次 DoS 安全停止。** 初版审计工具在原始 `LiPar-main/OriginalDataset/DoS_Attack_dataset.csv:37`（实际一行 `timestamp,05f0,2,01,00,R`，仅 6 列）处按固定 12 列假设停止。`dos_attempt1_summary.json`、`dos_attempt1_anomalies.json` 与 Git 排除目录中的 `outputs/dos_attempt1_*` 保留该失败记录。处理后 `LiPar-main/DataProcessing/PreprocessedData/DoS_dataset.csv:38` 为 `1520,1,0,0,0,0,0,0,0,R`；按 `data_process.py:9,16-26` 的缺尾列填充值规则修正**独立审计脚本**后重新试跑，整源 31,188 条短行均核对通过。正常源在修订前扫描，因其无短行，结果不受此修订影响。没有修改历史处理脚本或 CSV。

| 来源 | 短行按旧预处理规则补齐 | 大于 1 秒的时间间隔 | 不可解析/倒退时间戳 | 伪表头 |
| --- | ---: | ---: | ---: | ---: |
| normal | 0 | 0 | 0 / 0 | 1（物理行 1） |
| DoS | 31,188 | 1（22.36 s） | 0 / 0 | 0 |
| Fuzzy | 87,836 | 1（2,539.48 s） | 0 / 0 | 0 |
| Gear | 40,165 | 1（5,588.13 s） | 0 / 0 | 0 |
| RPM | 41,476 | 1（7,744.93 s） | 0 / 0 | 0 |

时间间隔的原始行号与精确秒数见对应 `*_anomalies.json:anomalies.gap_gt_1s.first_examples`。小型异常 JSON 已去除原始 CAN 字段片段；完整首批异常细节保存在 Git 排除的 `outputs/{source}_anomalies_detailed.json`，未删除。大 gap 是**时间结构**，不自动当成坏记录或独立会话证明。正常源第 1 行伪表头由 `OriginalDataset/normal.csv:1` 与 `data_process_normal.py:8` 直接证实，审计显式保留。

| 来源 | 大型窗口 TSV SHA-256（Git 排除） |
| --- | --- |
| normal | `8cec10efb30f06e3a8eb1147559e5d58fafea786a461395b7ea4307f847b66cb` |
| DoS | `b8c2e22eb9e2dc04cb8523195faf3cc8bff1dcd0059a7b5d25697d6b6c1f3a54` |
| Fuzzy | `a08638992742938daf3a25a7e591b113c350627669c14b00b6ac51b36afa6f49` |
| Gear | `31f546efe1889bcb0c8ff057d9d3807f940e0604cde493dab4660cc9ad36990f` |
| RPM | `573347c7198b41af3d3b3b6eca1b1a1318b2dfab1938f051eb1f2f706b8cd51e` |

## Unresolved Questions

- 旧图像使用的确切分位转换器及 sklearn 版本仍未恢复，不能由目录/标签一致性推断全部像素逐张相同。
- 四次大时间 gap 是否代表独立采集会话、日志拼接或其他操作，缺元数据证明。
