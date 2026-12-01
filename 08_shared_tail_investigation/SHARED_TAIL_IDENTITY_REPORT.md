# 08 四攻击来源共同尾段逐行同一性

基准提交 `499c2fec0fb2b818d488e5a63f7a53275cdf90f6`；第 08 轮仅本地分支 `audit/08-shared-tail-investigation`。输入为第 07 轮 `07_window_provenance_validation/{dos,fuzzy,gear,rpm}_provenance_summary.json` 中记录并带完整 SHA-256 的原始及处理后 CSV。历史文件只读。命令：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\08_shared_tail_investigation\tail_identity_probe.py'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\08_shared_tail_investigation\tail_label_summary.py'
```

`tail_identity_probe.py:17-27,94-190` 从每个原始 CSV 的第 07 轮大时间间隔**物理行（含该行）**读取至 EOF；处理后 CSV 有一行表头，起点物理行相应 `+1`。脚本从文件开头流式读取并核对**整个文件** SHA-256 与第 07 轮相同，然后计算尾段原始字节 SHA-256，以及将 CSV 逐行解析为字段字符串数组、用紧凑 JSON+LF 序列化后的字段序列 SHA-256。四路仅保留当前行，逐行按原始字节和解析字段与 DoS 参照比较；类别字段分别检验时间戳、CAN ID、DLC、数据字节、标签（处理后无时间戳/DLC）。结果 `tail_identity_results.json`，首个差异详情（本轮空文件）在 Git 排除的 `outputs/tail_first_differences.jsonl`。

| 来源 | 原始起始物理行 | 处理后起始物理行 | 至 EOF 行数 | 原始尾段字节数 | 处理后尾段字节数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DoS | 2,774,704 | 2,774,705 | 891,068 | 46,162,376 | 24,707,524 |
| Fuzzy | 2,947,793 | 2,947,794 | 891,068 | 46,162,376 | 24,707,524 |
| Gear | 3,552,075 | 3,552,076 | 891,068 | 46,162,376 | 24,707,524 |
| RPM | 3,730,635 | 3,730,636 | 891,068 | 46,162,376 | 24,707,524 |

**逐行运行证实**：原始尾段四份字节 SHA-256 均为 `262ef366bb19f322fa1fa415e5360d5b33cf242462841b1f2ad1faf464541fec`，处理后尾段四份均为 `7b761a2ac2cce23dfaf57085d95471d249c2b211b138530e2c2fc1648bcf828e`。原始 CSV 字段序列 SHA 均为 `7225fcee4d42025848b03bf6a046c49f6c7750fd9db07c69b5ed415027820b51`，处理后均为 `034f49429f872f4d346e76cdd7f508d8ab4ffc914d923cc8cf117fbebeb7dc17`。DoS 对另外三源的原始和处理后尾段各比较 **891,068 行，字节差异 0、解析字段差异 0、首个不同位置不存在**；首/中/末相对行 `1、445534、891068` 的时间戳/CAN ID/DLC/数据字节/标签或处理后对应字段均相等。详见 `tail_identity_results.json:phases[].sources/comparisons_to_dos`。这比“长度或末时间戳相同”强：**四份确为同一字节序列的四个副本**。

`tail_label_results.json` 进一步用 DoS 共同尾段核对原始与处理后 Label：各 **891,068 行均为 R**，首时间戳 `1478200727.419470`、末时间戳 `1478201209.058944`。由于四份原始和处理后尾段分别逐行字节相同，这一标签结论适用于四份副本；没有声称它们的采集会话元数据相同。历史窗口定义与正常/攻击标签规则见 `LiPar-main/DataProcessing/img_generator_seq.py:40-63`。

原始尾段的字段数并不恒定：每源有 **881,448 行 12 字段、9,620 行 6 字段**（`tail_identity_results.json:phases[raw].sources[*].csv_field_count_histogram`），例如 DoS 原始物理行 `2,774,720` 为 `1478200727.426420,05f0,2,01,00,R`。`tail_label_summary.py:17-43` 现逐行从末字段读取标签，严格检查字段数和标签值；重跑该脚本已验证与已有 `tail_label_results.json` 完全一致，未覆盖结果文件。短 DLC 报文不会被默认为 R。

## 证据边界

- **已验证逐行相同**：四份原始尾段及四份处理后尾段，包括解析字段、标签和字节；整个输入文件 SHA 与第 07 轮摘要匹配。
- **仅相同并不足以证明**：四份文件为何包含该序列、何时如何拼接、是否为独立会话，现有源码及 CSV 无采集元数据。
- **尚未由本项证明**：四份 PNG 的像素是否相同、这种重复对模型误报的因果贡献；见 [CROSS_SOURCE_PIXEL_ENCODING_REPORT.md](CROSS_SOURCE_PIXEL_ENCODING_REPORT.md)。

## Unresolved Questions

- 四份攻击记录为何共享尾段、是否出自相同文件拼接流程，缺历史数据制作记录。
