# 07 原始窗口标签与图像候选来源核验

## 源码规则与完整文件核对

**源码证实**：`LiPar-main/DataProcessing/img_generator_seq.py:40-63` 连续 27 条处理后记录组成一张 9×9×3 图，任一 `Label == 'T'` 即写入当前攻击类目录，否则写入来源内正常目录 `0_i`，两个输出计数器独立递增；独立正常 CSV 则由 `data_process_normal.py:21-25` 加入 `R`。攻击 CSV 的缺值填充、`R` 字节替换与十六进制转十进制见 `data_process.py:16-41`。

**完整扫描运行证实**：`provenance_stream.py:139-169,225-355` 将五份原始 CSV 与五份处理后 CSV 逐行配对，核对九个字段与标签，恢复 650,307 个完整窗口。五源的 `feature_mismatch_rows=0`、`label_mismatch_rows=0`、`missing_png=0`；原始数据行、窗口数与攻击/正常分组数量见 [PROVENANCE_EXECUTION_REPORT.md](PROVENANCE_EXECUTION_REPORT.md) 表及五份 `{source}_provenance_summary.json`。四攻击源短行按历史 `fillna` 规则补齐，并保留短行计数；正常源伪表头行单独标记且仍纳入旧规则的首窗口（`normal_anomalies.json`，`OriginalDataset/normal.csv:1`）。完整核对强化了“这些处理后 CSV 与原始文件按行对应”的证据，但仍不等于历史图像像素逐张复现。

**500 张冻结测试图的候选窗口标签**：`analyze_normal_context.py:66-140` 按第 06 轮 `sample_manifest.json` 中的**现有数字文件名**，在五个源 TSV 里各找到 100 个唯一候选窗口；`normal_context_summary.json` 显示全部 **500/500 为 `T_count=0, R_count=27`**，候选路径存在，完整映射及起止行号在 Git 排除的 `outputs/sample_provenance_map.jsonl`，其 SHA-256 为 `b6c90140254d3de17155554119c116c10f55c69147867194f94a1886467fa3a9`。例如：

| 图片相对路径的末段 | 候选源内全局窗口 | 原始物理行 | T/R | 最近 T 窗口 |
| --- | ---: | ---: | --- | ---: |
| `test/0/32963.png` | normal `32963` | 889975–890001 | 0/27 | 此源无 T |
| `0_test/0_1/86007.png` | DoS `126214` | 3407752–3407778 | 0/27 | 99100 |
| `0_test/0_2/84971.png` | Fuzzy `132740` | 3583954–3583980 | 0/27 | 108527 |
| `0_test/0_3/85024.png` | Gear `155114` | 4188052–4188078 | 0/27 | 130699 |
| `0_test/0_4/85085.png` | RPM `161722` | 4366468–4366494 | 0/27 | 137434 |

这些是**行级标签与编号规则支持的候选图像映射**；攻击目录 PNG 编号并非全局窗口号，原因是两个独立计数器（`img_generator_seq.py:55-63`）。没有将候选映射宣称为已经逐像素证明。

## 有界像素一致性抽样

命令：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\07_window_provenance_validation\pixel_consistency_probe.py'
```

`pixel_consistency_probe.py:17-23,52-132` 预设每源冻结清单的 0 基位置 `0,11,22,33,44,55,66,77,88,99`，共 **50 张**，只读现有 PNG 与此前扫描时留在 `outputs/{source}_sample_numeric.jsonl` 的候选 27×9 数值。对每个特征排序 270 个处理后数值与对应 PNG 通道像素，检查“数值增大时像素不下降”和“相同数值映射相同像素”。每源 2,430 个数值—像素配对，五源合计 **12,150 对**，各源 `order_violations=0`、`equal_value_pixel_conflicts=0`（`pixel_consistency_summary.json`）；50 张文件的 SHA-256 在该 JSON 及 Git 排除的 `outputs/pixel_consistency_details.jsonl`。这是**逐样本必要一致性验证**，支持候选排序与特征位置；不是每张图与原始行的唯一性证明。

**限制**：旧 `QuantileTransformer().fit_transform` 在各完整来源 CSV 上执行（`img_generator_seq.py:15-23`），本环境未安装 sklearn/pandas，也没有历史 scaler 对象或确切版本；仅凭有界数值无法精确重算旧像素。不同窗口偶然符合单调关系仍有可能；因此不宣称“已逐像素验证 500 张”或“全图来源已证实”。对攻击上下文是否改变正常报文分布，也不能只靠 T/R 标签作因果判断。

## Unresolved Questions

- 生成现有 PNG 时的完整输入路径、依赖版本、量化边界和 scaler 状态，尚无历史运行记录。
- 50 张必要一致性检验的阴性结果不能排除剩余图像错配或跨文件重复；若后续需要“逐像素来源证明”，需另获批设计可重建的归一化器/精确数值方案。
