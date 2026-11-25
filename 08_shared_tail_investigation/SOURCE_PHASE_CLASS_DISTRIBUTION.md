# 08 来源 × 描述性时间阶段 × 窗口标签

本报告只重读第 07 轮已生成并经 SHA-256 核对的 `07_window_provenance_validation/outputs/{dos,fuzzy,gear,rpm}_windows.tsv`，没有重建 CSV/PNG。脚本 `phase_class_distribution.py:24-96` 以每源唯一 `>1 s` 时间间隔的**起始原始物理行**为描述性边界：窗口全部在此前为“前段”，全部在此行及其后为“后段”，跨越边界单列。**时间间隔不是经元数据确认的独立采集会话。**

命令：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\08_shared_tail_investigation\phase_class_distribution.py'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\08_shared_tail_investigation\cross_split_overlap_probe.py'
```

| 来源 | 前段完整窗口：含 T / 全 R | 跨边界完整窗口：含 T / 全 R | 后段完整窗口：含 T / 全 R | 末尾不完整报文 |
| --- | --- | --- | --- | ---: |
| DoS | 40,207 / 62,559（共 102,766） | 0 / 1 | 0 / 33,002 | 8 |
| Fuzzy | 47,769 / 61,408（共 109,177） | 0 / 1 | 0 / 33,002 | 0 |
| Gear | 70,090 / 61,468（共 131,558） | 0 / 1 | 0 / 33,001 | 22 |
| RPM | 76,637 / 61,534（共 138,171） | 0 / 1 | 0 / 33,002 | 4 |

表格来自 `phase_class_results.json:sources[].phases/trailing_incomplete_rows`，与第 07 轮每源总窗口数核对。四份文件从间隔起始行到 EOF 均有 **891,068 条完全相同的原始报文**，其中全部 Label 为 R（`tail_identity_results.json`、`tail_label_results.json`）。四份尾段共出现 **3,564,272 次**源内记录观察；按对应尾段位置，额外 **2,673,204 次**是相同序列的另外三份副本。此为**跨文件重复观察数**，不意味着尾段内部每条内容在统计意义上各不相同。

边界行相对各自 27 行窗口的 0 基偏移为 DoS `21`、Fuzzy `13`、Gear `8`、RPM `17`（`phase_class_results.json`）。因此共同报文序列在四源中的**图像窗口分组不同**；按相同 PNG 编号或窗口号做跨源一一比较会错位。四源后段攻击窗口均为 0，说明“用整个共同尾段作为独立五类测试集”会令四个攻击类别缺席，不能维持历史闭集五类任务。

## 同一原始报文在辅助正常窗口目录的跨集合候选归属

`cross_split_overlap_probe.py:29-135` 将四份 TSV 中与共同尾段相交的窗口转换为尾段相对行区间，再按区间边界扫过全部 891,068 个对应报文位置；无需把四份 PNG 读入内存。这些窗口的 `image_group=source_normal`，候选路径为 `data_sequential_img/0_train/0_i`、`0_val/0_i`、`0_test/0_i`（第 07 轮四源 `outputs/*_windows.tsv:candidate_png`），**不是主五分类 `train/0`、`val/0`、`test/0`**。`cross_split_overlap_results.json` 记录的是辅助目录的候选归属：

| 情况 | 对应原始报文位置数 |
| --- | ---: |
| 四源候选窗口均在同一个 train/val/test 集合 | 878,610 |
| 同一报文在某源 train、另一源 val | **9,323** |
| 同一报文在某源 val、另一源 test | **3,113** |
| 同一报文在某源 train、另一源 test | **0** |
| 四源中出现多种集合归属（前两种合计） | **12,436** |
| 至少一源落在尾端不完整窗口、无 PNG | 22 |

**运行证实**：按第 07 轮候选图像窗口编号，重复原始报文在辅助 `0_i` 目录确有跨来源、跨集合归属；直接跨辅助 train/test 的同一报文位置本轮未发现。`cross_split_overlap_results.json:split_patterns/pairwise_split_patterns` 给出组合。上述不是历史主五分类训练/测试重复报文的证明，也不是四张 PNG 字节相同的证明；图像窗口偏移与像素编码不同，见 [CROSS_SOURCE_PIXEL_ENCODING_REPORT.md](CROSS_SOURCE_PIXEL_ENCODING_REPORT.md)。未来纳入 `0_i` 时需要跨文件分组；当前主五分类的独立性仍须另行审计。

## Unresolved Questions

- 大间隔是否真正对应新采集会话或文件拼接点，没有历史采集元数据；阶段只作描述。
- 共同尾段以外的四个攻击前段是否还存在其他跨来源重复流量，本轮没有全文件两两比对。
