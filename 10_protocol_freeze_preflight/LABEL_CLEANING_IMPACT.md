# 标签、DLC 与窗口锚点核算

运行 `& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\10_protocol_freeze_preflight\label_quality_scan.py'`；脚本只读 `LiPar-main/OriginalDataset/{normal.csv,DoS_Attack_dataset.csv,Fuzzy_Attack_dataset.csv,Spoofing_the_drive_gear_dataset.csv,Spoofing_the_RPM_gauge_dataset.csv}`，依原始物理行每 27 行固定成窗，不删除行再拼接。结果 `label_quality_results.json`；与第 07 轮五份 `*_provenance_summary.json:counts.raw_rows` 核对一致。

| 来源 | 显式 R | 显式 T | 缺失/其他标签 | DLC/载荷异常 | 需隔离完整窗 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 独立正常 | 不适用；按来源赋 R 988,872 行 | 0 | 原文件无标签列 | 1 行伪表头；60,736 行 DLC<8、其余固定槽为空；槽外非零仅伪表头 | **1** |
| DoS | 3,078,250 | 587,521 | 0 | 0 | 0 |
| Fuzzy | 3,347,013 | 491,847 | 0 | 0 | 0 |
| Gear | 3,845,890 | 597,252 | 0 | 0 | 0 |
| RPM | 3,966,805 | 654,897 | 0 | 0 | 0 |

攻击原始 CSV 采用 `[timestamp,CAN_ID,DLC,实际 DLC 个数据字节,Label]`；短行可由合法小 DLC 解释，不能仅凭不足 12 字段判为缺陷。`label_quality_scan.py` 逐行核对 `字段数-4 == DLC`，原始末字段必须显式 R/T，不默补 R；本轮四源均通过。正常 `normal.csv` 是 `[行索引,timestamp,CAN_ID,DLC,8 个固定数据槽]`，DLC 外空槽不是有效载荷；其 R 来源于文件类别赋值，而非原始显式标签。首行 `,0,1,...,10` 是伪表头，保留其原始身份与异常码，旧 27 行锚点的第 1 窗隔离。对应历史清洗行为见 `LiPar-main/DataProcessing/data_process.py:8-29`、`data_process_normal.py:8-25`；第 07 轮 `normal_anomalies.json` 同样记录首行伪表头。

按第 09 轮暂定各侧 20 窗隔离，**清洗后候选**五类为：

| 集合 | Normal | DoS | Fuzzy | Gear | RPM |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | **165,471** | 25,368 | 32,627 | 42,054 | 45,354 |
| val | 58,590 | 7,798 | 7,114 | 14,157 | 15,800 |
| test | 59,350 | 7,003 | 7,988 | 13,799 | 15,422 |

仅比第 09 轮减少 train Normal 1 窗。对 10/50/100 窗隔离的清洗后逐源、逐集合各类数字见 `label_quality_results.json:sources.*.clean_by_guard`。若正式方案改变时间边界或改用时间秒数/攻击片段分组，必须重新计算数量。本轮未清洗 CSV，未创建新图。

**确定性规则建议**：保留原始物理行号和 27 行锚点；伪表头污染窗与未来任何缺失标签、非法 DLC、载荷不足或 DLC 外非空非零窗进入隔离池，不将异常报文与后续原本不相邻报文重新拼窗。正常固定空槽用掩码表示无效字节；若使用九特征输入，可填零但必须保留 DLC/掩码元数据，不能把填充值解释成观测值。若未来选择剔除伪表头后重新锚定全正常源，属于另一个协议，36,624 个旧窗及全部编号会变化，须重新审核。

## 未解决

- 显式 R/T 的语义正确性无法仅靠字段完整性证明；独立正常源的 R 是来源标注。
- 旧 `data_process.py` 可为缺失 Label 填 R；本轮直接核对原始末字段，未发现四攻击源缺失标签，但未来输入文件必须沿用严格规则。
