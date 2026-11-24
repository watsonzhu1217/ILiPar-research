# DATA_AUDIT_SUMMARY

## 本轮最重要的发现

1. **窗口不重叠。** `LiPar-main/DataProcessing/img_generator_seq.py:40-63` 每 27 条 CSV 行生成一张 9×9×3 图，随后清空缓冲；所以该脚本的窗口长度和步长都是 27。不能把旧结果直接描述为“重叠滑窗泄漏”。
2. **划分是按编号先后，不是随机。** `split_trainset.py:33-47` 将每类尾部约 30% 移到 val，`split_testset.py:35-53` 再将 val 尾部三分之一移到 test；没有随机种子或边界隔离。`os.listdir()` 的顺序不会决定哪张图入集，只用于枚举类目录和计数。主五类 15 个目录的连续编号与 Table II 的五组数完全一致；核查命令及全表见 `DATA_SPLIT_AUDIT.md`。
3. **预处理使用了验证/测试数据分布。** `img_generator_seq.py:18-20` 先对整份处理后 CSV 执行 `QuantileTransformer.fit_transform`，之后才按 `split_trainset.py:33-47`、`split_testset.py:35-53` 移动图像。这是代码可确认的评估污染；与跨集合复制同一报文是两种不同的问题。
4. **边界紧邻但真实时间差未知。** 主类 0 的 `train/0/25637.png` 和 `val/0/25638.png` 在该生成规则下对应连续的两个 27 行块；`val/0/32962.png` 与 `test/0/32963.png` 同理。原始时间戳未进入图像（`data_process_normal.py:8`），所以不能给出秒级时间差。攻击类编号之间还可能夹有源内全正常窗口（`img_generator_seq.py:55-60`）。
5. **抽样未见重复，不等于全量没有。** 独立脚本 `04_data_split_audit/data_audit_probe.py:22-104` 对 15 个主目录共 930 张图计算文件 SHA256 和 RGB 像素 SHA256：任何重复组、跨集合与跨类别重复组均为 0，均为原生 RGB 9×9。尚未全量扫描 271327 张主图，更没有逐张重建与原始 CAN 行号的准确映射。
6. **正常原始文件的首行被当成数据。** `OriginalDataset/normal.csv:1` 是 `,0,1,2,3,4,5,6,7,8,9,10`；`data_process_normal.py:8` 用 `header=None`，处理后 `PreprocessedData/normal_dataset.csv:2` 出现 `1,3,4,5.0,...,10.0,R`。这至少是处理后 CSV 的一条伪报文；现有首张 PNG 是否包含它尚待像素重建证实。

**建议：不要把当前历史划分作为正式消融/期刊主结果的唯一依据。** 保留历史精度作旧协议对照；下一步先做窗口级来源与时间清单，再以时间顺序＋边界隔离＋训练集专属归一化重建新数据。当前五份原始 CSV 每类仅有一份可见文件，整文件留出无法保证五类都出现在训练与测试中；如取得独立会话/场景元数据，再考虑更强的会话或场景独立测试。方案见 `LEAKAGE_SAFE_SPLIT_PLAN.md`，证据细节见 `DATA_SPLIT_AUDIT.md`、`DATA_PROVENANCE_MAP.md`。

## 当前状态

本轮没有重建数据、修改模型或开始训练。需要大规模读取的全量哈希与原始行/时间戳映射已列为待确认工作；尚不能断言已经发生跨集合重复样本或共享原始报文。等待确认后再执行重建或后续实验。

## Unresolved Questions

现有 PNG 是否逐张对应当前源码和 CSV？全量重复与跨类像素冲突数量？攻击图的精确原始行区间与时差？是否有同类独立采集会话？这些问题分别需生成记录、全量哈希、流式标签/时间戳清单及外部会话元数据，见 `DATA_SPLIT_AUDIT.md` 的同名章节。
