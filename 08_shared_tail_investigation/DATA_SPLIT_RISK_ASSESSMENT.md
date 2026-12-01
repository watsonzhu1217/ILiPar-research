# 08 共同尾段对历史划分的风险评估

| 风险 | 已验证事实与代码依据 | 对后续实验的含义 |
| --- | --- | --- |
| **重复原始记录** | 四攻击源尾部各有完全相同的 891,068 行，原始 CSV 和处理后 CSV 均逐行字节一致（`tail_identity_results.json`；[SHARED_TAIL_IDENTITY_REPORT.md](SHARED_TAIL_IDENTITY_REPORT.md)）。 | 将四份文件当成四个独立正常来源会重复计算同一段流量；需要一个跨文件的共享组 ID。复制行为的历史原因未证实。 |
| **辅助正常窗口的跨集合归属** | 第 07 轮窗口 TSV 的 `image_group=source_normal`，共同尾段的候选路径位于 `data_sequential_img/0_train/0_i`、`0_val/0_i`、`0_test/0_i`；`cross_split_overlap_probe.py:29-135` 将它们映射为 train/val/test。共同尾段有 9,323 条对应报文跨辅助 train/val、3,113 条跨辅助 val/test、**0 条直接跨辅助 train/test**（`cross_split_overlap_results.json`）。 | 这些数字主要描述四份攻击来源的 `0_i` **辅助正常窗口**，不是历史主五分类 `train/0`、`val/0`、`test/0` 的重复报文计数；不能据此宣称历史五分类模型训练集与测试集已证实存在重复报文泄漏。若未来把 `0_i` 纳入正式正常类，必须以共享 raw-stream 组控制跨集合重复。 |
| **不同窗口与像素** | 间隔行模 27 偏移为 `21/13/8/17`（`phase_class_results.json`）；同一尾段 1,000 条抽样报文在四源候选 PNG 的九像素向量四方全等为 0（`cross_source_pixel_results.json`）。 | 相同报文不必产生相同 PNG。只做图片哈希去重会漏掉报文级重复，也不能直接按同名文件配对。像素差异来源尚不能唯一归因。 |
| **归一化统计交叉使用** | `LiPar-main/DataProcessing/img_generator_seq.py:15-23` 对每个完整来源文件分别 `QuantileTransformer().fit_transform()`，早于 `split_trainset.py:33-47`、`split_testset.py:35-53` 的 PNG 划分；四个处理后共同尾段数值相同，但候选历史 PNG 像素有差异。 | val/test 行参加各来源归一化统计估计；同一底层流量在不同来源文件中可有不同编码。具体误报贡献未有受控消融，不能据此宣称唯一原因。 |
| **时间阶段与标签耦合** | 四源大时间间隔后完整窗口全部全 R、含 T 为 0（`phase_class_results.json`）；共同尾段全部 891,068 行 Label R（`tail_label_results.json`）。 | 若直接以间隔后段作为正式五类测试，各攻击类别消失；需要在时间隔离下预先核对五类可用性。大间隔并非已证实会话边界。 |
| **历史图像溯源边界** | 第 07 轮全量字段/标签与编号目录吻合，50 张有界秩检查零违例（`07_window_provenance_validation/SOURCE_LABEL_VALIDATION.md`）；旧 scaler 对象与版本缺失。 | 第 08 轮的像素结论依赖候选窗口路径，尚非对全部 PNG 的精确逐像素重建证明。 |

因此，旧主五类 train/val/test 应继续作为**历史协议结果**保存；本轮辅助目录的跨集合数字不直接证明主五分类训练与测试存在报文重复。旧协议的全文件归一化拟合和来源分布仍需在新论文独立性主张前单独处理。第 06 轮对 `0_i` 的高误报与本轮的重复尾段/来源特异编码同时存在，但**不能推出单一因果链**：阶段背景、完整文件分位拟合、采集条件及模型表征均可能参与。`LiPar-main/new/DW_new/DWpredict_new.py:22-23`、`LiPar-main/new/ST_new/STprediction_new.py:28-29` 只证明了历史预测输入变换，未提供分离这些因素的实验。

## 本轮禁止跨越的边界

没有移动/删除旧图像，没有重拟合 scaler，没有训练或重建；没有根据第 06 轮准确率反向挑选新的数据划分。任何新数据协议必须在数据和来源分布核对后独立预注册，详见 [NEXT_PROTOCOL_RECOMMENDATION.md](NEXT_PROTOCOL_RECOMMENDATION.md)。

## Unresolved Questions

- 除共同尾段外是否还存在其他跨文件共享记录，尚未全文件两两验证。
- 像素差异与模型误报各因素的定量因果贡献，尚无控制变量实验。
