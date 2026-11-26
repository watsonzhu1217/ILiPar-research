# 全来源重复扫描：预先资源预算与范围

基准 `6f17bfe835514ad7393f96e3083eaa4f1c796eda`。先由 `07_window_provenance_validation/*_provenance_summary.json` 和 `08_shared_tail_investigation/phase_class_results.json` 得到四攻击间隔前加独立正常源共 **13,994,075 行**；五份原始 CSV 合计约 **923 MB**，本轮实际待扫前段约 **739 MB**。2026-11-26 `shutil.disk_usage('.').free` 为 **169,709,375,488 B**。`full_duplicate_scan.py` 对全部前段分别构造长度 1、27、128 原始行的滑动指纹，固定记录格式 21 B/位置，预计磁盘索引 **881,610,660 B**；256 个分区顺序写，单分区载入排序并对哈希候选回原始 CSV 精确逐行复核。预计峰值内存低于 2 GiB，临时磁盘低于 2 GiB；耗时初估 5–30 分钟，以实际测量为准。脚本在开始前核验可用空间与索引大小，临时文件仅存放 `10_protocol_freeze_preflight/outputs/fingerprint_partitions/`，该目录由 `.gitignore:38` 排除。若性能或空间明显超预算，停止并保留可证明范围。

扫描范围：四攻击文件**大间隔前**和独立正常文件全部原始行；共同尾段已在 `08_shared_tail_investigation/tail_identity_results.json` 单独证实为同一组。比较原始字节包括时间戳、CAN ID、DLC、数据和标签；排除时间戳的内容相似性另作有限分析，不自动认定物理重复。长序列候选必须逐字节原始行复核。当前文档先记录预算，运行结果在下方补充。

## 实际执行与结论

命令：`& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\10_protocol_freeze_preflight\full_duplicate_scan.py'`。`full_duplicate_results.json` 记录每源行数、前段 SHA-256、耗时和结果。实际 **13,994,075 行**、**75.14 秒**；索引写入量按固定记录长为 **881,610,660 B**，分区处理完成后临时索引已由脚本清理，未产生大型 Git 文件。脚本对长度 1、27、128 的**所有可能起点**构建滚动指纹；三个长度的候选哈希组数均为 **0**，故无候选需要回读精确比对。相同原始字节序列必有相同确定性指纹，因此在上述完整覆盖范围内，**原始行及连续 27/128 行原始字节完全相同的重复数为 0**，包括四攻击前段互相、正常源对攻击前段及同源跨候选集合。长度 27/128 的 split 归属若有候选原计划按起始行核查，最终并无候选。此阴性结论不扩展到已排除的共同尾段；该段四份逐行同一已由第 08 轮证实。

`content_without_time_probe.py` 另在每源文件字节比例 0 与 0.2 处各取 4,096 行，去掉攻击行时间戳、正常源行索引与时间戳，并将十六进制/十进制 CAN ID、DLC 与有效数据字节统一成整数元组；正常源 R 在比较值上与显式 R 相同，但来源赋标签身份另行保留。对 27 条连续元组同样检查。命令：`& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\10_protocol_freeze_preflight\content_without_time_probe.py'`。`content_without_time_results.json` 显示**跨来源相同的单条去时间戳内容**（按来源计正常 514、DoS 440、Fuzzy 423、Gear 566、RPM 510 个不同内容组），抽样区间没有相同的连续 27 条内容元组。阴性结果仅覆盖抽样区间。**内容相同不等于同一次物理采集**。完整去时间戳 27/128 长序列扫描尚未执行，不能宣称该范围为零。

范围限制：**精确 CSV 原始字节无重复，不等于底层物理 CAN 流量、采集会话或规范化报文序列完全独立**。大间隔是描述性边界，不是已验证采集会话；原始字节阴性不能证明时间相近窗口独立或未被改写时间戳的流量没有重复。峰值进程 RAM 未单独采样，脚本的最大分区读入远低于 2 GiB，但该值是设计上界而非实测峰值。输入原始文件 SHA 基准见 `07_window_provenance_validation/*_provenance_summary.json`；本轮原始前段 SHA 在 `full_duplicate_results.json:source_stats`。
