# 共同尾段之外的重复范围

**已证实**：四攻击源末端各 891,068 行原始及处理后 CSV 逐行字节相同；原始尾段 SHA-256 为 `262ef366bb19f322fa1fa415e5360d5b33cf242462841b1f2ad1faf464541fec`（`08_shared_tail_investigation/tail_identity_results.json`，`tail_identity_probe.py:94-190`）。同一相对行号采用 `DATA_UNIVERSE_AND_GROUPS.md` 的 shared-tail 组键。按旧候选图像映射，四源辅助 `0_i` 窗口有 9,323 个相同报文位置跨辅助 train/val、3,113 个跨辅助 val/test；这**不是**主五分类训练/测试重复计数（`08_shared_tail_investigation/SOURCE_PHASE_CLASS_DISTRIBUTION.md`）。

**有界前段筛查**：`duplicate_scope_probe.py` 对每份攻击原始 CSV 在文件字节比例 0 与 0.2 处各取 4,096 行，确认样本字节区间严格早于已证实尾段；每区间对每个起点计算 128 连续行原始字节块 SHA-256，交集候选再逐字节核对。命令：`& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\09_protocol_feasibility\duplicate_scope_probe.py'`。`duplicate_scope_results.json:regions/pairs` 记录八个取样区间、**第 07 轮已核对的文件 SHA（本轮未重算全文件 SHA）**、起止字节、每源 3,969 个块哈希及六个文件对结果；**所抽区间内六对均无精确相同的 128 行块**。总读取量为 8×4,096 行，未进行全前段扫描。

这个阴性结果**不能证明前段没有其他共享序列**：未抽到的时间区间、短于 128 行、字段重新格式化或不同采集文件中时间戳改写的重复均未排除。正式冻结 B 协议前，需另行批准覆盖所有攻击前段的流式分块指纹、跨文件候选精确比对，并将命中原始行组整体分到同一集合或剔除。不能用旧 PNG 哈希替代原始流检查；旧图像对同一原报文的编码可能不同（`08_shared_tail_investigation/CROSS_SOURCE_PIXEL_ENCODING_REPORT.md`）。

## Unresolved Questions

- 是否存在前段跨文件长序列重复及其完整边界。
- 重复检测是否需同时容纳时间戳格式变更；若需要，须预注册规范化字段规则再扫描。
