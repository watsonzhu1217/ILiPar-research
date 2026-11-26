# split、标签与原始行身份完整性

生成前 `dataset_builder.py plan` 重读第 07 轮五份窗口 TSV，并按 `frozen_protocol_v1.json` 的边界、时间和质量规则重算所有来源的 train/val/test/embargo/quality_reject 数量；每源结果必须与第 10 轮冻结 `expected_counts` 完全一致，才输出抽样清单。清单按来源、split、类别的全局窗口号等距确定，Normal/train 固定含正常源窗口 2（合法短 DLC）；每个 split×类别格 ≤100。抽样 SHA `31b76c9dcb43e9350e5e73b9d2748678fdde1564ad91d261865e6e5a107c6fb5` 在 `pilot_selection.json`/`pilot_results.json`。

生成后 `verify_pilot.py` 逐图比较清单与 manifest 的来源、原始全局窗口号、27 行连续原始物理行、原始文件 SHA、类别、split、T/R 计数和有效字节 mask；再独立计算时间边界归属，确认没有 embargo、伪表头污染窗或 shared-tail 窗进入 B。`split_label_integrity_results.json` 证明 **189/189** 全部通过，15 个 split×类别格分别为 Normal 15 或各攻击类 12。每源原始 CSV 全文件 SHA 在构建与独立复核时均匹配冻结配置；相关路径和哈希见 `pilot_results.json:input_sha256`。

这一结论只覆盖冻结的 **189 张试运行 PNG**。第 10 轮精确原始字节扫描的阴性结果不等于采集会话独立；本试运行也不证明正式全量构建后的每张 PNG 自动正确。全量实施时须重新执行逐文件 SHA、逐窗守恒、split/标签核验和抽样像素重建。
