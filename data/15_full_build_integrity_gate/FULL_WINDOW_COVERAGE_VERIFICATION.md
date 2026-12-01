# 完整窗口集合门槛

基准：`d329c873cc6526ad76e359fe9edca732bd4af053`。本轮仅在本目录复制第 14 轮验证器并增加 `iter_expected_full_windows()`、`verify_full_coverage()`、严格 JSONL 解析（[`independent_verify.py`](independent_verify.py)）。预期集合从冻结配置与五份原始 CSV 的物理 27 行窗口生成，不用 TSV 决定窗口是否应出现，也不调用构建器的 `parse()` 或 `builder_split()`。full 验证先核对配置与五份原始 CSV SHA，再逐来源顺序扫描 eligible 窗口；normal 第一窗拒收，共同尾段不进入预期流。排除窗口只读时间戳和标签；入集窗口仍做完整独立解析。

预期流与严格 JSONL manifest 以 `zip_longest` 流式一对一比较协议版本、来源、窗口、身份、原始行区间、split、class、原始路径和 SHA；空行与非法 JSON 直接失败。完成后逐来源比较 train/val/test/embargo/quality_reject 的冻结 `expected_counts`，再比较全局 `expected_total_counts`。原有逐图 DLC、掩码、R/T、时间戳、PNG SHA、pixel SHA、解码像素与 PNG 数量检查保留在 `verify_run()`。bounded 仍走抽样子集验证，不要求覆盖 509,835 窗口。

在临时五来源合成集上，真实 full 路径的预期 139、manifest 139、完全匹配 139，缺失、重复、额外、身份替换、顺序错误均为 0；15 格和来源级计数通过（[`unit_test_results.json`](unit_test_results.json) `synthetic_full_coverage`）。删除、重复、调序、替换、额外、提前结束、空行、非法 JSON、来源级错误、全局错误的测试均拒收。实际 509,835 窗口的集合验证**尚未运行**，不能将合成结果称作真实全量覆盖证明。
