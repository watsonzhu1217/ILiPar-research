# 第 15 轮最终门槛结论

**CONDITIONAL GO：** 合成 full 成功、中断和验证失败路径及完整窗口流的拒收测试均通过；32/32 测试通过。新代码只位于本目录，冻结配置及第 12–14 轮源码未变。正式全量构建仍未获授权，也未运行真实 509,835 图验证。证据见 [`FULL_WINDOW_COVERAGE_VERIFICATION.md`](FULL_WINDOW_COVERAGE_VERIFICATION.md)、[`FULL_MODE_INTEGRATION_TEST.md`](FULL_MODE_INTEGRATION_TEST.md)、[`RUN_METADATA_AND_OUTPUT_VOLUME.md`](RUN_METADATA_AND_OUTPUT_VOLUME.md) 与两个小型 JSON。

完整预期集合、来源级/全局计数、run_meta 版本以及当前输出卷检查均有代码和合成测试覆盖；未发现尚未解决的工程 P0 阻断。合成测试不能证明真实大规模执行的吞吐、空间、长时内存或结果。下一步只供 ChatGPT 独立审查本分支代码与测试证据；正式数据集构建须另行授权。full 中断仍须新 run_id，不存在自动恢复。
