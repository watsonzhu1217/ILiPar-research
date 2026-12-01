# Full 模式合成集成测试

命令：`.\.venv-ilipar-dw\Scripts\python.exe -B data/15_full_build_integrity_gate/run_tests.py`。[`test_full_integration.py`](test_full_integration.py) 在 `TemporaryDirectory()` 内生成五份模拟 CSV、相应 TSV/摘要和仅供测试的微型配置。边界窗口 110/320、每侧 100 窗及 7 秒规则产生 train/val/test 和全部 15 格；仅 mock 正式数据规模保护用的 `preflight()` 返回值及路径常量，不 mock `run()`、完整集合验证、逐图验证或完成标记核心逻辑。

成功路径实际调用 `run('full','success')`，在临时目录写出 139 张合成 PNG、139 条 manifest，经独立原始 CSV 扫描、逐图验证和 15 格核对后写 `COMPLETE.json`，移除 `INCOMPLETE`，没有 `BOUNDED_COMPLETE.json`。中断路径实际调用 `run('full','fault',inject_after=1)`：保留 1 张临时 PNG、1 条 manifest、`INCOMPLETE` 与 `failure.json`，没有完成标记；bounded 恢复程序拒绝 full。另一次模拟独立验证返回失败，构建器没有生成 `COMPLETE`。

保留第 14 轮 17 项测试，新增 15 项集成及拒收测试；实际 unittest 结果 **32 项运行、32 项通过、0 失败、0 错误、0 跳过**（[`unit_test_results.json`](unit_test_results.json)）。全部合成文件随临时目录自动清理；本轮没有在真实 `outputs/` 生成 PNG，没有运行真实 full。
