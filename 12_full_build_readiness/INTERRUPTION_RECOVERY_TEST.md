# 合成中断、受控故障与安全恢复

**先于真实试构建的合成测试**：`test_readiness.py:test_synthetic_interruption_leaves_incomplete` 在系统临时目录写一张合成 PNG 后注入异常，确认 `INCOMPLETE` 保留、无 `COMPLETE.json`/`BOUNDED_COMPLETE.json`；`test_completion_marker_only_after_explicit_call` 确认有界完成标记只在显式调用后出现，且永远不是正式全量 `COMPLETE`。两项以及其他 8 项单元测试均通过（`unit_test_results.json`）。

**受控真实中断**：命令 `& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\12_full_build_readiness\stream_build.py' --mode bounded --run-id fault_30 --inject-failure-after 30` 故意以 `RuntimeError('CONTROLLED_FAULT_INJECTION')` 结束。只影响第 12 轮新目录；`outputs/fault_30/` 有 **30 PNG、30 条 manifest**、`failure.json` 与 `INCOMPLETE`，没有任何完成标记（`readiness_summary.json:runs.fault_30`）。这些文件明确不可训练，原始 CSV/旧 PNG/权重未被触碰。安全回滚方式是保留该目录作为证据，另用新 run ID 重建；无需删除或拼接部分产物。

**未预期的统计收尾故障与实际恢复**：`bounded_450` 的 450 张生成和独立验证完成后，Windows `GetProcessMemoryInfo` 首次调用因句柄声明错误失败。构建器保持 `INCOMPLETE`、写 `failure.json`，**没有误发完成标记**。修正句柄类型后，运行 `& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\12_full_build_readiness\recover_bounded.py' bounded_450`；它只读重新核对现有 **450/450 PNG、manifest、原始 CSV、窗口 TSV、配置、标签和 split**，数量完全匹配才写 `verification.json` 与 `BOUNDED_COMPLETE.json` 并移除 `INCOMPLETE`。原 `failure.json` 保留，便于解释状态转换。恢复复核进程峰值工作集 **25,747,456 B**（`outputs/bounded_450/verification.json`）。恢复**没有重新生成这 450 张 PNG**。

正式全量模式仅在 509,835 张、各类精确计数及逐图独立验证均通过后才允许 `COMPLETE.json`；有界成功只得到 `BOUNDED_COMPLETE.json`，不能被误认为正式数据集。目录存在即拒绝覆盖；如发生新的未知异常，原目录停留待核验，禁止静默续写或更改冻结规则。
