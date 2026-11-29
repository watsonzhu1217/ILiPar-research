# Round 25-A.1 — 启动竞态与失败状态审计

基线：`research/22-paper-claim-experiment-matrix`，`e8c085ee4b3af5b1995ed3a36d44dd49eb0b49ce`。本轮只使用合成任务、小模型和临时目录；正式训练授权仍为 false。

## P0 根因与修复

原实现的 `24_formal_training_engine/engine/matrix_manager.py::run_matrix()` 在 Popen 前未预留 task lock，`reconcile_attempt()` 先以 `lock_available()` 探测、后改写 attempt。因而 Manager 可在 Popen 与 Worker 获锁之间退出，重启后把仍在等待的 Worker 判为失效，同时旧 Worker随后又启动。

现实现的顺序为：Manager 持有 `ProcessLock(task.lock)` → `attempts.start()` 生成唯一 attempt_id → Popen 并传递该 ID → 原子更新 latest ledger 的 `pid` 和 `launch_committed=true` → 释放锁。`scripts/train_worker.py::main()` 在导入 `engine.worker` 与 Torch 前调用 `attempts.worker_lock()`；它有限等待同一把 OS 锁，获锁后检查 latest attempt_id、RUNNING、experiment_id、code SHA、proposal SHA、启动记录及非空 PID。检查失败会抛 `StaleAttemptError`，不进入模型初始化和 `record_failure()`。

`reconcile_attempt()` 现在持有 task lock 完成检查与状态转移。锁仍被 Worker 持有时，它拒绝把 attempt 判为 FAILED。`recover_stale_running()` 的 formal attempt 路径也在持锁下调用同一协调逻辑。Manager 崩溃在 PID 发布前时，即使没有新 Manager 介入，Worker 因 `launch_committed=false` 也不能执行；PID 发布后崩溃时，已授权的 Worker 可以继续，但重启 Manager 无法取得其 task lock，因此不会启动第二个 Worker。后一情形需要在 Worker 结束后再次启动 Manager，当前没有自动附着到孤儿 Worker 的机制。

Windows 虚拟环境重定向器下，子进程中的 `os.getpid()` 与父进程 `Popen.pid` 在本轮真实进程测试中不同。因此 PID 仅作启动记录，不能作为唯一身份判据；attempt_id、原子 ledger 和 OS 锁共同提供保护。见 `tests/test_round25a1.py` 的 A–F 测试及 `reports/round25a1_round25a1.log`。

## P1 状态与环境

`matrix_manager.py::_historical_run_status()` 与 `_task_status()` 现分别表示历史 Run 与最新有效任务状态。latest attempt 为 FAILED 时，历史 `INTERRUPTED` 或 `PAUSED` 不再掩盖失败。没有绑定审批时 `run_matrix()` 返回 FAILED；错误审批被 `attempts.consume_retry()` 拒绝。`_reconcile_locked()` 不再预先改写历史 `run_state.json`，环境和 Last checkpoint 核验由 `engine.worker::run_task()` 在 `tx.set_status()` 前执行。合成 Last 的 PyTorch/CUDA/GPU/驱动漂移测试确认拒绝后 Run state、commit 与 Last SHA 不变。

`engine/data_integrity.py::verify_train_val()` 在打开 manifest 前核对 Train/Val 各自恰好具有冻结的五个类别目录，不接受额外条目或符号链接；其后仍逐图检查 SHA、像素、目录、重复和额外文件。Test 行仍仅按 split 跳过，不解析其余字段。

## P2 Best 与 EarlyStopping

新测试实际调用 `EarlyStopping.update()` 和 `checkpoints.commit_epoch()`，分数为 0.5、0.52、0.525、0.525、0.51。严格大于历史 Best 的 0.525 在 epoch 3 更新 Best，但未超过 EarlyStopping 的 `min_delta=0.01`，所以 EarlyStopping 最佳 epoch 保持 2。相等与下降均不更新 Best。恢复后的 Last 与唯一 Best checkpoint 均通过 SHA 和链验证；没有修改训练策略。

## 范围与未验证事项

- A–F 是真实独立 Python 子进程和 OS 锁测试；文件事件用于确定时序。Round 25-A.1 其他单元测试及历史一部分测试使用 Mock。它们不能等同于 39 个正式训练任务的长期运行证明。
- PID 发布后 Manager 崩溃时，旧 Worker 可合法继续；新 Manager 必须等待其锁释放后再恢复矩阵。目前“安全不重复执行”已验证，“自动附着到运行中 Worker 并持续监督”尚未实现。
- 未读取真实 Train/Val/Test PNG，未建立正式 DataLoader，未执行正式模型 optimizer.step()。
