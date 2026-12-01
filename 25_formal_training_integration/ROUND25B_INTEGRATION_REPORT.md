# Round 25-B 真实进程集成验证报告

## 结果与证据

基线 `d1c7ddec0fc999d6b32880f446088e68085132e7`。最终合成运行目录：`24_formal_training_engine/outputs/round25b-20261201-191547-ca2d60/` 及同前缀的独立用例目录。原始摘要 SHA-256 为 `75e9bcae84da678e26b39fb41f210596748b39ddf1d9f5b0434141ed257d0253`，与 `reports/round25b_results.json` 的复制品字节完全一致。`reports/round25b_process_logs.jsonl` 保存144份真实进程 stdout/stderr 的原始路径、字节数、SHA和文本；合成检查点、failure.json、attempt start/final、Epoch commit 等仍在 Git 忽略目录中。

九组真实独立子进程集成测试全部通过（`reports/round25b_results.json::cases`）：正常三 Epoch；Popen 前崩溃；Popen 后 PID 发布前崩溃；PID 发布后 Worker 存活与 Manager 重启；Worker 完成后、Attempt 最终记录前崩溃；安全暂停续跑；Epoch 中途终止 Worker 后从 Last 续跑；两次失败与两次审批；重试交接六个故障边界。每组记录 Manager 原生退出码、Worker 真实启动/激活次数、PID、attempt_id、Epoch 行数、最终 Run/attempt 状态及 Last/commit SHA。未出现同一任务两个同时激活的 Worker。

状态查询使用了正式 `matrix_control.py status`；暂停使用正式 `matrix_control.py pause`。Manager 已退出但 Worker 仍在运行时，status 报告当前实验且 `completed=0`；另一 Manager 不能取得 task lock。Worker 完成后重启 Manager 识别 COMPLETE，Worker 激活次数仍为1。Manager 并不会自动附着到仍在运行的 Worker，操作上应等待其结束后重新启动 Manager。

第2 Epoch Train batch 内终止真实 Worker 后，第1 Epoch Last SHA 保持不变。批准重试并恢复后，连续、暂停、Manager 崩溃和中途终止四条路径在逐 Epoch 的模型 state、Adam state、Scheduler state、RNG state、数据顺序、Train/Val loss、macro-F1、混淆矩阵及 EarlyStopping 字段全部精确一致（`reports/round25b_results.json::continuous_comparisons`）。`checkpoints.verify_committed_state()` 复核了提交链与 Last/Best 引用。这里的精确性只针对确定性合成任务。

## 重试审批事务修复

`engine/attempts.py::approve_retry()` 给每次人工审批加入唯一 `approval_id`；`consume_retry()` 将审批移动为唯一的 `retry_used-<approval_id>.json`，拒绝再次消费同一文件。`matrix_manager.py::run_matrix()` 在 task lock 下依次执行消费、含审批 SHA 的 run-level 交接、`attempts.start()`、Popen、PID/`launch_committed` 发布。`engine/worker.py::consume_run_retry_approval()` 核对新 attempt 的 previous_attempt、代码SHA、配置SHA以及被消费审批文件的受限路径、内容和 SHA，才允许继续恢复。

若 Manager 在交接途中退出，后续无审批重启返回 FAILED。再次人工审批时，已确认结构的遗留 run-level 文件以唯一名称归档，原字节保留，不再永久堵塞；未知结构则拒绝，要求人工审计。六个真实进程故障边界和四项独立单元测试全部通过。没有捕获 `FileExistsError` 然后继续执行的路径。

## 回归与保护

`reports/round25b_regression_results.json`：新增审批单元测试4/4；Round 25-A.1 21/21；Round 25-A 11/11；Round 24-A 28/28；Round 24-C 4/4；Round 24-B CUDA/Windows 8/8组。各组原生退出码和原始控制台日志 SHA 均已记录。八个保护文件 SHA 与起始 HEAD 完全相同，包括 Round 20 提案、Round 22 注册表、v1.0 冻结协议及引擎 policy。`training_authorized=false`，正式模型 optimizer.step 次数为0，真实 PNG/Test 访问次数为0。

## 判定

**合成工程集成 GO，正式训练仍未授权。**本轮证实生产 Manager/attempt/锁/控制/检查点组合在所列合成故障时序下工作；尚未证明39个正式模型长期运行的系统稳定性，也未运行正式训练。
