# Round 25-B 集成测试方案与执行边界

起始提交：`d1c7ddec0fc999d6b32880f446088e68085132e7`；分支：`research/22-paper-claim-experiment-matrix`。本轮不创建正式训练授权，不读取真实 PNG，不构造正式模型或真实 Train/Val/Test DataLoader。

## 真实调用范围

`tests/synthetic_integrated_manager.py` 在独立 Python 进程中调用生产 `engine.matrix_manager.run_matrix()`；只在该合成进程内把授权、数据完整性与39任务矩阵入口替换成一个 TinyNet 任务。它不改写磁盘上的 `engine_policy.json`、正式训练提案或模型注册表。Popen 启动 `tests/synthetic_integrated_worker.py`；该 Worker 使用生产 `attempts.worker_lock()`，获锁后才导入 Round 24-B 的 CUDA `SyntheticTinyNet`，并复用其真实 Adam、Scheduler、RNG、Epoch/Last/Best 事务。外层 task lock 已由包装器持有，合成 TinyNet 的内层重复锁仅在此进程中由 `nullcontext` 代替。

状态和暂停通过正式 `24_formal_training_engine/scripts/matrix_control.py status|pause` 独立进程调用。恢复与审批由合成 Manager 接口调用生产 `run_matrix()`/`approve_failed_retry()`，因为正式 `resume` CLI 在无正式授权时必须拒绝。

## 预定时序与判据

1. 正常三 Epoch、Last/Best、COMPLETE；只出现一次 Worker 激活。
2. Manager 于 Popen 前、Popen 后 PID 前、PID 发布后、Worker 完成后 Attempt 终态前退出；各自核对原生退出码、attempt ledger 与锁。
3. PID 发布后 Worker 存活期间，用正式 status 查询，再尝试启动第二 Manager；必须拒绝第二 Worker。旧 Worker 完成后重启 Manager，不重复已完成任务。
4. Epoch 2 的 Train batch 中终止真实 Worker PID；从 Epoch 1 Last 恢复，不重复已提交 Epoch。
5. 由正式 pause 命令发起暂停；仅在 Epoch 提交后退出；恢复完成。
6. 失败→审批→再次失败→第二次审批→完成；两个消费审批 ID 必须不同。
7. 将一份本轮新建的合成失败夹具复制到六个独立输出目录，分别在 `consume_retry`、run-level 审批、`attempts.start`、Popen 前、Popen 后 PID 前、PID 发布后终止 Manager。每次保留原始日志、attempt 文件及检查点。
8. 连续、暂停恢复、Manager 崩溃恢复、Epoch 中途终止恢复的逐 Epoch 模型、Adam、Scheduler、RNG、数据顺序、loss、macro-F1、混淆矩阵、EarlyStopping 必须精确一致；不放宽容差。

运行命令：

```powershell
& .\.venv-ilipar-dw\Scripts\python.exe -B 25_formal_training_integration/tests/run_round25b.py
& .\.venv-ilipar-dw\Scripts\python.exe -B 25_formal_training_integration/tests/export_round25b_evidence.py <本次合成输出目录>
& .\.venv-ilipar-dw\Scripts\python.exe -B 25_formal_training_integration/tests/run_round25b_regressions.py
```

所有 CUDA 训练仅针对内存合成张量和 TinyNet。运行目录在 Git 忽略的 `24_formal_training_engine/outputs/`；Git 仅保存小型结果 JSON、文本日志索引与报告。历史 outputs 不移动、不删除。
