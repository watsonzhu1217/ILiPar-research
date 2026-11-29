# Round 25-A.1 — 实施与验证报告

## 变更范围

| 文件 | 本轮变更 |
|---|---|
| `24_formal_training_engine/engine/attempts.py` | 唯一 attempt 启动握手；Worker 有限等待 task lock，获锁后验证 latest 身份与启动记录。 |
| `24_formal_training_engine/engine/matrix_manager.py` | Manager 持锁完成 attempt 创建、Popen、PID 发布；持锁恢复；有效任务状态区分历史 Run 与最新 attempt；重试批准持有 manager/task 锁。 |
| `24_formal_training_engine/scripts/train_worker.py` | 接收 attempt_id，并在 Torch/正式 Worker 导入前完成锁与身份核验。 |
| `24_formal_training_engine/engine/data_integrity.py` | 严格核对 Train/Val 五类别目录及异常条目。 |
| `25_formal_training_integration/tests/` | 独立合成子进程、崩溃时序、目录、环境、检查点与回归运行器。 |

Round 25-A 原报告及 Round 20 提案、Round 22 注册表、冻结协议、历史模型与权重未修改。

## 实际执行

运行命令：

```powershell
& .\.venv-ilipar-dw\Scripts\python.exe -B 25_formal_training_integration/tests/run_round25a1_regressions.py
```

机器结果：`reports/round25a1_results.json`；各组原始控制台输出：`reports/round25a1_*.log`。最终回归如下：

| 组别 | 实际结果 |
|---|---:|
| Round 25-A.1 新测试 | 21/21，通过；其中 A–F 与额外未发布启动测试使用真实独立子进程 |
| Round 25-A 原测试 | 11/11，通过 |
| Round 24-A | 28/28，通过 |
| Round 24-C I/O | 4/4，通过 |
| Round 24-B CUDA/Windows | 8/8 组通过：连续 CUDA、RNG/检查点恢复、强制终止恢复、损坏拒绝、跨进程锁、异常/重试、暂停/继续、后台生命周期 |

本轮首次包装执行曾设置额外 `PYTHONIOENCODING=utf-8`，导致未修改的 Round 24-B 旧测试脚本在 Windows GBK 子进程读取中解码失败。移除该包装环境变量后，按原始编码口径重新执行全部组别，最终结果全部通过；不能把首次包装失败误报成训练引擎缺陷。完整的最终执行命令、原生退出码、耗时、日志 SHA、保护文件 SHA 在 JSON 中。

## 关键场景结果

- A：Worker 已持锁时，Manager 恢复拒绝判 FAILED，也不启动第二个 Worker。
- B：旧 attempt 被判 FAILED 后，等待中的旧 Worker 退出，未执行合成任务。
- C：Popen 后、PID 写入前 Manager 真实进程退出；旧 Worker 被恢复流程或未发布启动记录阻止。
- D：PID 发布后、释放锁前 Manager 真实进程退出；恢复流程持锁令旧 attempt 失效，旧 Worker 未执行。
- E：正常交接后，Worker 获取锁并完成唯一合成任务。
- F：新旧 Worker 同时等待时，只有 latest attempt 执行。
- Last 环境漂移：PyTorch 版本、CUDA runtime、GPU、驱动四字段逐项拒绝；历史 Run、commit、Last SHA 保持不变。
- Train/Val：正常五目录通过；额外、缺失、错误目录、额外 PNG、错误 manifest 路径均拒绝。
- Best/EarlyStopping：真实 checkpoint 提交与恢复验证严格 Best 更新和 min_delta 的独立语义。

## 保护与授权

`reports/round25a1_results.json::protected` 的八个文件 SHA 均与本轮起始 HEAD 一致；其中 Round 20 提案、Round 22 注册表、v1.0 冻结协议与 Round 24 policy 均未改。`24_formal_training_engine/configs/engine_policy.json` 的 `training_authorized=false`，正式模型 optimizer.step 次数为 0，Test PNG 访问次数为 0。Round 24-B 合成测试的临时产物留在 Git 忽略的 `24_formal_training_engine/outputs/`，没有进入提交范围。

## 判定

P0 的“旧 Worker 在 attempt 失效后仍可能启动正式模型”竞态在现有锁和 ledger 协议下已关闭，真实子进程 A–F 均通过。Manager 在 PID 发布后的崩溃可保证不并发启动第二个 Worker；运行中的 Worker 结束后需再次启动 Manager。环境漂移显示 FAILED，同时历史检查点受保护；目录与 Last 漂移测试通过。**工程回归通过，仅供独立审核；正式训练授权仍关闭。**
