# Round 25-B 遗留风险与训练存储迁移设计

## 已确认的边界

1. **无人值守监督**：Manager 在 PID 发布后意外退出时，Worker 可以合法继续持锁训练；新的 Manager 会拒绝启动第二个 Worker，正式 status 可报告当前 Worker。现实现不会自动附着并监督该 Worker。失败的重启尝试可能把 `matrix_state.json` 的 Manager PID 更新成随后退出的新进程，因此不能仅据该 PID 判定 Worker 存活；应结合 heartbeat、attempt 与 OS 锁。人工步骤是查询 `matrix_control.py status`、确认 Worker/心跳及锁状态、等待其结束，然后重新启动 Manager；不得在 Worker 仍持锁时把 attempt 标记 FAILED 或人工拼接检查点。
2. **合成与正式负载**：本轮调用了生产 `run_matrix()` 的控制流程，但在独立进程中仅将入口授权/数据检查/任务矩阵替换成单个合成任务；未调用正式 `run_task()` 完整训练链。正式 Worker 的 run-level 审批核验由独立单元测试覆盖。八组 Round 24-B CUDA 测试是合成基准；不能据此推断39个正式模型的耗时、容量或准确率。
3. **失败现场**：`FAILED` 后需要针对最新失败 attempt 的新人工审批。结构异常的遗留 run-level 审批文件会拒绝自动归档，需人工审计。合法旧文件在新审批时归档，保留原字节与 SHA；不存在自动无限重试。
4. **运行身份**：当前生产引擎仍固定研究分支名称及当前代码 SHA，正式训练授权仍不存在。main/tag 冻结前不得直接运行正式入口。

## 后续存储迁移方案（本轮未执行）

正式训练目标根目录为仓库根的 `training_runs/`；本轮及既有合成输出继续位于 Git 忽略的 `24_formal_training_engine/outputs/`，不搬移、不删除。新路径应在正式训练协议和授权审核阶段统一配置，并修改以下位置：

- `24_formal_training_engine/engine/common.py::OUTPUTS`、`disk_budget()`：让空间估算与检查点输出卷一致，并验证 `training_runs/` 受 `.gitignore` 排除。
- `engine/matrix_manager.py::matrix_path()`、`run_matrix()`：只在经过授权的正式运行选择新根目录；保持 run_id 唯一、不可覆盖、task lock 与 attempt ledger 同卷的一致性。
- `scripts/start_matrix_background.ps1` 和 `scripts/matrix_control.py`：后台日志、PID、status/pause/resume 路径必须使用与 Manager 相同的运行根。
- `engine/common.py::BRANCH`、`git_identity()`、`authorization_gate()`：进入 main 和 Git Tag 后，显式改为经审核的 branch/tag/commit 身份策略；不能用跳过工作区洁净、代码 SHA 或授权记录绑定来解决硬编码问题。
- 保留 `engine/checkpoints.py` 的 Last/Best 原子事务、`engine/attempts.py` 的唯一审批与 attempt 身份、训练配置SHA和环境漂移检查。检查点与日志不上传 GitHub；不增加异地备份。

迁移前应先冻结代码提交、训练配置SHA、正式授权记录、输出容量与恢复验收用例。迁移属于后续独立审核任务；本轮没有更改 `OUTPUTS`、没有创建 `training_runs/`，也没有合并 main。
