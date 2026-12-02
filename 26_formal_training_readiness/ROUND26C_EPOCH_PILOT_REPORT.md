# Round 26-C：真实完整 Epoch 限定预实验

## 执行边界与身份

- 执行代码提交：`fd10f99a8a0e133180f54675f9a02ccbf1712a3b`；分支：`audit/26-formal-training-readiness`。执行入口为 `pilot/round26c.py` 的 `check_identity()`、`worker()` 和 `launcher()`（第 39、132、245 行）。
- 本地运行 ID：`round26c-20261203-000228`。两项任务按 `IDWPar_100`、`EfficientNetB0` 顺序执行，均为 seed `20261128`、完整 Train 与 Val 各一次、最多 1 Epoch。实际命令：

  ```powershell
  & '.\.venv-ilipar-dw\Scripts\python.exe' -B 26_formal_training_readiness/pilot/round26c.py --auth pilot_runs/authorization/round26c-20261203-000228.json --run-id round26c-20261203-000228
  ```

- 预实验授权记录位于 Git 忽略的 `pilot_runs/authorization/`，限定 `ROUND26C_PILOT_ONLY`、上述两个模型、一个 seed 和每模型一个 Epoch，绑定执行代码提交及训练提案 SHA。正式提案仍为 `PROPOSAL_ONLY`、`training_authorized=false`（`20_training_protocol_hardening/configs/training_protocol_proposal.json`）。未调用正式矩阵入口，`training_runs/` 在运行后仍不存在。
- 数据身份：`ILiPar-B-C-v1.0`，冻结协议 SHA `c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6`，正式 manifest SHA `2bbbe75dc762093cc3810dd0455f30adb98fd9ccedc01317270d11a7ee3a842d`。执行前模型源文件、五项冻结文件、manifest 和 COMPLETE 标记均由 `check_identity()` 核验；执行后五项冻结文件 SHA 再次匹配 `00_project_control/ROUND25C_SHA_MANIFEST.json`。
- 环境记录见两项本地 `run_meta.json`：Windows、Python 3.11.9、PyTorch 2.7.1+cu128、CUDA 12.8、RTX 5060 Laptop GPU、FP32、严格确定性、TF32 关闭。子进程导入 Torch 前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 与 `PYTHONHASHSEED=20261128`。Windows 临时保活请求返回非零；没有修改系统电源设置。运行前 AC 供电且磁盘可用约 164.56 GB。

## 真实运行结果

证据：`pilot_runs/round26c-20261203-000228/<model>/pilot_result.json`、对应 `<model>.process.json`、`run_state.json`、Epoch 提交记录和检查点。以下时间为实际测量秒数；进程开始和结束时间记录为 UTC。

| 模型 | 进程开始 UTC | 进程结束 UTC | Epoch | Train/Val 样本 | Train/Val batch | Adam 更新 | Train | Val | Checkpoint 提交 | Epoch 墙钟 | Val Macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IDWPar_100 | 2026-12-02 16:03:00 | 2026-12-02 16:15:08 | 1 | 308,995 / 99,466 | 19,313 / 6,217 | 19,313 | 631.06 | 82.21 | 0.159 | 713.83 | 0.997434 |
| EfficientNetB0 | 2026-12-02 16:15:08 | 2026-12-02 16:42:53 | 1 | 308,995 / 99,466 | 19,313 / 6,217 | 19,313 | 1,566.87 | 87.57 | 0.245 | 1,655.21 | 0.988361 |

两个子进程退出码均为 0；合计 38,626 次真实 Adam 更新。IDWPar_100 的 Train/Val loss 为 `0.044305 / 0.008720`、Val accuracy 为 `0.998009`；EfficientNetB0 分别为 `0.133107 / 0.051578`、`0.991665`。这些指标仅用于检查单 Epoch 链路，不能用于论文模型优选、最终性能判断或替代独立 Test。

| 模型 | Torch GPU 峰值分配 | nvidia-smi 采样显存峰值 | GPU 温度峰值 | GPU 功率采样峰值 | 进程工作集峰值 |
|---|---:|---:|---:|---:|---:|
| IDWPar_100 | 146,452,992 B | 2,115 MiB | 55°C | 38.91 W | 1,598,529,536 B |
| EfficientNetB0 | 147,792,896 B | 1,987 MiB | 55°C | 44.03 W | 1,709,649,920 B |

GPU 采样分别为 36、82 次，约每 20 秒一次；采样峰值可能低于真实瞬时峰值。两项进程记录的 `stop_reason` 均为空，未观察到过热、失去 AC、OOM 或超时。

## Checkpoint 事务与隔离复核

`pilot/round26c.py` 第 212–221 行调用原有 `commit_epoch()`、`verify_committed_state()`、`strict=True` 模型回读及 `mark_complete()`。运行结束后又以只读方式独立调用 `engine.checkpoints.verify_committed_state()`，该函数在 `24_formal_training_engine/engine/checkpoints.py` 第 93、138 行使用 `weights_only=True` 加载及 SHA/身份验证。两个 Run 均返回 `completed_epoch=1`、`status=COMPLETE`；Last、Best、Epoch commit 的实际文件 SHA 与引用完全一致，`COMPLETE.json` 存在、`INCOMPLETE` 不存在。

| 模型 | Last SHA-256 | Best SHA-256 | Epoch commit SHA-256 |
|---|---|---|---|
| IDWPar_100 | `b60b854b848e08a9da389a0ed80bb0d5e62efb0912a1ae7ed5d7af08a1c68dc0` | `8c198dd989d3d3db0ad97203be1a16ed97860cdab1bdfff762625429ee54899a` | `b78e808ab7810ee9d020d17d257b159fed2217032c12c490234cefb3f1aa1b85` |
| EfficientNetB0 | `ec2b7b2ca8960dc6f5155e322c3348a92e7823fda193cdef59ef5c6ae06afc6a` | `59efe0c2d5dafb631f0970e469b4748b365224e848f1aaeb3145912a367fca95` | `30495f584dbed9d822dea18a4a779448d43fd86304b99e5b929fb3750d81e36c` |

Last/Best 均携带 `pilot_scope=ROUND26C_PILOT_ONLY` 与 `pilot_max_epochs=1`，存放于 Git 忽略的 `pilot_runs/`，不计入 39 项正式矩阵。`pilot_result.json` 的 `test_png_reads=0` 是执行入口给出的声明性计数，**不是操作系统级文件访问审计**；可核对的代码边界是 `checked_loader()` 只以 `train`、`val` 调用（入口第 179–181 行），且没有创建 Test DataLoader。未访问 Test 的结论限于本入口的代码路径与运行记录。

## 与 Round 26-B.1 预算比较

对照 `26_formal_training_readiness/reports/round26b1_budget.json` 的 `scenarios.baseline.per_model.*.epoch_seconds`。估算是基于有界测量的情景计算，非统计置信区间。

| 模型 | B.1 基准估算 | 本次完整 Epoch | 差额 | 实测/估算 |
|---|---:|---:|---:|---:|
| IDWPar_100 | 577.78 s | 713.83 s | +136.04 s | 1.235 |
| EfficientNetB0 | 1,798.12 s | 1,655.21 s | -142.91 s | 0.921 |

偏差方向因模型而异；有界批次的样本读取、Windows 调度、缓存状态、逐批检查与长期运行状态均可能影响外推。本轮只有两项、各一次完整 Epoch，不能据此准确预报全部 39 项的总耗时，也不能据此调整冻结训练参数。

## 安全检查、测试与结论

- 专项测试命令：`& '.\.venv-ilipar-dw\Scripts\python.exe' -B -m unittest discover -s '26_formal_training_readiness/pilot' -p 'test_round26c.py' -v`；11 项全部通过。真实完整 Epoch 两项均完成，未发现训练链路或检查点事务阻断。
- 代码提交仅新增独立 pilot 入口、测试与 `/pilot_runs/` 忽略规则。历史模型源码、正式 Worker、训练协议、五项冻结文件、main 与 `formal-training-v1.0` 均未修改。大文件、授权记录及检查点仅留本地 Git 忽略目录。
- 本轮没有第二个 Epoch，没有第三个模型，没有正式矩阵运行，没有正式训练授权，也没有 Test 指标。两项 Run 的 `run_meta.json` 保存的是未授权的正式提案快照，其中 `max_epochs=30`；实际执行上限由独立 pilot 身份与入口硬性限制为 1，结果中的完成 Epoch 和 Adam 步数对此提供运行证据。
- 工程预实验可判定通过，可进入 **39 项正式训练的独立授权讨论**。该判断不构成正式训练授权；长期稳定性、全部模型资源需求及正式运行监控仍需按现有操作规程审核。

**仅完成 IDWPar_100 与 EfficientNetB0 各 1 个真实完整 Epoch；39 项正式训练未启动。**
