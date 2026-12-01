# 1,500 张真实图的最终有界补测

## 执行

环境：Windows `10.0.26200`、Python `3.11.9`、Pillow `13.0.0`，见 [`final_gate_results.json`](final_gate_results.json) 的 `environment`。使用第 12 轮已提交基准 `50778d4685d51e196b73d746d6d154d4dab00a88` 建立第 13 轮分支。命令：

```powershell
.\.venv-ilipar-dw\Scripts\python.exe 13_full_build_final_gate/test_readiness.py
.\.venv-ilipar-dw\Scripts\python.exe 13_full_build_final_gate/stream_build.py --mode bounded --run-id finalgate_1500_20261126 --per-cell 100
.\.venv-ilipar-dw\Scripts\python.exe 13_full_build_final_gate/independent_verify.py finalgate_1500_20261126
.\.venv-ilipar-dw\Scripts\python.exe 13_full_build_final_gate/summarize_final_gate.py
```

[`stream_build.py`](stream_build.py) 的 `target_ranks` 在推理之前按各来源窗口序号等距确定样本，五来源和 train/val/test 均覆盖；正常类每格由五来源各 20 张构成，四攻击类各格 100 张。`run_meta.json` 中记录输入 SHA 和每格计划。输入散列、冻结配置、窗口 TSV 及可用空间在创建输出目录前检查（`preflight()`）；输出位于 Git 排除的 [`outputs/finalgate_1500_20261126/`](outputs/finalgate_1500_20261126/)。

## 结果

`final_gate_results.json`：15 格各 100，五来源分别为独立正常源 60、四攻击源各 360；PNG 1,500 张，manifest 1,500 行、1,500 个唯一身份。状态为 `BOUNDED_COMPLETE`；有 `BOUNDED_COMPLETE.json`，无 `COMPLETE.json` 和 `INCOMPLETE`。manifest SHA-256 `13d3bf54c4b2e8b5f785306135f07db5184bf7848f1c3a65a0c4d38665179e03`；完成标记及 verification SHA 均在 `final_gate_results.json`，且已复核互相引用。

同一构建进程的 `verification.json` 记录生成及独立验证共 **17.641 s**（不含完整预检）、编码+PNG 哈希 **7.092 s**、独立验证 **4.775 s**、峰值工作集 **30,216,192 B**。真实样本有 369 张短 DLC 图，且逐图掩码已核对。旧第 12 轮四个输出目录的 manifest SHA 再核对分别与 [`12_full_build_readiness/readiness_summary.json`](../12_full_build_readiness/readiness_summary.json) 相符；本轮没有覆盖那 2,000 张 PNG。

为避免超出 1,500 张授权上限，补测后只增加了恢复路径的显式逐格拒收、构建器的冗余逐格结果检查、`per_cell=5` 的单排名处理，以及独立验证器对 manifest 原始路径/时间戳/PNG 路径的附加核对；没有再生成 PNG。最终代码的 16 项测试与最终独立验证器对现有 1,500 图均通过，但 **17.641 s 和 30,216,192 B 对应生成当时版本**，不能称为后续几行防御性修改后重新测得的端到端性能。

这只证明有界生成链路可用；没有运行正式全量构建、训练或模型准确率评估。
