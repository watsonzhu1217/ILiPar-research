# 第17轮执行记录

## Git 与环境

- 审计上游：`origin/data/16-full-build-execution-archive`，实测基准 `be53856863ae0f0cdb66219dd069bcce8b0551dd`；本地分支 `audit/17-model-source-training-chain`。本报告作为本轮提交内容，**最终提交 SHA 与远端分支 SHA 应以 Git 记录和执行后的终端核验为准**，不在提交前硬编码自身 SHA。
- 2026-11-28 03:01:08 +08:00 开始，约 03:22 +08:00 完成报告与代码检查；使用 `.venv-ilipar-dw/Scripts/python.exe`：Python 3.11.9、PyTorch 2.7.1+cu128、RTX 5060 Laptop GPU，见 `outputs/forward_smoke_results.json:environment`。同环境 `torchvision 0.22.1+cu128`；本轮实际 `importlib.util.find_spec` 检查 `torchinfo`、`torchmetrics`、`tqdm`、`sklearn` 均缺失，未安装任何包。

## 实际执行的只读分析/有界测试命令

从项目根目录执行：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B 17_model_source_training_audit/scripts/audit_model_training_chain.py
& '.\.venv-ilipar-dw\Scripts\python.exe' -B 17_model_source_training_audit/scripts/audit_temporal_tensor_order.py
& '.\.venv-ilipar-dw\Scripts\python.exe' -B 17_model_source_training_audit/scripts/audit_weight_compatibility.py
& '.\.venv-ilipar-dw\Scripts\python.exe' -B -m unittest discover -s 17_model_source_training_audit/scripts -p test_audit_scripts.py -v
```

`audit_weight_compatibility.py` 首次将 CANet 按2层实例化，与其历史训练/预测 `num_layers=1`（`LiPar-main/BaselineModels/CANet/train_CANet.py:20`、`predict_CANet.py:24`）不符；本轮仅修正**独立审计脚本**为1层并重跑。最终 `model_registry.csv` 和 `model_parameter_inventory.json` 中 CANet 参数为6,125。其余审计输出均指向最终重跑版本。审计脚本未调用训练函数、`backward()` 或 `optimizer.step()`，仅 `eval()`/`no_grad()` 下做前向。

## 运行结果和限制

| 项目 | 实际结果 | 证据 |
|---|---|---|
| Python 文件 SHA/AST 与两树比较 | 当前/快照共享相同22、改变10、后续独有17、快照独有0 | `source_sha256_manifest.csv`、`outputs/static_audit_results.json` |
| 核心模型 dummy CUDA forward | 8/8 PASS，tuple、`[2,5]` 且 logits 有限 | `outputs/forward_smoke_results.json` |
| ST/IST dummy CPU | 4/4 FAIL，输入 CPU、隐藏状态 CUDA；DW/IDW CPU 4/4 PASS | 同上；源码 `LiPar-main/STParNet/par_DW_LSTM4.py:98-110` |
| Baseline 9×9 CPU dummy | CANet、EfficientNet-B0、MobileNetV3-Small 3/3 PASS | 同上；本轮未运行基线训练 |
| 历史权重安全读取 | 12/12 成功；strict 训练态 9 PASS，3份 IDW deploy 态 PASS | `weight_compatibility_results.json` |
| 时序编号矩阵 | 旧 reshape 240/243 错位；先 HWC 重排 0 错位 | `outputs/temporal_order_test.json` |
| 类别映射/少量 PNG | 三 split 同映射；train/val 每类1图可解码；test 仅目录元数据 | `outputs/dataset_loader_smoke_results.json` |
| 有界融合等价 | CPU 4种 block、CUDA 两个100宽完整模型在 rtol1e-4/atol1e-5 下 PASS | `outputs/deploy_equivalence_results.json` |
| 审计证据一致性测试 | 6项执行、6通过、0失败、0错误；包括81份历史 Python 的 SHA 复核 | `scripts/test_audit_scripts.py` 的 unittest 输出 |
| `STpar_new_branch.py` 动态导入 | **NOT RUN**：缺 `torchinfo`，本轮禁止安装 | `model_parameter_inventory.json:branch_variants` |

未运行任何正式数据集 test 图像推理、epoch、反向传播、完整性能或延迟基准。融合数值检查只是本轮随机输入，不覆盖第06轮特定输入问题。权重文件仅计算 SHA 和严格匹配，没有写出新权重。

## Git 提交范围

仅应暂存 `17_model_source_training_audit/` 的报告、独立脚本、小型 JSON/CSV，及 `00_project_control/ROUND_INDEX.md`、`PROJECT_STATE.md` 的追加。`outputs/` 内仅小型 JSON 为审计结果，不含正式数据图像或 manifest。提交前须检查 `git diff --cached --name-status`、`--check`、文件尺寸与敏感信息；提交后核验远端 Round17 SHA 与本地一致。该 Git 验证结果以最终终端输出为准，不在提交前宣称推送完成。
