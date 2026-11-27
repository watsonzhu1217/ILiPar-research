# 第17轮复现性与指标口径

## 已有历史证据与本轮新增

早期来源、划分和归一化风险见 `01_legacy_audit/REPRODUCIBILITY_RISKS.md`、`04_data_split_audit/DATA_SPLIT_AUDIT.md`；第07轮逐窗溯源和第08轮共同尾段见 `07_window_provenance_validation/PROVENANCE_EXECUTION_REPORT.md`、`08_shared_tail_investigation/SHARED_TAIL_IDENTITY_REPORT.md`。本轮独立新增了训练入口 AST 对照、12份权重严格格式匹配、11个模型参数实例化、8个主模型 CUDA dummy forward、编号时序矩阵测试和新目录类别排序证据，详见 `scripts/`、`outputs/`、`model_parameter_inventory.json`、`weight_compatibility_results.json`。正式数据集完整性是第16轮结论，本轮没有再次全量遍历509,835张 PNG。

## 当前可复现记录缺口

| 项目 | 证据 | 后续必须登记 |
|---|---|---|
| Git / 数据身份 | 正式 run_id 与冻结 config 见 `16_full_build_execution/ROUND16_SUMMARY.md`；历史训练脚本旧路径见 `training_pipeline_matrix.csv` | 模型 commit、数据 run_id、manifest SHA、协议 SHA、显式类别映射 |
| 训练随机性 | 旧入口 `LiPar-main/DWParNet/train.py:14-19,45-46` 等仅设置 shuffle，`outputs/static_audit_results.json` 未见完整种子控制 | Python/NumPy/Torch/CUDA RNG、DataLoader worker、确定性策略及种子 |
| 训练超参和选模 | `LiPar-main/new/ST_new/STtrain_new.py:15-24,66-76,127-134` | 优化器、学习率、batch、epoch、最佳验证指标/epoch、权重 SHA |
| 设备与依赖 | 本轮 `outputs/forward_smoke_results.json:environment` | Python、torch、torchvision、CUDA、GPU、运行命令与环境清单 |
| 评价指标 | `LiPar-main/DWParNet/predict.py:59-64` 为 per-class F1 与 macro AUROC | macro-F1、每类 P/R/F1、混淆矩阵、来源分层正常误报率，固定正负类/概率口径 |
| 时间相关区间 | 冻结 v1.0 分组与隔离见 `11_dataset_builder_pilot/frozen_protocol_v1.json` | 以连续时间块作为置信区间重采样单位，测试集只做最终报告 |

历史 `torchinfo.summary` / `torchsummary`（如 `LiPar-main/new/ST_new/STprediction_new.py:77`、`LiPar-main/MemoryTest/memoryTest_convAggregation.py:83-86`）给出的 estimated memory 不是峰值进程 RAM。`LiPar-main/ResouceAdaptationModel/algorithm.py:3-71` 是资源指标公式/示例输入，不能充当已测量的设备占用。准确的参数来自 `model_parameter_inventory.json`，文件字节来自 `weight_compatibility_results.json`；FLOPs、激活内存、训练峰值显存、进程 RAM 均未测。内部事件范围不统一见 `audit_findings.json:B13`，任何论文速度比较需未来统一条件再做。

`LiPar-main/README.md` 与 `README_new.md` 的 “Data Processing / Models Training and Testing / Model Size Statistics” 段描述的是历史操作指引，不能代替本轮代码与运行证据；`LiPar-main/version.py:1-8` 仅打印当前安装的 Python/Torch/Torchvision 版本，不锁定依赖。测试/资源文件 `LiPar-main/test_for_all.py:69,164-190`、`test_model_DW.py:137,227-265`、`test_model_ST.py:137,240-283`、`MemoryTest/` 的 SHA 清单见 `source_sha256_manifest.csv`；它们的计时或 summary 示例不是正式统一性能基准。

## 研究解释限制

当前可证明的是源码接口和有限输入下的模型行为；尚未证明新数据集精度、历史权重来源、模型泛化、严格的 LSTM/GRU 单因素差异。`LiPar-main/new/ST_new/STpar_new_branch.py` 未动态执行，原因是 `torchinfo` 缺失且本轮不安装。正式 test 集未用于本轮调参或推理。未来指标/置信区间方案应在训练前注册，不以测试集挑方案。
