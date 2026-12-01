# 第17轮阻断项与训练 Go/No-Go

本轮评级原则：P0 为进入正式训练/可解释旧权重评估前须解决；P1 为影响可复现性、论文比较或解释；P2 为非关键工程优化。以下均为**审计发现**，不是本轮完成的修复。每项的完整 `source`、证据等级、影响、方向和后续验证法见 `audit_findings.json`；本表给出代码位置和决定。

| ID | 级别 | 直接证据 | 影响与处理方向 |
|---|---|---|---|
| B01 | P0 | `LiPar-main/DWParNet/train.py:87-89`；`STParNet/train_LSTM.py:96-99`；`new/DW_new/DWtrain_new.py:89-91`；`new/ST_new/STtrain_new.py:96-99` | tuple 直接入 CE/torch.max；未来独立入口解包 logits，并做单批 loss 接口检查。 |
| B02 | P0 | 上述四脚本的 `data_root/image_path`，见 `training_pipeline_matrix.csv` | 旧 CWD 路径不指向正式 run_id；新入口显式锁定正式目录和 manifest。 |
| B03 | P0 | `outputs/dataset_loader_smoke_results.json`；`LiPar-main/DWParNet/train.py:34-35` | 新目录字母排序与历史数字标签不同；未来显式锁定映射和 logits 语义。 |
| B04 | P0 | `LiPar-main/STParNet/par_DW_LSTM4.py:99`；`new/ST_new/STpar_new.py:175,260,347`；`outputs/temporal_order_test.json` | 旧 CHW reshape 打乱 27×9 时序；未来分别制定历史复现和正确顺序实验。 |
| B05 | P0 | `LiPar-main/STParNet/par_DW_LSTM4.py:98-110`；`new/ST_new/STpar_new.py:173-179`；`outputs/forward_smoke_results.json` | 隐状态设备取决于 CUDA 可用性，CPU ST/IST 运行失败；未来检查输入、参数、hidden 同设备。 |
| B06 | P0 | `LiPar-main/new/DW_new/DWtrain_new.py:63,74,128` | `_075` 模型、`_100_NS` 路径且保存注释；未来明确宽度与保存机制。 |
| B07 | P0 | `LiPar-main/new/ST_new/STtrain_new.py:62,76`；`STprediction_new.py:55-60` | 训练/预测分别 `_075`/`_100`；未来按模型和 checkpoint 逐份绑定。 |
| B08 | P0 | `LiPar-main/DataProcessing/img_generator_seq.py:19-23`；`data/15_full_build_integrity_gate/stream_build.py:71-90` | 旧权重严格加载不证明适用新图像分布；未来独立新数据训练，迁移评估仅探索。 |
| B09 | P1 | `LiPar-main/new/DW_new/DWpar_new.py:73-132`；`outputs/deploy_equivalence_results.json` | 有界融合等价通过，仍需固定输入集和硬件后的部署验证；第06轮存在特定输入超差证据。 |
| B10 | P1 | `LiPar-main/DWParNet/train.py:14-15,61-72`；`outputs/static_audit_results.json` | 种子/环境登记不足；未来固定并保存 RNG、依赖、设备与命令。 |
| B11 | P1 | `weight_compatibility_results.json`；`new/DW_new/DWtrain_new.py:63,74,128` | 历史权重无可靠数据版本和训练元数据；不能凭文件名归因论文数字。 |
| B12 | P1 | `11_dataset_builder_pilot/frozen_protocol_v1.json:266-286`；`DWParNet/train.py:117-123` | 训练集不平衡且旧选模仅 val accuracy；未来预注册 macro-F1、逐类召回、来源误报。 |
| B13 | P1 | `new/DW_new/DWpar_new.py:166-184,236-258,310-328`；`new/ST_new/STpar_new.py:173-199,258-283,342-369` | 内部 `timetime` 覆盖范围不一，不能比较整模型延迟；未来统一外部前向计时。 |
| B14 | P1 | `STParNet/par_DW_LSTM4.py:60-89`；`new/ST_new/STpar_new.py:304-338` | ST→IST 同时改变循环单元与空间 CBR，不能推出单因素结论；未来增设同空间结构的 LSTM-vs-GRU 控制。 |
| B15 | P1 | `data/15_full_build_integrity_gate/stream_build.py:89-90,222-235` | DLC 掩码在 manifest，非像素特征；这是冻结协议选项，应作短 DLC 分层分析，不能本轮修改输入。 |
| B16 | P1 | `LiPar-main/new/ST_new/STpar_new_branch.py:6,138-619`；`model_parameter_inventory.json` | 变体类与主模型有别；缺 torchinfo，动态 NOT RUN；未来单独登记候选消融。 |

**结论：NO-GO（现存历史训练脚本直接用于正式新数据集训练）。** 这不否定第16轮数据集已经按协议构建且验证通过（`16_full_build_execution/FULL_BUILD_EXECUTION_REPORT.md`）。本轮也不评价未来经过审查的独立训练入口是否可行。P0 中 B08 为新旧数据分布适用性风险，非源码必然抛错；B03 是类别语义风险，B04 是时序科学含义风险；其余 P0 含直接接口/配置阻断，区别见各专项报告。当前没有额外的 P2 必须项，不为凑等级虚构。
