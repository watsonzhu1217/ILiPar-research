# 第17轮训练链路逐环节审计

| 环节 | 源码与本轮证据 | 当前判定 |
|---|---|---|
| 原始 CAN → 旧预处理 CSV | `LiPar-main/DataProcessing/data_process.py`、`data_process_normal.py`；原始行到图像的历史限制见 `04_data_split_audit/DATA_SPLIT_AUDIT.md` | 历史链保留；本轮未重新处理 |
| 旧图像生成 | `LiPar-main/DataProcessing/img_generator_seq.py:15-23,40-60`：全文件分位数拟合、27行一图、任一 T 攻击 | 与冻结 v1.0 编码不同 |
| 正式图像生成 | `data/15_full_build_integrity_gate/stream_build.py:71-90,212-235`；`16_full_build_execution/FULL_BUILD_EXECUTION_REPORT.md` | 509,835 张已独立验证；本轮不重建 |
| 旧训练集/验证集读取 | `LiPar-main/DWParNet/train.py:25-55`、`STParNet/train_LSTM.py:30-50`、改进两入口见 `training_pipeline_matrix.csv` | 依赖 cwd 的旧数据路径 |
| 标签映射 | `torchvision.datasets.folder.find_classes` 的本轮结果 `outputs/dataset_loader_smoke_results.json` | 新目录字母排序与旧数字目录冲突，P0 |
| Tensor 变换 | `LiPar-main/new/DW_new/DWpredict_new.py:22-23`、`new/ST_new/STprediction_new.py:28-29`；抽样见 `outputs/dataset_loader_smoke_results.json` | 图像数值/形状可读；时间顺序另有 P0 |
| 模型前向 | `LiPar-main/DWParNet/par_DWconv2.py:48-66`、`STParNet/par_DW_LSTM4.py:94-163`、`new/DW_new/DWpar_new.py:166-184,236-258,310-328`、`new/ST_new/STpar_new.py:173-199,258-283,342-369` | 全部返回 `(logits,timetime)`，dummy CUDA 前向通过 |
| 损失与参数更新 | 四个核心训练入口均把未解包 tuple 直接传 `CrossEntropyLoss`/`torch.max`；见 `audit_findings.json:B01` | 最迟在首批 loss/max 处失败，ST 可能更早在 forward 设备处失败；本轮没有运行 optimizer |
| 验证/权重保存 | `LiPar-main/DWParNet/train.py:117-123`、`STParNet/train_LSTM.py:127-133`、`new/DW_new/DWtrain_new.py:126-128`、`new/ST_new/STtrain_new.py:127-134` | 原始脚本按 val accuracy 选模；改进 DW 保存被注释 |
| 测试指标 | `LiPar-main/DWParNet/predict.py:59-97`、`new/ST_new/STprediction_new.py:68-103` | torchmetrics ACC、per-class Precision/Recall/F1、macro AUROC；本轮未执行测试集推理 |

## 四个主训练入口

| 脚本 | 模型 | 批量/epoch | 优化与损失 | 保存/问题 |
|---|---|---|---|---|
| `LiPar-main/DWParNet/train.py:14-19,61-72,87-92,121-123` | `ParDW(5)` | 32 / 5 | Adam 1e-4, CE | best val accuracy；tuple 未解包 |
| `LiPar-main/STParNet/train_LSTM.py:15-24,58-76,96-99,131-133` | `ParDWLSTM(9,32,2,5)` | 32 / 15 | Adam 1e-4, CE | best val accuracy；tuple 未解包；设备迁移注释 |
| `LiPar-main/new/DW_new/DWtrain_new.py:14-19,63-74,89-94,126-128` | `ParDW_075(5)` | 32 / 15 | Adam 1e-4, CE | 路径却写 `_100_NS`，`torch.save` 注释 |
| `LiPar-main/new/ST_new/STtrain_new.py:15-24,62-76,96-101,132-134` | `ParST_075(9,32,2,5)` | 32 / 15 | Adam 1e-4, CE | 保存 `_075`，主要预测脚本选 `_100` |

`LiPar-main/BaselineModels/{CANet,EfficientNet,MobileNetV3}` 的入口参数另见基线报告和 `training_pipeline_matrix.csv`。训练路径均使用 `ImageFolder`，只有 train 的 `shuffle=True`，val 为 `False`；不等同于设定随机种子。四个核心脚本没有完整的 Python/NumPy/PyTorch/DataLoader 随机种子登记，静态位置及训练入口行汇总于 `outputs/static_audit_results.json`。旧脚本的 `tqdm`、预测脚本的 `torchmetrics`/`torchinfo` 在本环境缺失，见执行报告；本轮未安装。

## 指标、计时和规模口径

原预测脚本如 `LiPar-main/DWParNet/predict.py:59-64` 设置 multiclass AUROC `average="macro"`，Precision/Recall/F1 `average='none'` 为逐类值；没有证据把打印值自动解释为 macro-F1。`new/ST_new/STprediction_new_class.py:75` 另设逐类 AUROC。第05轮与本轮静态确认六个改进模型内部 `timetime` 的起止范围不同（见 `audit_findings.json:B13`），其数值不能横向比较完整推理延迟。`LiPar-main/new/ST_new/STprediction_new.py:80-95,110-111` 的外部 CUDA event 只包围 `net(predict_images)`，batch32，跳过前5批再平均；数据读取、图像解码和变换不在此事件内，跳过前5批不等于经过明确的预热协议。`torchinfo.summary` / `torchsummary` 的估计总大小不是运行时 RAM。参数数目与 checkpoint 字节数已独立列在 `model_parameter_inventory.json`、`weight_compatibility_results.json`，FLOPs/MACs、峰值运行 RAM、统一延迟 **NOT RUN**。

## 不可直接运行的原因与控制边界

即便补装缺失依赖，四个主训练入口仍有 tuple、旧路径和标签映射问题；ST 还存在隐藏状态设备问题；历史权重与新图像分布不同。证据见 `audit_findings.json:B01-B08`。本轮没有执行任何训练、反向传播或 `optimizer.step()`；未来须建立独立可审查的训练入口，不能把本轮 dummy forward 写成训练链路通过。
