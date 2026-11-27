# 第17轮正式数据集与旧模型接口兼容性

## 文件和图像表示

正式数据 `data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/images/{train,val,test}/{normal,dos,fuzzy,gear,rpm}`；冻结数量 `11_dataset_builder_pilot/frozen_protocol_v1.json:266-286`。构建器 `data/15_full_build_integrity_gate/stream_build.py:71-90,212-235` 把每27条记录编码成243个 uint8 特征、9×9×3 PNG，CAN ID 为 `floor(255×ID/2047)`，有效字节保留原整数（经 `ToTensor` 转到 `[0,1]`），DLC 外字节置0，掩码保存在逐图 manifest。label、时间戳、来源不写入像素。旧生成器 `LiPar-main/DataProcessing/img_generator_seq.py:15-23,40-60` 使用每文件 `QuantileTransformer.fit_transform` 后乘255，再每27行 reshape；两种图像数值分布不等同。

本轮仅各读 train/val 每类一图、只查 test 的类目录：均为 RGB、9×9，原预测变换 `ToTensor()+Normalize([.5]*3,[.5]*3)` 得到 `[3,9,9]` float32、有限且范围在 `[-1,1]`；见 `outputs/dataset_loader_smoke_results.json` 和 `LiPar-main/new/DW_new/DWpredict_new.py:22-23`。该抽样不能代表全量像素质量；正式构建的完整性证据另见 `16_full_build_execution/FULL_BUILD_EXECUTION_REPORT.md`。

## P0：类别顺序

本轮直接调用 `torchvision.datasets.folder.find_classes`（即 ImageFolder 使用的类目录排序函数）分别检查三个 split：均为 `dos=0,fuzzy=1,gear=2,normal=3,rpm=4`，见 `outputs/dataset_loader_smoke_results.json`。历史数字目录约定为 `0=normal,1=dos,2=fuzzy,3=gear,4=rpm`，旧训练入口直接使用 `datasets.ImageFolder`（`LiPar-main/DWParNet/train.py:34,49`），旧生成器显式把正常图放 `0_4` 目录、攻击图放 `4` 目录（`LiPar-main/DataProcessing/img_generator_seq.py:34-36,55-60`）。因此对旧权重按历史标签解释时，新目录的 logits 列0/3含义不同；不能把一个严格加载成功的旧 checkpoint 直接在新 ImageFolder 顺序下报告准确率。

| 输出列 | 历史数字目录语义 | 新目录默认索引语义 |
|---:|---|---|
| 0 | Normal | DoS |
| 1 | DoS | Fuzzy |
| 2 | Fuzzy | Gear |
| 3 | Gear | Normal |
| 4 | RPM | RPM |

**结论边界：**上述历史语义来自目录/训练源码及历史资产审计，不等于已恢复每个 checkpoint 的训练元数据。未来必须为每次新训练明确保存映射；旧 checkpoint 的实际训练目录和标签映射仍需逐份元数据核实。

## 路径和读入方式

四个核心旧训练入口依赖 `os.getcwd()` 拼接旧 `DataProcessing/data_sequential_img`，见 `LiPar-main/DWParNet/train.py:25-35`、`STParNet/train_LSTM.py:30-35`、`new/DW_new/DWtrain_new.py:25-37`、`new/ST_new/STtrain_new.py:32-40`；三个 BaselineModels 训练入口还指向 `LPN/data_sequential_img`，见 `training_pipeline_matrix.csv` 中 `data_path` 列。它们均未显式引用正式 run_id；从不同 cwd 启动解析位置也会改变。正式数据可被 torchvision 读图，但**不能直接由现有旧训练脚本完成可解释训练**。未来独立入口应锁定 run_id、manifest SHA、显式类别映射及同一 transform，且仅用 train/val 决策；test 只做一次最终评估。

## Unresolved Questions

- 每个历史权重实际使用的目录编号、图像版本与训练种子无 checkpoint 元数据可证；见 `weight_compatibility_results.json` 和 `LiPar-main/new/DW_new/DWtrain_new.py:63,74,128`。
- 旧权重在新固定范围图像上的精度、来源分层误报率、短 DLC 表现均 **NOT RUN**；本轮未授权正式性能评估。
