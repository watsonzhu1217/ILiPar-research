# 第17轮 BaselineModels 审计

| 基线 | 类/工厂与结构 | 训练入口与设置 | 预测入口/权重 | 本轮 dummy `[2,3,9,9]` |
|---|---|---|---|---|
| CANet | `LiPar-main/BaselineModels/CANet/CANet.py:15-43`；LSTM(9,32,**1层**)，三层 FC+ELU；本训练配置参数 6,125 | `train_CANet.py:15-23,56-65,68,108-110`；batch32、15 epoch、CE+Adam1e-4、best val accuracy | `predict_CANet.py:22-24,51-56` 指向 `CANet_15.pth` | CPU PASS `[2,5]` |
| EfficientNet-B0 | `LiPar-main/BaselineModels/EfficientNet/EfficientNet.py:199-277,305-310`；本实例参数 4,013,953 | `train.py:19-30,62-70,73,113-115`；batch16、5 epoch、CE+Adam1e-4 | `predict.py:48-49` 指向 `EfficientNet_B0_seq.pth` | CPU PASS `[2,5]` |
| MobileNetV3-Small | `LiPar-main/BaselineModels/MobileNetV3/model_v3.py:149-195,266-303`；本实例参数 1,522,981 | `train.py:19-30,61-68,71,111-113`；batch16、5 epoch、CE+Adam1e-4 | `predict.py:47-48` 指向 `MobileNetV3_small_seq.pth` | CPU PASS `[2,5]` |

参数及前向输出来自 `model_parameter_inventory.json`、`outputs/forward_smoke_results.json`；仅表示实例和该小批次可推理。特别是 CANet 原训练与预测均用 `num_layers=1`（`train_CANet.py:18-20`、`predict_CANet.py:22-24`），本轮参数按该配置统计。CANet `CANet.py:31-37` 也直接 CHW `reshape(27,9)`，且 h0/c0 固定 CPU；CUDA 训练需先处理设备与时间顺序，当前 **NOT RUN**。

EfficientNet 与 MobileNet 的历史训练变换是 `RandomResizedCrop(224)` / 验证 `Resize(256)+CenterCrop(224)`，ImageNet 均值/方差见两者 `train.py:23-30`。因此虽然模型本身可处理原生9×9张量，**历史训练入口并没有直接用原生9×9数值空间**；把 9×9 PNG 放大到224×224涉及插值/增强，是另一实验设定。两脚本数据路径仍为 `LPN/data_sequential_img`，见 `EfficientNet/train.py:33-37`、`MobileNetV3/train.py:34-38`。三基线训练入口都以 val accuracy 选模；表中权重路径在对应基线目录未找到，严格加载与历史精度核验 **NOT RUN**。目录文件 SHA 与路径见 `source_sha256_manifest.csv`，静态脚本行为见 `training_pipeline_matrix.csv`。

基线不能直接作为“新协议下公平比较”使用。未来需先统一 run_id、类别映射、训练/验证策略、输入尺寸与是否缩放策略，再定义 CANet 的正确时序输入和每模型算力预算；模型结构本轮未更改。
