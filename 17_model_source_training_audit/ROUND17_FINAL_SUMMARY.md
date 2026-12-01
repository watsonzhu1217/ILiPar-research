# 第17轮最终结论

**审计完成；历史训练脚本直接用于正式新数据集：NO-GO。** 本轮仅做只读源码审计、训练链检查和安全前向/权重/结构测试，未训练模型、未更新权重、未修改正式数据集或冻结协议。Git 归档状态见 `ROUND17_EXECUTION_REPORT.md` 与 `00_project_control/ROUND_INDEX.md`。

## 核心发现

1. 原始 DWPar=`ParDW`（`LiPar-main/DWParNet/par_DWconv2.py:15`），STPar=`ParDWLSTM`（`STParNet/par_DW_LSTM4.py:52`）；改进 IDWPar=`ParDW_100/_075/_050`（`new/DW_new/DWpar_new.py:134,204,278`），ISTPar=`ParST_100/_075/_050`（`new/ST_new/STpar_new.py:135,220,304`）。8个主模型在本轮 `[2,3,9,9]` CUDA dummy 输入均返回有限 `[2,5]` logits 与 timing tuple；详见 `model_registry.csv`、`outputs/forward_smoke_results.json`。
2. 改进模型的6个实际 CBRblock 均用于 stride>1 的 DW 卷积，具有3×3+BN和1×1+BN，identity 条件在主模型中未触发；融合变成带偏置单卷积。宽度缩放还改变拼接后卷积和 IDW 分类头，GRU 9/32/2 不变。证据见 `ROUND17_MODEL_ARCHITECTURE_AUDIT.md`。
3. 四个主要历史训练入口把 `(logits,timetime)` 当 Tensor 送入 CE/torch.max；旧 cwd 路径、新旧类别顺序、ST 时间顺序、设备分配均存在 P0；改进 DW 保存还被注释。证据与处理方向见 `audit_findings.json:B01-B08`、`ROUND17_BLOCKERS_AND_GO_NO_GO.md`。
4. 新目录默认索引为 `dos=0,fuzzy=1,gear=2,normal=3,rpm=4`，与历史数字标签不同；编号矩阵表明旧 ST/IST 的 CHW 直接 reshape 在243个位置中240个错位。证据见 `outputs/dataset_loader_smoke_results.json`、`outputs/temporal_order_test.json`。
5. 12份历史权重以 `weights_only=True` 安全读取；3份原始、3份 IDW `_NS`、3份 IST 能严格装到训练结构，3份 IDW 无 `_NS` 能严格装到 deploy 结构。格式匹配不证明训练来源，也不证明在新图像上的性能。见 `weight_compatibility_results.json`。
6. CANet、EfficientNet-B0、MobileNetV3-Small 的 9×9 CPU dummy 前向可用；其历史训练路径仍旧，EfficientNet/MobileNet 的训练 transform 将9×9图放大到224；基线权重未找到。见 `ROUND17_BASELINE_AUDIT.md`。

## 决策

新数据集本身已在第16轮构建并验证，见 `16_full_build_execution/FULL_BUILD_EXECUTION_REPORT.md`。模型研究的下一步应先审查**独立训练入口与实验协议**：显式类别映射、正确/历史时序的分离、同设备运行、可复现配置与 val 选模；再考虑小规模链路测试和后续另行授权的正式训练。第17轮不授权第18轮训练。历史源码与权重保持原样。
