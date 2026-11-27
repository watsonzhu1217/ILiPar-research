# 第17轮之后的科研路线建议（未执行）

## 进入正式训练前的门槛

1. 在独立目录提出训练入口的代码审查稿：显式绑定 `data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/`、冻结协议 `11_dataset_builder_pilot/frozen_protocol_v1.json`、manifest SHA 和 train/val/test 映射；仅从模型 tuple 取 logits。原因和位置见 `audit_findings.json:B01-B03`。这属于**未来方案**，本轮没有创建训练入口。
2. 对 ST/IST 明确两条实验身份：历史 CHW reshape 复现与真实报文顺序输入的修正版本，后者须新实验标识，不能沿用旧权重声称严格可比。来源见 `ROUND17_TEMPORAL_ORDER_AUDIT.md` 与 `LiPar-main/STParNet/par_DW_LSTM4.py:99`。
3. 统一 CPU/CUDA 输入、模型、hidden state；固定种子、依赖与图像 transform；在任何 epoch 之前做单批无反向 loss/标签/保存路径检查。来源见 `audit_findings.json:B05-B07,B10`。本轮没有授权实现或运行训练。
4. 在固定协议下注册 val 选模指标和 test 一次性最终评价；不按测试表现挑模型、阈值或消融。数据不平衡见 `11_dataset_builder_pilot/frozen_protocol_v1.json:266-286`。

## 候选实验矩阵

| 比较 | 必须固定的条件 | 可以回答的问题 | 当前限制 |
|---|---|---|---|
| 原始 DWPar vs IDWPar_100 | 同一数据、映射、训练预算与选模；比较空间结构 | CBR 对空间模型影响 | 旧 checkpoint 不能代替新协议训练，见 `ROUND17_WEIGHT_PROVENANCE_AUDIT.md` |
| IDWPar 100/075/050 与 ISTPar 100/075/050 | 同训练流程；宽度按源码分别登记 | 空间宽度、参数与质量权衡 | GRU 维度始终9/32/2，见 `ROUND17_MODEL_ARCHITECTURE_AUDIT.md` |
| STPar vs ISTPar | 固定空间骨架、数据、输入顺序、初始化、seed，只改 LSTM/GRU | 时序单元单因素作用 | 现有两类同时改空间分支，不能直接作此结论 |
| 仅空间/仅时间/双支路及融合规则 | 同骨架及参数预算/输入/训练策略 | 支路与融合的贡献 | `STpar_new_branch.py:138-535` 仅为候选变体，尚未证明可独立运行或公平对照 |
| 主模型 vs CANet/EfficientNet/MobileNet | 明确输入尺度及 resize 策略、同数据划分和算力预算 | 基线差异 | 基线历史训练入口读旧路径且224放大策略不同，见 `ROUND17_BASELINE_AUDIT.md` |

## 预注册评价与记录

主要质量指标为 macro-F1，辅以每类 Precision/Recall/F1、混淆矩阵、AUROC 口径明确、按来源分层正常误报率、短 DLC 分层表现；正常样本的来源身份来自正式 manifest 字段 `source`（`data/15_full_build_integrity_gate/stream_build.py:222-235`）。参数数、checkpoint 字节和统一 forward 延迟分别测，延迟固定 GPU、batch、预热、重复次数与计时边界。相邻窗口的置信区间以连续时间块重采样；不要把窗口当作独立样本。每次实验登记：Git commit、run_id、manifest/config SHA、模型类/宽度、seed、依赖、设备、命令、best val epoch/指标、checkpoint SHA、测试结果与输出路径。旧记录框架 `00_project_control/EXPERIMENT_REGISTRY.md` 可扩展，但本轮不写正式实验记录。

## 暂缓事项

在上述 P0 消除和方案审查前，暂不使用旧训练脚本启动 epoch，不按旧权重在新数据上的未知效果挑协议，不声称 ST/IST 是单变量控制，不把内部 `timetime`、`torchinfo` 估计内存或 dummy forward 写成论文性能。依据分别见 `ROUND17_BLOCKERS_AND_GO_NO_GO.md`、`ROUND17_TRAINING_PIPELINE_AUDIT.md`、`ROUND17_REPRODUCIBILITY_AUDIT.md`。
