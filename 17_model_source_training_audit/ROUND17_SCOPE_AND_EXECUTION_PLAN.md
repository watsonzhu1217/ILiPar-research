# 第17轮范围与执行方案

## 基线与边界

- 本轮从远端 `data/16-full-build-execution-archive` 的 `be53856863ae0f0cdb66219dd069bcce8b0551dd` 创建 `audit/17-model-source-training-chain`。工作仅限 `17_model_source_training_audit/` 与项目控制索引追加。历史模型、权重、CSV、TSV、正式 PNG 和冻结协议只读。正式数据位置见 `16_full_build_execution/ROUND16_SUMMARY.md`；协议见 `11_dataset_builder_pilot/frozen_protocol_v1.json`。
- 检查链：原始/改进模型与原始快照的 SHA 对照 → AST 提取训练、预测路径 → 参数及安全权重匹配 → `[2,3,9,9]` dummy forward → 训练/验证各类一图与测试目录元数据 → 编号矩阵时序顺序 → CBRblock 有界融合等价。实现和结果分别见 `scripts/`、`source_sha256_manifest.csv`、`training_pipeline_matrix.csv`、`model_parameter_inventory.json`、`weight_compatibility_results.json` 与 `outputs/`。
- **未执行**训练、反向传播、优化器更新、正式测试集批量推理、依赖安装或完整数据扫描。权重只用 `torch.load(..., weights_only=True, map_location='cpu')`，匹配采用 `strict=True`；实现见 `scripts/audit_weight_compatibility.py`。历史预测脚本的非安全加载入口仅做静态阅读，例如 `LiPar-main/new/ST_new/STprediction_new.py:59`。

## 证据等级

1. **源码直接证实**：给出路径及行号；静态扫描结果在 `outputs/static_audit_results.json`。
2. **本轮安全运行证实**：给出结果 JSON、输入范围和脚本；只适用于所测环境与输入。
3. **推断**：明确由哪些证据推出，仍需未来正式实验验证。
4. **未验证**：标注 `NOT RUN` 及原因；不得写作通过。

## 停止门槛

若某模型需要改动历史源码或安装依赖才可导入，停止该模型动态检查。例如 `LiPar-main/new/ST_new/STpar_new_branch.py:6` 依赖本环境不存在的 `torchinfo`，故其动态参数与前向检查为 `NOT RUN`，只做静态结构定位，见 `model_parameter_inventory.json`。后续研究建议不构成训练授权。
