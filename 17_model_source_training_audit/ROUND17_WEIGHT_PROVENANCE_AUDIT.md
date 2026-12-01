# 第17轮权重格式与来源审计

本轮仅做只读 `torch.load(...,weights_only=True,map_location='cpu')`，随后在新实例上 `load_state_dict(...,strict=True)`；不调用历史预测脚本的旧 `torch.load`，不保存权重、不反传。完整逐文件 SHA-256、字节数、键缺失/额外/尺寸检查及严格加载结果见 `weight_compatibility_results.json`，实施见 `scripts/audit_weight_compatibility.py`。

| 权重范围 | 数量 | 训练结构 strict | 融合 deploy 结构 strict | 代码依据 |
|---|---:|---|---|---|
| 原始 `ParDWconv2.pth` | 1 | PASS | 不适用 | `LiPar-main/DWParNet/par_DWconv2.py:15-44` |
| 原始 `ParDWLSTM7_20_.pth` 与 `_CPU.pth` | 2 | PASS | 不适用 | `LiPar-main/STParNet/par_DW_LSTM4.py:52-89` |
| IDW 三宽度 `_NS.pth` | 3 | PASS | FAIL | `LiPar-main/new/DW_new/DWpar_new.py:31-132` |
| IDW 三宽度无 `_NS` 文件 | 3 | FAIL（每份72 missing、12 unexpected） | PASS | 同上，`rbr_reparam` 与训练分支键不同 |
| IST 三宽度 `ParSTnew_*.pth` | 3 | PASS | FAIL | `LiPar-main/new/ST_new/STpar_new.py:32-133` |

12份文件均存在且能安全读取；上表 PASS 是严格键名和尺寸匹配，不代表训练集来源、训练 epoch、指标或新数据性能。`LiPar-main/new/DW_new/DWtrain_new.py:63,74,128` 的 `_075` 实例、`_100_NS` 路径与注释保存语句互相矛盾；因此不能把当前权重直接归因于这一历史训练脚本。ST 训练入口 `LiPar-main/new/ST_new/STtrain_new.py:62,76` 使用 `_075`，主要预测脚本 `LiPar-main/new/ST_new/STprediction_new.py:55-60` 使用 `_100`；具体训练过程无法由现有文件名证明。

IDW 的无 `_NS` 文件以融合结构严格加载通过，说明**存储的 state_dict 格式**是部署态；不等于证明它们一定由相应 `_NS` 文件转换得到。预测脚本在非融合权重后调用 `switch_to_deploy()` 的流程，如 `LiPar-main/new/DW_new/DWpredict_new.py:52-55`，与源码实现相符。所有权重均为历史图像协议的候选资产，旧图像 `QuantileTransformer` 全文件拟合与新 v1.0 固定量化不同，见 `LiPar-main/DataProcessing/img_generator_seq.py:19-23`、`data/15_full_build_integrity_gate/stream_build.py:71-90`。不进行新数据集准确率推断。

## Unresolved Questions

- 未有可核实的 checkpoint 元数据绑定 Git commit、数据 run_id、训练 seed、类别索引、best epoch、验证指标。见上述训练/预测脚本及 `weight_compatibility_results.json`。
- `BaselineModels` 三个训练脚本指定的保存文件见 `LiPar-main/BaselineModels/CANet/train_CANet.py:68`、`EfficientNet/train.py:73`、`MobileNetV3/train.py:71`；当前相应基线目录未找到这些 `.pth`，故基线历史精度与权重来源 **NOT RUN/未验证**。
