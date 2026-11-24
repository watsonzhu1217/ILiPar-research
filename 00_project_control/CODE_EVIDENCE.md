# CODE_EVIDENCE

代码路径以工作区根目录为基准。下列名称为论文/审计中的角色映射；实际 Python 类名以源码为准。完整层级和差异见 `01_legacy_audit/MODEL_MAPPING.md`。

| 主题 | 实际源码位置 | 关键对象和证据 |
|---|---|---|
| DWPar 原始空间模型 | `LiPar-main/DWParNet/par_DWconv2.py:15-65`；快照候选 `LiPar-main_new/LiPar-main/DWParNet/par_DWconv2.py` | `ParDW` 三空间支路与分类器；训练 `DWParNet/train.py:10,58`，预测 `DWParNet/predict.py:13,49`。两树该文件有内容差异，见 `01_legacy_audit/CODE_DIFF_REPORT.md`。 |
| STPar 原始时空模型 | `LiPar-main/STParNet/par_DW_LSTM4.py:52-153`；快照候选 `LiPar-main_new/LiPar-main/STParNet/par_DW_LSTM4.py` | `ParDWLSTM`；`nn.LSTM`、空间支路和两路 logits 平均；训练 `STParNet/train_LSTM.py:11,58`、预测 `STParNet/predict_LSTM.py:16,54`。 |
| IDWPar 改进空间模型 | `LiPar-main/new/DW_new/DWpar_new.py:31-346` | `CBRblock`；`ParDW_075`、`ParDW_050`、`ParDW_100`；训练 `new/DW_new/DWtrain_new.py:10,63`；预测 `DWpredict_new.py:13,50-55`、`DWprediction_new_class.py:14,51-56`。 |
| ISTPar 改进时空模型 | `LiPar-main/new/ST_new/STpar_new.py:32-369` | `CBRblock`；`ParST_075`、`ParST_050`、`ParST_100`；训练 `new/ST_new/STtrain_new.py:11,62`；预测 `STprediction_new.py:14,55-60`。`STpar_new_branch.py` 是另一个实验实现，最终地位不明，见 `MODEL_MAPPING.md`。 |
| 结构重参数化 | `LiPar-main/new/DW_new/DWpar_new.py:31-132,196-202,270-276,340-346`；`LiPar-main/new/ST_new/STpar_new.py:32-133` | `CBRblock.forward` 求和 3×3、1×1、可选 identity 分支；`get_equivalent_kernel_bias`、`_fuse_bn_tensor`、`switch_to_deploy` 完成 BN 折叠与融合。预测脚本例如 `new/DW_new/DWpredict_new.py:55`、`new/ST_new/STprediction_new.py:59-60` 调用融合。 |
| 宽度缩放 | `LiPar-main/new/DW_new/DWpar_new.py:134-346`；`LiPar-main/new/ST_new/STpar_new.py:135-369` | `_100/_075/_050` 在空间支路使用全宽 `[64,128,256,32,96,192,512]`、0.75 宽 `[48,96,192,24,72,144,384]`、0.50 宽 `[32,64,128,16,48,96,256]`；ISTPar 最终空间投影仍为 64，见 `01_legacy_audit/MODEL_MAPPING.md`。 |
| GRU 与时空融合 | `LiPar-main/new/ST_new/STpar_new.py:141,225,308,362-369` | 各宽度类以 `nn.GRU(input_size, hidden_size, num_layers, batch_first=True)` 处理 `[N,27,9]`；常用调用参数 9/32/2 见 `new/ST_new/STprediction_new.py:20-27`。空间与时间 logits 平均。 |
| 数据预处理与划分 | `LiPar-main/DataProcessing/data_process.py:6-41`；`data_process_normal.py:5-25`；`img_generator_seq.py:15-63`；`split_trainset.py:26-47`；`split_testset.py:28-53` | 十六进制攻击数据清洗、正常数据清洗、整份 CSV 量化归一化、27 行一图、按数字编号尾段划分；细节与风险见 `04_data_split_audit/DATA_SPLIT_AUDIT.md`。快照候选树亦有对应文件，部分内容不同，见 `CODE_DIFF_REPORT.md`。 |
| 资源适配/调度 | `LiPar-main/ResouceAdaptationModel/algorithm.py:3-64`；`LiPar-main/new/algorithm_new.py:3-89`；快照候选 `LiPar-main_new/LiPar-main/ResouceAdaptationModel/algorithm.py` | `resource_idle_rate`、`availability_index`、`calculation_rate`、`occupation_index`、`judge_availability`、`whole_algorithm` 等计算资源指标与分支可用性。源码证明存在计算函数，不证明已集成到 DWPar/STPar 训练或在线调度流程；需调用链核验。 |

源码快照 SHA-256 清单见 `SOURCE_SNAPSHOT_MANIFEST.md`；压缩包为本地交付物，不纳入 Git。
