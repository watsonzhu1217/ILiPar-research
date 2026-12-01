# 第17轮模型结构审计

## 版本和模型名称

`LiPar-main_new/LiPar-main/` 是候选早期快照，`LiPar-main/` 是后续工作树：逐 Python 内容 SHA 对照为 22 个共享且相同、10 个共享但改变、17 个仅在后续树、0 个仅在候选快照。差异名单见 `outputs/static_audit_results.json:snapshot_diff` 与 `source_sha256_manifest.csv`。其中原始 `par_DWconv2.py`、`par_DW_LSTM4.py` 在两树中内容不同，不能只凭目录名断言某一文件的训练时间顺序。`new/DW_new/DWpar_new.py`、`new/ST_new/STpar_new.py` 为后续树独有；模型实际类名和参数见 `model_registry.csv`。

关键内容级差异：候选快照 `LiPar-main_new/LiPar-main/DWParNet/par_DWconv2.py:60` 的 `ParDW.forward` 返回单个 `x`，后续树 `LiPar-main/DWParNet/par_DWconv2.py:53-66` 增加 CUDA Event 并返回二元组；候选快照 `LiPar-main_new/LiPar-main/STParNet/par_DW_LSTM4.py:121` 返回单个 `out`，后续树 `LiPar-main/STParNet/par_DW_LSTM4.py:95-123,163` 返回二元组。候选快照训练入口仍按 Tensor 使用输出（`LiPar-main_new/LiPar-main/DWParNet/train.py:74-75`、`STParNet/train_LSTM.py:81-84`），后续树训练入口也未相应解包，形成可直接定位的接口漂移。其余改变文件及 SHA 见 `outputs/static_audit_results.json:snapshot_diff`，不凭文件时间推断版本先后。

| 论文称呼 | 实际类 / 文件 | 结构与状态 | 参数量 |
|---|---|---|---:|
| DWPar | `ParDW`，`LiPar-main/DWParNet/par_DWconv2.py:15` | 历史三空间支路 | 2,427,813 |
| STPar | `ParDWLSTM`，`LiPar-main/STParNet/par_DW_LSTM4.py:52` | 历史空间+LSTM | 374,410 |
| IDWPar 100/075/050 | `ParDW_100/_075/_050`，`LiPar-main/new/DW_new/DWpar_new.py:278,134,204` | 改进空间+CBR | 2,430,117 / 1,370,045 / 611,669 |
| ISTPar 100/075/050 | `ParST_100/_075/_050`，`LiPar-main/new/ST_new/STpar_new.py:304,135,220` | 改进空间+GRU | 373,226 / 272,514 / 178,586 |

参数为本轮实例化 `num_classes=5`、ST `input_size=9,hidden_size=32,num_layers=2` 的实测 `sum(p.numel())`；均可训练。各子模块及每个 Conv2d 的 kernel/stride/groups 见 `model_parameter_inventory.json`，测量脚本为 `scripts/audit_weight_compatibility.py`。历史默认构造函数 `num_classes=1000` 需显式覆盖，如 `LiPar-main/DWParNet/par_DWconv2.py:16`。

## DWPar 逐层流

`[N,3,9,9]` → branch1: PW `3→64,1×1`、DW `64→64,3×3,stride8,groups64`；branch2: PW `3→128`、DW stride4、PW `128→256`、DW stride2；branch3: PW `3→32`、DW stride2、PW `32→96`、DW stride2、PW `96→192`、DW stride2。三支路分别为 `[N,64,2,2]`、`[N,256,2,2]`、`[N,192,2,2]`，拼接 `[N,512,2,2]`，`ConvBN(512,512,3×3)`，AdaptiveAvgPool → `[N,512,1,1]`，Dropout(0.5)，Linear(512,5) → `[N,5]`。源码 `LiPar-main/DWParNet/par_DWconv2.py:19-66`；形状是本轮 CUDA/CPU hook 前向实测，见 `outputs/forward_smoke_results.json`。`forward()` 返回 `(logits,timetime)`，不是单 Tensor（第66行）。

## STPar 和 ISTPar

STPar 的空间 PW/DW 三支路与 DWPar 同通道，但拼接后 `ConvBN(512,64)`、`fc2(64,5)`；时序支路 `LSTM(9,32,2,batch_first=True)`、取最后一步 `fc1(32,5)`，最终 (Y=(Y_{spatial}+Y_{temporal})/2)。源码 `LiPar-main/STParNet/par_DW_LSTM4.py:60-89,99-120,131-163`。本轮 CUDA 前向得到空间三支路各 `[2,64/256/192,2,2]`、空间压缩 `[2,64,2,2]`、两头 `[2,5]`，见 `outputs/forward_smoke_results.json`。时序输入虽然形状 `[N,27,9]`，其**元素次序有误**，见时序专项报告。

ISTPar 三个宽度都用 `GRU(9,32,2)` 与 `fc1(32,5)`；空间支路改用 CBRblock，拼接后固定输出64通道，再由 `fc2(64,5)` 输出；仍为两个 logits 的平均。源码 `LiPar-main/new/ST_new/STpar_new.py:135-199,220-283,304-369`。因此历史 STPar→ISTPar 同时改变 LSTM/GRU 和空间卷积，**不是严格单因素对照**；需要保留同一空间结构、数据、训练策略和种子，只替换时序单元的控制实验。

## 宽度缩放的确切层

| 宽度 | PW 路径1 | PW 路径2 | PW 路径3 | 拼接 | IDW 后卷积/分类头 | IST 后卷积/分类头 |
|---|---|---|---|---:|---|---|
| 100 | 3→64 | 3→128→256 | 3→32→96→192 | 512 | 512→512, fc512→5 | 512→64, fc64→5 |
| 075 | 3→48 | 3→96→192 | 3→24→72→144 | 384 | 384→384, fc384→5 | 384→64, fc64→5 |
| 050 | 3→32 | 3→64→128 | 3→16→48→96 | 256 | 256→256, fc256→5 | 256→64, fc64→5 |

源码 `LiPar-main/new/DW_new/DWpar_new.py:137-162,207-232,281-306` 与 `LiPar-main/new/ST_new/STpar_new.py:141-169,226-254,310-338`。DW 卷积输入/输出随对应 PW 通道变化；IDW 的后卷积及 fc 输入也变化；IST 的后卷积**输入**变化但输出64不变、GRU 9/32/2 和两个 fc 不变。缩放没有统一乘到所有卷积通道，也没有改变 GRU hidden size。参数拆分见 `model_parameter_inventory.json`。

## CBRblock：训练结构 → 融合 → 推理结构

训练态 `3×3 Conv+BN` 与 `1×1 Conv+BN` 相加；当且仅当输入/输出通道相同且 stride1 时再加 `identity BN`，最后 ReLU6。源码 `LiPar-main/new/DW_new/DWpar_new.py:31-71` 与 `LiPar-main/new/ST_new/STpar_new.py:32-72`。对每支路，

\[K_f=K_{3\times3}^{BN}+\operatorname{pad}(K_{1\times1}^{BN})+K_{id}^{BN},\quad b_f=b_3+b_1+b_{id}\]

BN folding 使用 (t=\gamma/\sqrt{\sigma^2+\epsilon})，(K^{BN}=Kt)，(b^{BN}=\beta-\mu t)；1×1 在四边各补1，identity 用中心为1的3×3核。见 `LiPar-main/new/DW_new/DWpar_new.py:73-111`。`switch_to_deploy()` 复制等效核/偏置到带 bias 的单 Conv2d，并删除原分支，见第113-132行。ST 同构实现见 `LiPar-main/new/ST_new/STpar_new.py:74-133`。六个主模型的 CBR 调用均为 stride8/4/2（如 DW 第284,289,291,296,298,300行；ST 第316,321,323,328,330,332行），因此**实际主模型无启用 identity 的 CBR**；独立 stride1 block 则会启用。

本轮 CBR CPU stride1/stride2 与两个完整100宽模型 CUDA 随机输入在预置 `rtol=1e-4,atol=1e-5` 下通过，部署前后参数分别 IDW 2,430,117→2,427,045、IST 373,226→370,154；见 `outputs/deploy_equivalence_results.json`。这是有界一次性数值检查。第06轮曾记录 ParST_100 特定输入超差，见 `06_targeted_validation/FUSION_NUMERICAL_DIAGNOSIS.md`；本轮结果不覆盖既有异常。

## 实验性变体与其他模型

`LiPar-main/new/ST_new/STpar_new_branch.py:138,223,308,393,464,535` 定义 051/052/053 单空间支路、054 GRU支路、055 聚合器及另一 050；第6行强制导入本环境缺失的 `torchinfo`，其动态前向/参数 **NOT RUN**。主 `STtrain_new.py:11,62` 导入的是 `STpar_new.py` 的 `ParST_075`，没有证据表明 branch.py 类用于正式训练。`LiPar-main/test_model_DW.py:137`、`test_model_ST.py:137`、`test_for_all.py:69` 为测试/RepVGG实验定义，不纳入正式权重映射。原始模型其他候选文件与 BaselineModels 的内容 SHA 列在 `source_sha256_manifest.csv`，须以具体类和 checkpoint 对应，不按文件名直接归为最终实现。

原始树的其他 DW 变体 `LiPar-main/DWParNet/par_DWconv.py:15,47-59`、`par_DWconv3.py:15,47-59`、`par_DWconv4.py:15,47-59` 也定义 `ParDW`，但其 `forward` 返回单 Tensor；其他 ST 变体 `LiPar-main/STParNet/par_DW_LSTM.py:52,93-121`、`par_DW_LSTM2.py:52,93-121`、`par_DW_LSTM3.py:52,93-121` 也定义 `ParDWLSTM`，但 `forward` 返回单 Tensor。这六份文件 SHA 两两不同，且在候选早期快照中存在同名对应文件；见 `source_sha256_manifest.csv` 与 `outputs/static_audit_results.json`。当前历史训练入口导入的是返回 tuple 的 `par_DWconv2.py` / `par_DW_LSTM4.py`（`LiPar-main/DWParNet/train.py:10`、`STParNet/train_LSTM.py:11`），故不能以旧变体的单 Tensor 返回值为训练脚本辩解。具体变体训练来源仍未证实。
