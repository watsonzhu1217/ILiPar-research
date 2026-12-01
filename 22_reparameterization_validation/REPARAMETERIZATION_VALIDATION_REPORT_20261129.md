# 六模型结构重参数化补充验证（2026-11-29）

## 结论

**六模型的部署拓扑、等效核/偏置写入、严格 checkpoint 回读和逐 CBRblock 局部融合均通过；完整 logits 未在全部预设合成输入上通过固定容差。**默认 CUDA 设置下通过 140/162 组，关闭 TF32 后通过 161/162 组。唯一在关闭 TF32 后仍超差的是 IDWPar_050 的 `normal_0_1`、种子 `20261127`、batch 16：最大归一化容差误差 **1.1154**，最大绝对误差 `1.3351e-5`，预测类别未变。所有 23 组完整 logits 超差均未通过调宽容差或改变输入来消除。详见结果 JSON `modes[].models[].cases[]`。

这是对**六份历史 checkpoint**的合成输入数值审计，不是新协议权重的验证、真实数据准确率、实际推理速度或 ECU 部署证明。新协议正式训练后仍须对最终 checkpoint 复验。

## 执行范围与依据

- 任务书：`00_project_control/CODEX_TASK_REPARAMETERIZATION_VALIDATION_20261129.md`；既有证据：`00_project_control/REPARAMETERIZATION_EVIDENCE_REVIEW_20261129.md`、`05_provenance_readiness/REPARAM_EQUIVALENCE_REPORT.md`、`06_targeted_validation/FUSION_NUMERICAL_DIAGNOSIS.md`。
- 独立脚本：`22_reparameterization_validation/validate_six_models_reparameterization.py`。实际命令：`& '.\.venv-ilipar-dw\Scripts\python.exe' -B '22_reparameterization_validation/validate_six_models_reparameterization.py'`。结果：`22_reparameterization_validation/results/reparameterization_validation_20261129.json`。脚本对已有结果路径使用独占创建，拒绝覆盖；新运行须提供新的 `--output` 路径。
- 执行时 Git HEAD 为 `8e4779dc2843f36febfc3939db23ebfb71afc7d3`；随后只将当前分支快进到远端任务书提交 `7230d4f4e255332f631783be7a355918577615c6`，未修改模型、adapter、权重或本次结果。结果 JSON 保存执行时 HEAD 和 adapter/registry/source/checkpoint SHA，便于核对这一区别。
- Python 3.11.9；PyTorch `2.7.1+cu128`；CUDA runtime 12.8；`NVIDIA GeForce RTX 5060 Laptop GPU`。执行耗时约 9.29 秒，为整个审计脚本耗时，**不是延迟基准**。结果 JSON 的 `settings_original`、`modes[].settings` 和 `settings_restored=true` 记录开关。
- 每模型每设置固定遍历三种合成分布 `Uniform[0,1]`、`Uniform[-1,1]`、`Normal(0,1)` × 三个种子 `20261125/26/27` × batch `1/2/16`，共 27 组；六模型、两设置共 **324 组**。输入全部为程序生成的 FP32 `[N,3,9,9]` CUDA Tensor。**未读取任何历史或新协议图片、CSV、manifest、Train/Val/Test 数据。**
- 预设容差 `rtol=1e-4, atol=1e-5`。最大相对误差使用 `max(|融合前值|,1e-8)` 作为分母；归一化容差误差为 `|前−后|/(1e-5+1e-4×|前|)`。通过判据是逐元素 `torch.allclose`，不是单独的最大绝对误差。

## 模型身份、严格加载与前向适配

模型类、构造参数及训练态参数量取自 `18_independent_training_pipeline/configs/model_registry.json`；源码 SHA 与六个权重 SHA 均在运行前按注册表及 `05_provenance_readiness/smoke_results.json` 核对一致。全部通过 `torch.load(weights_only=True)`、`load_state_dict(strict=True)`，`missing_keys=[]`、`unexpected_keys=[]`。脚本 `audit_model()` 保存完整路径、SHA、checkpoint 键数和严格加载结果到 JSON。

| 模型／实际类 | 历史源码 | checkpoint SHA-256 |
| --- | --- | --- |
| IDWPar_100／`ParDW_100` | `LiPar-main/new/DW_new/DWpar_new.py` | `8895eafa7cb916bf4ab59bcf6764892cba5a76cd8a12882483618ef520861b16` |
| IDWPar_075／`ParDW_075` | 同上 | `cae8e1ca8d94d578283589ad9b3cdc872d30e53fec1b52c7ca8b047bd8812fd3` |
| IDWPar_050／`ParDW_050` | 同上 | `faf5d33c52f4c05c5e7264d5cd17f5858bd323ea908c2810de66037e5ae5e1f0` |
| ISTPar_100／`ParST_100` | `LiPar-main/new/ST_new/STpar_new.py` | `d5be4d1f3802156dfee7de051b0363974230ff977d09f46d9f44c59475acd970` |
| ISTPar_075／`ParST_075` | 同上 | `6eb4ad2959c1e965f713e2254bf068f2d439fd16793b2221cb9e8ef8daeb90ee` |
| ISTPar_050／`ParST_050` | 同上 | `07fe548fcfd08f47f1e8953c7976dfd03cdd666be41587e195803046c7e03438` |

DW 源码 SHA 为 `50f50a68563c014083e68c09888bf1d1ef715e9d8e1e84f46a830cb79bbeb148`，ST 源码 SHA 为 `d65b08f3f47df4277fc4bbe1ab928ce33b5bc5596b85dd0205b4b1e27374175f`。第18轮 adapter SHA 为 `e657ca6a59e570680b4c7f7ecbb6d53ce9af48790b08b6e2a95c8cdace97ce3d`。空间模型使用 `adapt_class(base_cls,"spatial")`，时序模型使用 `adapt_class(base_cls,"temporal","correct")`，全部通过 `forward_logits()` 获取 `[N,5]` 有限 logits；见 `18_independent_training_pipeline/models/forward_adapters.py` 的 `adapt_class()`、`image_to_sequence()`、`forward_logits()`。历史模型的参数名、权重和 CBR 实现未更改。

## CUDA 设置与完整 logits 结果

原始默认值：`cuda.matmul.allow_tf32=False`、`cudnn.allow_tf32=True`、cuDNN `90701`、`deterministic=False`、`benchmark=False`、`float32_matmul_precision='highest'`。第二组只显式置两个 TF32 开关为 False；实际改变的是 cuDNN 开关。退出时恢复原设置。两组均在 `eval()` 下执行，参与融合的所有 BN 均为 eval。

| 模型 | 默认 CUDA：通过/27，最大归一化误差 | 关闭 TF32：通过/27，最大归一化误差 | 两设置预测类别变化 |
| --- | ---: | ---: | ---: |
| IDWPar_100 | 23/27；1.4151 | 27/27；0.1169 | 0 |
| IDWPar_075 | 26/27；3.1440 | 27/27；0.4309 | 0 |
| IDWPar_050 | 21/27；14.3521 | **26/27；1.1154** | 0 |
| ISTPar_100 | 23/27；1.7635 | 27/27；0.6067 | 0 |
| ISTPar_075 | 23/27；8.2794 | 27/27；0.3479 | 0 |
| ISTPar_050 | 24/27；2.5375 | 27/27；0.7613 | 0 |

全部 324 组中 **301 组通过、23 组未通过**，其中默认 CUDA 22 组、关闭 TF32 1 组。每一失败组合的分布、种子、batch、最大误差、预测变化和第一处共同层超差，均在 JSON `cases[]` 中逐项保存。第05/06轮 ISTPar_100 的默认 CUDA 异常在本次更广的预设合成范围内再次出现；关闭 TF32 后该模型 27/27 通过。这支持 TF32 数值路径相关性，但这次采用第18轮 `correct` 时序顺序，不能把本次组合与历史旧前向的单一随机批次当作完全相同的实验。IDWPar_050 关闭 TF32 后仍有一例轻微超差，因此**不能宣称统一关闭 TF32 已使六模型完整 logits 全部等价**。

## CBR 局部误差与最早放大层

每模型六个 CBR，共 `6模型×2设置×27输入×6块 = 1,944` 次“把部署块作用于同一融合前块输入”的局部比较，**全部通过**固定容差。每个模型最大局部归一化误差为 0.075–0.119，均低于 1；具体到每块每输入见 JSON `cases[].cbr[].same_prefusion_input`。等效核与偏置均有限，部署权重/偏置与转换前计算值逐元素相同。主模型六个 CBR 均为 depthwise、stride 为 2/4/8，不启用 identity BN；源码条件见 `DWpar_new.py:47-53`、`STpar_new.py:48-54`。

对完整 logits 失败组合，脚本同时记录六块在整网传播中的输入/输出误差，并按真实前向 hook 顺序寻找**两种拓扑都存在的第一处超差层**。默认 CUDA 的典型位置是 `branch2.conv3.0`、`branch3.conv3.0`、`branch3.conv5.0` 或共同卷积 `conv.0`；这些是未被 CBR 融合替换的卷积。对应源码为 DW `DWpar_new.py:146,153,155,159`／`:216,223,225,229`／`:290,297,299,303`，ST `STpar_new.py:153,160,162,166`／`:238,245,247,251`／`:322,329,331,335`，具体取决于宽度。第06轮 ISTPar_100 定向报告也曾定位 `branch3.conv5[0]`；本次结果扩大了输入范围，**不能认定所有模型、所有失败都始于同一层**。

关闭 TF32 后唯一失败组合为 IDWPar_050 的 `Normal(0,1)`、种子 `20261127`、batch 16；`conv.0` 是最早共同层超差处，其最大归一化误差 2.8415，最终 logits 为 1.1154。该组合的六个 CBR 相同输入局部误差及整网传播中的 CBR 输出均在容差内。证据支持小上游误差在后续算子放大；并**未证明**融合公式有缺陷，也未确定底层 cuDNN 算法。

另用独立的 `stride=1, groups=1, in=out=4` CBR 模块覆盖通用 identity BN 公式：默认与关闭 TF32 均通过，最大归一化误差 0.00892；仅是公式覆盖，**不代表六个主模型实际含 identity 分支**。见 JSON `modes[].generic_identity_cbr`。

## 部署拓扑、序列化与参数量

每模型转换前有六个 CBR、各含 3×3 Conv-BN 与 1×1 Conv-BN；转换后保留六个 `rbr_reparam` 带偏置卷积，旧 `rbr_dense`、`rbr_1x1` 与 `rbr_identity` 属性全部移除，权重与偏置有限。模型级 `switch_to_deploy()` 第二次调用后 state_dict 和测试 logits **逐元素完全不变**。部署 state_dict 写入临时目录、重新构造相同 adapter 类并先建立 deploy 拓扑，再 `weights_only=True`、`strict=True` 读取；十二次模型×设置 round-trip 输出完全相同，临时文件自动清理，未保存到历史权重目录。结果 JSON 保留每次临时 checkpoint 的大小和 SHA。

| 模型 | 训练态参数 → 部署态参数 | 减少 | Conv2d MACs，训练态 → 部署态 | Linear MACs | CBR 分支 MACs，训练态 → 部署态 |
| --- | ---: | ---: | ---: | ---: | ---: |
| IDWPar_100 | 2,430,117 → 2,427,045 | 3,072（0.126%） | 10,077,856 → 10,072,992 | 2,560 → 2,560 | 48,640 → 43,776 |
| IDWPar_075 | 1,370,045 → 1,367,741 | 2,304（0.168%） | 5,688,120 → 5,684,472 | 1,920 → 1,920 | 36,480 → 32,832 |
| IDWPar_050 | 611,669 → 610,133 | 1,536（0.251%） | 2,545,232 → 2,542,800 | 1,280 → 1,280 | 24,320 → 21,888 |
| ISTPar_100 | 373,226 → 370,154 | 3,072（0.823%） | 1,820,320 → 1,815,456 | 480 → 480 | 48,640 → 43,776 |
| ISTPar_075 | 272,514 → 270,210 | 2,304（0.845%） | 1,264,440 → 1,260,792 | 480 → 480 | 36,480 → 32,832 |
| ISTPar_050 | 178,586 → 177,050 | 1,536（0.860%） | 775,760 → 773,328 | 480 → 480 | 24,320 → 21,888 |

MACs 由真实前向的 `nn.Conv2d`、`nn.Linear` hook 按 batch=1、`[1,3,9,9]` 统计；**一次乘法加一次累加计为 1 MAC**。CBR 列是包含于 Conv2d 总量中的分支卷积，不应再次相加。BN、激活、池化、内存访问和 **PyTorch GRU 内部运算未计入**；因此 ISTPar 表中值不是整网 FLOPs。两设置下计数一致，逐层值见 JSON `macs_before/after.layer_macs`。不能由小幅 MAC 或参数变化推断实际延迟提升；本次没有做延迟基准。

## 研究边界与后续决策

- 当前结果支持“eval 模式下 CBR 多分支可转换为单卷积且局部融合通过本轮容差”；**不支持**“六个完整模型在默认 CUDA 下所有预设输入都严格等价”，也不支持“关闭 TF32 后六个完整模型全部通过”。
- 参数降低仅 1,536–3,072，不能把宽度缩放造成的规模变化归功于结构重参数化。
- 23 组完整 logits 超差未改变本轮预测类别，但不能据此宣布任意输入或任意硬件的分类结果恒定。
- 历史 checkpoint 与 `ILiPar-B-C-v1.0` 正式训练权重不是一回事。新协议模型完成正式训练后，需按预先固定容差重新验证部署转换，并另行设计真实硬件延迟测量；**本轮不训练、不读 Test、不修改论文**。

## Unresolved Questions

- IDWPar_050 在关闭 TF32 后的单个超差组合，在其他 GPU/cuDNN 版本是否重现？本轮只记录 RTX 5060 Laptop GPU 的结果。
- 默认 CUDA 的卷积具体选用何种 cuDNN 算法？仅记录公开数值开关和版本，没有对底层 kernel 作追踪。
- 新协议正式训练后的六个最终 checkpoint 是否具有相同的融合数值行为？目前尚无此类权重。
