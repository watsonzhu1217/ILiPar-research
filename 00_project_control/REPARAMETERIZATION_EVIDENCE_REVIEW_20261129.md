# ILiPar 结构重参数化既有证据复核与补证计划

- 日期：2026-11-29
- 当前分支：\`research/22-paper-claim-experiment-matrix\`
- 审核基线提交：\`8e4779dc2843f36febfc3939db23ebfb71afc7d3\`
- 审核范围：IDWPar / ISTPar 六个宽度模型的 CBR 结构、既有融合数值测试、融合异常诊断、参数量变化及当前新协议适配边界。
- 性质：只读证据复核与后续验证计划；不修改历史源码、权重、数据或 V1.0 冻结表；不授权训练。

---

## 1. 核心结论

**结构重参数化的实现机制已经有较充分的源码证据，六个历史模型也已完成一次有界的模型级融合检查；但完整证据链尚未关闭。**

当前状态：
- 训练态 CBR 结构、BN folding、1×1 到 3×3 的零填充及分支求和，已由源码确认。
- 六个历史 IDWPar/ISTPar 宽度模型均完成一次随机批次和五张历史 PNG 的融合前后比较。
- 五个模型在原默认 CUDA 数值设置下两组输入均通过；ISTPar_100 的随机输入检查未通过。
- 对 ISTPar_100 的后续定向诊断表明，关闭 cuDNN TF32 后，随机和历史图像输入均通过原有容差；最早显著放大误差的位置是未融合的 \`branch3.conv5[0]\` 1×1 卷积，而不是 CBR 融合公式本身。
- 该 TF32 诊断只针对 ISTPar_100，尚未对其余五个模型进行同样设置复核。
- 既有模型权重属于历史权重，训练数据协议和完整来源尚未绑定到 ILiPar-B-C-v1.0；不能作为新协议正式训练后的部署等价性证明。
- 现阶段没有证据支持把结构重参数化描述为大幅参数压缩。它的主要作用是将训练期多分支算子转换为推理期单分支算子。

**C1 状态：PARTIALLY VALIDATED — 需要补齐六模型、统一数值设置和新协议正式权重的部署验证。**

---

## 2. 源码结构复核

### 2.1 CBRblock 的训练态与部署态

源码：
- \`LiPar-main/new/DW_new/DWpar_new.py\`
- \`LiPar-main/new/ST_new/STpar_new.py\`

两份文件的 CBRblock 实现一致，关键代码位置：
- 初始化：DW 第31—54行；ST 第32—55行；
- 前向：DW 第55—71行；ST 第56—72行；
- 等效核与偏置：DW 第73—111行；ST 第74—112行；
- 部署转换：DW 第113—132行；ST 第114—133行。

训练态包含：
1. 3×3 Conv + BN；
2. 1×1 Conv + BN；
3. 当且仅当输入输出通道相同且 stride=1 时，增加 identity BN；
4. 分支相加后执行 ReLU6。

部署态：
1. 将每个 Conv-BN 分支中的 BN running statistics 折叠进卷积核和偏置；
2. 将 1×1 等效核在空间维度零填充到 3×3；
3. 在存在 identity 分支时构造中心为1的等效 identity 卷积核；
4. 将各分支等效核和偏置求和；
5. 创建单个带 bias 的 3×3 Conv2d，保留 ReLU6，删除训练分支。

融合等价性依赖**固定的 eval-mode BN running mean/variance**。训练态 batch statistics 下不能直接将该转换解释为相同映射。正式验证必须先执行 \`model.eval()\`，并核实所有相关 BN 均处于 eval 状态。

### 2.2 六个主模型的真实 CBR 配置

六个 IDWPar/ISTPar 模型均包含六个 CBRblock，分布为：
- branch1：1个；
- branch2：2个；
- branch3：3个。

所有主模型 CBR 均为 depthwise 分组卷积，且 stride 分别属于 8、4、2；没有任何主模型 CBR 实际启用 identity BN 分支。

因此：
- 论文可以介绍 identity 分支作为 CBRblock 的一般适用条件；
- 但不能暗示六个正式模型实际使用了 identity 分支；
- 当前主模型实际融合的是 3×3 depthwise Conv-BN 与 1×1 depthwise Conv-BN 两条分支。

### 2.3 结构重参数化与宽度缩放的职责必须分开

结构重参数化改变训练期和推理期的计算图，不是主要参数规模压缩来源。宽度缩放改变多个空间分支的通道维度，才是模型规模显著下降的主要来源。

---

## 3. 已有融合数值证据

### 3.1 第05轮：六个历史模型的有界检查

来源：
- \`05_provenance_readiness/IMPROVED_MODEL_SMOKE_REPORT.md\`
- \`05_provenance_readiness/smoke_results.json\`
- \`05_provenance_readiness/improved_model_probe.py\`

环境：Python 3.11.9、PyTorch 2.7.1+cu128、CUDA 12.8、RTX 5060 Laptop GPU。
容差：\`rtol=1e-4, atol=1e-5\`。
模型：六个历史 checkpoint，均通过 \`weights_only=True\` 和 \`strict=True\` 加载。
每个模型包含六个 CBRblock，转换后均检测到六个 deploy block。

| 模型 | 训练态参数 | 部署态参数 | 参数减少 | 减少比例 | 随机批次最大绝对误差 | 五张历史 PNG 最大绝对误差 | 默认设置结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| IDWPar_100 | 2,430,117 | 2,427,045 | 3,072 | 0.1264% | 5.96e-8 | 1.979e-4 | 两组通过 |
| IDWPar_075 | 1,370,045 | 1,367,741 | 2,304 | 0.1682% | 2.861e-5 | 7.463e-5 | 两组通过 |
| IDWPar_050 | 611,669 | 610,133 | 1,536 | 0.2511% | 0 | 4.768e-7 | 两组通过 |
| ISTPar_100 | 373,226 | 370,154 | 3,072 | 0.8231% | 1.798e-4 | 1.307e-4 | 随机输入未通过；真实图像通过 |
| ISTPar_075 | 272,514 | 270,210 | 2,304 | 0.8455% | 4.768e-7 | 1.526e-5 | 两组通过 |
| ISTPar_050 | 178,586 | 177,050 | 1,536 | 0.8601% | 1.478e-5 | 1.144e-5 | 两组通过 |

注：
- 最大绝对误差不是独立的通过判据；正式判据为逐元素 \`torch.allclose(rtol=1e-4, atol=1e-5)\`。
- IDWPar_100 的真实 PNG 最大绝对误差为 1.979e-4，但其相对容差项使逐元素比较仍然通过。
- 上述五张 PNG 来自旧目录 \`LiPar-main/DataProcessing/data_sequential_img/test/\`，不是新冻结协议 ILiPar-B-C-v1.0 的正式 Test 结果。该历史检查只可作为既有数值诊断记录，不得写成新协议测试证据。
- 历史 checkpoint 的完整训练来源、数据协议和训练参数尚未全部建立可信 provenance。

### 3.2 第06轮：ISTPar_100 定向诊断

来源：
- \`06_targeted_validation/FUSION_NUMERICAL_DIAGNOSIS.md\`
- \`06_targeted_validation/fusion_numerical_results.json\`
- \`06_targeted_validation/fusion_bridge_results.json\`
- \`06_targeted_validation/fusion_numerical_probe.py\`
- \`06_targeted_validation/fusion_bridge_probe.py\`

固定容差仍为 \`rtol=1e-4, atol=1e-5\`。同一历史权重、相同输入、同一模型，仅改变 TF32 设置。

| 数值设置 | 输入 | 最大绝对误差 | 最大归一化容差误差 | 逐元素结论 |
|---|---|---:|---:|---|
| CUDA 默认 | 随机批次 | 1.797676e-4 | 3.711 | 未通过 |
| CUDA 默认 | 五张历史 PNG | 1.306534e-4 | 0.612 | 通过 |
| 关闭 TF32 | 随机批次 | 1.192093e-5 | 0.190 | 通过 |
| 关闭 TF32 | 五张历史 PNG | 1.335144e-5 | 0.030 | 通过 |

定向层级诊断发现：
- branch3.conv2 与 branch3.conv4 的 CBR 局部融合误差均在原定容差内；
- 最早出现显著误差放大的是未融合的 \`branch3.conv5[0]\` 1×1 Conv2d；
- 在默认 CUDA 设置下，该层输出最大差为 3.77e-4；
- 关闭 cuDNN TF32 后，该层输出最大差降至 1.43e-6；
- 同一融合前输入下，部署 CBRblock 与原 CBRblock 的局部输出比较通过；
- 独立 CPU FP64 计算的手工融合结果与原 CBRblock 输出局部差约为 1.3e-15—2.7e-15。

**解释边界：**运行证据支持该异常与默认 CUDA/cuDNN TF32 数值路径和特定输入相关；尚不能断言具体底层 cuDNN 算法，也不能由一个模型、两组输入证明所有设备和输入域均等价。没有证据支持放宽容差或修改历史融合公式。

### 3.3 第17轮部署输出的范围

\`17_model_source_training_audit/outputs/deploy_equivalence_results.json\`只覆盖两个完整100宽模型，以及两个独立 CBR 模块配置；它不能替代第05轮六模型测试，也不能替代后续统一数值设置下的六模型复核。

---

## 4. 参数与计算效率的解释边界

### 4.1 参数量

六个模型融合前后的参数量差异仅为 1,536—3,072 个参数，按各自训练态参数量计算，减少比例约为 0.13%—0.86%。

因此，论文不应声称结构重参数化是模型大幅参数压缩的来源。参数量与存储规模的主要下降应归因于宽度缩放；GRU相对LSTM的参数差异应由独立对照支撑。

### 4.2 卷积 MACs 的初步结构估算

依据 9×9 输入、六个 CBR 的通道数与输出空间尺寸，对 Conv2d 运算量进行结构级估算（每个乘加计为1 MAC，不含 BN、激活、Linear、GRU、内存访问及 kernel launch）：

| 宽度 | IDWPar 训练态 Conv MACs | IDWPar 部署态 Conv MACs | IDWPar Conv MAC 减少 | ISTPar 训练态 Conv MACs | ISTPar 部署态 Conv MACs | ISTPar Conv MAC 减少 |
|---|---:|---:|---:|---:|---:|---:|
| 100 | 10,077,856 | 10,072,992 | 0.0483% | 1,820,320 | 1,815,456 | 0.2672% |
| 075 | 5,688,120 | 5,684,472 | 0.0641% | 1,264,440 | 1,260,792 | 0.2885% |
| 050 | 2,545,232 | 2,542,800 | 0.0956% | 775,760 | 773,328 | 0.3135% |

这些数值是按源码结构和特征图尺寸计算的**静态估算**，尚未由运行工具复核；正式报告必须由 Codex 的逐层 hook/算子计数重新验证。它们提示：CBR内部的分支卷积 MACs 可下降，但相对整网 Conv MACs 的变化可能很小。因此，结构重参数化的首要证据仍应是训练/推理拓扑转换与数值等价，实际延迟收益必须另行测量，不能由参数量或上述估算直接推断。

---

## 5. 论文主张的当前处理意见

| 主张 | 当前判断 | 写作边界 |
|---|---|---|
| CBR训练态包含多分支 | 源码已证实 | 可准确描述3×3与1×1 Conv-BN分支 |
| 融合后转为单分支 | 源码与既有运行已证实 | 需说明固定eval BN统计与浮点容差 |
| 六个模型均可部署转换 | 既有脚本显示转换成功 | 仍需补充统一TF32设置和deploy checkpoint round-trip |
| 融合前后严格等价 | 不能无条件声称 | 应限定为预设数值容差内；ISTPar_100曾有环境相关异常 |
| 重参数化大幅减少参数量 | 不成立 | 参数减少仅0.13%—0.86%，不可与宽度缩放收益混淆 |
| 重参数化显著降低整网MACs | 证据不足 | 结构估算显示整网Conv MAC变化很小，需复核 |
| 重参数化显著提升实际速度 | 尚无证据 | 必须使用统一CPU/GPU基准测量，且报告环境和延迟分布 |
| 多分支训练带来学习收益 | 尚未证实 | 需要C2：同一IDWPar空间骨干的多分支/单分支训练对照 |

---

## 6. 后续补证计划（不启动正式训练）

在正式训练前，使用历史六个 checkpoint 做一次边界清晰的数值补证：

1. 严格核对六个历史 checkpoint SHA-256、模型源码 SHA、类名、参数量与 state_dict strict-load。
2. 六个模型均在 CUDA FP32 下测试；记录默认数值设置，并额外统一关闭 \`torch.backends.cuda.matmul.allow_tf32\` 与 \`torch.backends.cudnn.allow_tf32\` 的结果。
3. 仅使用确定性合成输入，不读取任何数据集 PNG、CSV、Train、Val 或 Test：
   - Uniform[0,1]：匹配新协议图像张量范围；
   - Uniform[-1,1]：覆盖历史 Normalize(0.5,0.5) 输入范围；
   - Normal(0,1)：数值压力输入。
4. 使用预注册随机种子和 batch size（建议 seeds=20261125/20261126/20261127，batch=1/2/16），记录每个模型、每种输入和每种数值设置的逐元素 allclose、最大绝对误差、最大归一化容差误差及预测类别变化数。
5. 对六个 CBRblock逐块挂钩，比较相同融合前输入下的原分支输出与部署单卷积输出；区分局部融合误差与后续算子误差放大。
6. 检查融合前后 CBR 数量、deploy 标记、训练分支是否全部移除、参数量、state_dict 键和非有限值。
7. 检查 \`switch_to_deploy()\` 重复调用的幂等性。
8. 对部署模型执行临时 state_dict 保存—重新构建deploy拓扑—strict load—输出复核，不覆盖历史 checkpoint。
9. 以逐层 hook 重新计算 Conv2d/Linear MACs；ISTPar 的 GRU 运算须单独标注，不能遗漏后把结果称为整网 FLOPs。
10. 对通用 stride=1 identity CBR 做独立模块级检查，但明确它不属于六个主模型的实际配置。
11. 输出完整 JSON 和 Markdown；不修改历史源码、checkpoint、数据集或V1.0冻结表。

本轮补证仍不能替代正式训练后对新协议 checkpoint 的部署验证。正式训练完成后，六个最终 checkpoint 必须再次执行相同的融合验证；只使用冻结的 Val 子集或合成输入，Test 必须保持封存直至单独授权。

---

## 7. 与整体研究计划的衔接

- 事故Excel审计已完成：当前论文中的事故率数值、IV-D仿真结果及道路安全效果主张不再作为有效证据。正文重构时删除未经验证的事故率表格和因果性结论；如需保留应用意义，可改为简短的“Implications for In-Vehicle Security and Intelligent Transportation”讨论，只基于实际IDS结果，不声称已验证交通事故率下降。
- 多ECU：当前历史源码只能支持资源指标和单个分支/候选ECU判定的算法草案，缺少完整多ECU调度与仿真；不作为核心贡献，若不补完整仿真则从当前稿件移除，并同步清理系统图与引言中的对应主张。
- 结构重参数化：完成本报告所列六模型数值补证；正式训练后再复验新权重。
- C2多分支/单分支训练对照、C4同一空间骨干LSTM/GRU对照，仍是需要正式设计的独立训练实验。
- 之后进入 Round 22 — Formal Training Protocol Finalisation：审核第20/21轮候选超参数、主实验与储备实验预算、早停、随机种子、Test解封门槛；在获得用户明确授权前，不启动正式训练。

**本报告不修改V1.0冻结矩阵，不改变五分类任务、ILiPar-B-C-v1.0数据协议或三项核心贡献。**
