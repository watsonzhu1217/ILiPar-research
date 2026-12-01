# Codex Task — 六模型结构重参数化补充验证（不训练、不读数据集）

当前分支：\`research/22-paper-claim-experiment-matrix\`

## 背景与已有证据

先阅读以下文件，避免重复已有工作：
- \`00_project_control/PAPER_CLAIM_EXPERIMENT_MATRIX.md\`
- \`00_project_control/ACCIDENT_WORKBOOK_CONTENT_AUDIT_20261129.md\`
- \`00_project_control/REPARAMETERIZATION_EVIDENCE_REVIEW_20261129.md\`
- \`05_provenance_readiness/REPARAM_EQUIVALENCE_REPORT.md\`
- \`05_provenance_readiness/smoke_results.json\`
- \`06_targeted_validation/FUSION_NUMERICAL_DIAGNOSIS.md\`
- \`06_targeted_validation/fusion_numerical_results.json\`
- \`06_targeted_validation/fusion_bridge_results.json\`
- \`17_model_source_training_audit/ROUND17_MODEL_ARCHITECTURE_AUDIT.md\`
- \`18_independent_training_pipeline/configs/model_registry.json\`
- \`18_independent_training_pipeline/models/forward_adapters.py\`

历史结果：六个历史 checkpoint 均完成过一次默认CUDA融合比较；ISTPar_100 的随机批次曾在默认 cuDNN TF32 设置下超出 rtol=1e-4、atol=1e-5，但后续只对 ISTPar_100 关闭 TF32 做了复核并通过。现在需要把该数值设置复核扩展到六个模型，不能只重复 ISTPar_100。

## 一、目标

完成六个历史模型的补充融合数值验证，并核实部署结构、参数量、序列化和卷积运算量。此任务是只读数值审计，不是模型训练，也不是正式性能基准。

## 二、六个模型与checkpoint

严格按第18轮注册表及第05轮结果文件中的模型类、源码和checkpoint映射执行：

- IDWPar_100 / ParDW_100
- IDWPar_075 / ParDW_075
- IDWPar_050 / ParDW_050
- ISTPar_100 / ParST_100
- ISTPar_075 / ParST_075
- ISTPar_050 / ParST_050

运行前重新核对：
- 模型源码SHA-256；
- checkpoint SHA-256；
- 类名和构造参数；
- \`load_state_dict(strict=True)\` 无missing/unexpected keys；
- 训练态参数量与第18轮registry及第05轮结果一致。

若任一 SHA 不符、checkpoint 缺失或 strict load 失败，停止该模型并报告，不得替换成别的权重。

## 模型加载与前向适配要求

模型必须通过第18轮注册表对应的真实类/构造参数加载，并复用 `18_independent_training_pipeline/models/forward_adapters.py`：
- IDWPar空间模型使用 `adapt_class(base_cls, "spatial")`；
- ISTPar时序模型使用 `adapt_class(base_cls, "temporal", "correct")`；
- 使用 `forward_logits()` 或等价的适配后Tensor logits前向。

这样可避免历史模型原始forward中的CUDA Event/隐藏状态设备硬编码问题，并使ISTPar数值检查采用主协议规定的 `correct` 时序顺序。Adapter只改变前向数据组织和设备兼容性，不得改变任何参数名、权重张量或CBR实现。加载历史checkpoint后仍须strict=True。

## 三、输入设计：只用合成张量

**禁止读取任何数据集文件**，包括旧数据集 test PNG、新协议 Train/Val/Test PNG、原始CSV及manifest。不要读取任何Test像素。

对每个模型，使用以下三类确定性合成输入：
1. \`uniform_0_1\`：Uniform[0,1]，匹配ILiPar-B-C-v1.0输入张量范围；
2. \`uniform_neg1_pos1\`：Uniform[-1,1]，覆盖历史Normalize(0.5,0.5)输入范围；
3. \`normal_0_1\`：Normal(0,1)，作为数值压力输入。

随机种子：20261125、20261126、20261127。
Batch size：1、2、16。
输入形状：[N,3,9,9]，FP32，CUDA。

不根据任何模型预测结果调整输入分布、种子、容差或实验范围。

## 四、两种CUDA数值设置

对每个模型、每个输入组合分别测试：

A. 原始默认设置：
- 记录 \`torch.backends.cuda.matmul.allow_tf32\`
- 记录 \`torch.backends.cudnn.allow_tf32\`
- 记录 cuDNN 版本、deterministic、benchmark、float32_matmul_precision。

B. TF32关闭设置：
- \`torch.backends.cuda.matmul.allow_tf32 = False\`
- \`torch.backends.cudnn.allow_tf32 = False\`

必须记录原始值，并在退出时恢复。不要将关闭TF32作为隐藏默认，不要覆盖原环境设置。

容差固定：\`rtol=1e-4, atol=1e-5\`。不允许为了通过测试而放宽容差。

## 五、融合前后检查

每个模型必须先 \`eval()\`，并确认参与融合的BN均处于eval状态。不得在train mode下比较部署融合。

每个输入组合执行：
1. 计算融合前logits；
2. 捕获六个CBRblock的输入和输出；
3. 调用模型级 \`switch_to_deploy()\`；
4. 对完全相同输入计算部署后logits；
5. 对每个CBRblock，用相同的融合前输入分别计算原多分支输出与部署单卷积输出；
6. 对比模块输出和完整logits。

逐项报告：
- \`torch.allclose\`；
- 最大绝对误差；
- 最大相对误差（注明分母下限）；
- 最大归一化容差误差 \`abs(a-b)/(atol+rtol*abs(a))\`；
- 融合前后预测类别是否变化；
- 每个CBRblock的局部误差；
- 哪一层最早出现显著误差放大。

不要只看最大绝对误差来判定是否通过。

## 六、部署拓扑与checkpoint检查

每个模型还需检查：
1. 融合前CBRblock数量是否为6；
2. 融合后是否仍为6个deploy卷积；
3. \`rbr_dense\`、\`rbr_1x1\`、实际存在时的\`rbr_identity\`是否全部移除；
4. \`rbr_reparam\`是否均存在且权重、偏置有限；
5. 参数量是否与历史结果及第18轮registry一致；
6. 第二次调用\`switch_to_deploy()\`是否幂等，不能产生额外结构或输出变化；
7. 部署模型state_dict写入临时目录后，使用新建同类模型先转换deploy拓扑、再strict load该state_dict，比较round-trip前后输出；临时文件完成后清理，不覆盖历史checkpoint。

## 七、模块级补充

除六个主模型的实际depthwise CBR配置外，额外建立一个独立stride=1、groups=1、identity BN启用的CBR模块，检查identity分支融合。

明确标注：identity模块级测试只是通用公式覆盖，不代表六个主模型实际使用identity分支。

如有必要，用CPU FP64独立实现BN folding、1×1 padding和identity kernel，作为数值参考；不得把FP64参考结果混同为GPU整网性能结果。

## 八、MAC统计

使用前向hook或等价的确定性方法，分别统计融合前后：
- Conv2d MACs；
- Linear MACs；
- CBR分支单独MACs。

对ISTPar必须注明PyTorch GRU内部运算未包含在Conv2d/Linear hook统计中；除非另行实现并验证GRU MAC公式，否则不得称为完整模型FLOPs。

统计以batch=1、输入9×9为基准，说明MAC定义及乘加是否计为1 MAC。不要运行延迟基准，不要把MAC变化推断为实际速度提升。

## 九、禁止事项

- 不训练任何模型，不做optimizer step。
- 不修改历史模型源码、checkpoint、原始数据、冻结协议或V1.0矩阵。
- 不读取旧Test PNG或新协议任何Test数据。
- 不根据结果更改容差、输入范围或种子。
- 不修改论文。
- 不宣称真实ECU部署或实际延迟提升。
- 不将历史checkpoint验证说成新协议正式训练后的验证。

## 十、交付

在当前分支新增：
- \`22_reparameterization_validation/validate_six_models_reparameterization.py\`
- \`22_reparameterization_validation/results/reparameterization_validation_20261129.json\`
- \`22_reparameterization_validation/REPARAMETERIZATION_VALIDATION_REPORT_20261129.md\`

脚本必须可重复运行；若结果文件已存在，应拒绝覆盖，除非用户明确要求新run ID。

最终汇报：
1. 六个模型在两种CUDA设置下是否全部通过；
2. ISTPar_100的异常是否在统一设置下得到解释；
3. 是否存在任何CBR局部融合误差；
4. 部署拓扑和state_dict round-trip是否通过；
5. 参数量和MACs变化是多少；
6. 哪些结论仍需等新协议正式训练后复验。

完成后只提交到当前研究分支，不合并main、不启动正式训练。
