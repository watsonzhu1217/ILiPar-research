# Codex Task — Round 22 C2/C4控制模型实现与Synthetic Preflight

当前分支：\`research/22-paper-claim-experiment-matrix\`
基线提交：\`d12f8e2e33425b5eb27f4085801c76a928285fbd\`

先完整阅读：
- \`00_project_control/PAPER_CLAIM_EXPERIMENT_MATRIX.md\`
- \`00_project_control/ROUND22_CORE_ABLATION_DESIGN_AND_PROTOCOL_REVIEW_20261129.md\`
- \`20_training_protocol_hardening/ROUND20_MODEL_COMPARISON_AND_ABLATION_PLAN.md\`
- \`20_training_protocol_hardening/ROUND20_FORMAL_TRAINING_PROTOCOL_PROPOSAL.md\`
- \`20_training_protocol_hardening/ROUND20_TRAINING_ENGINE_HARDENING.md\`
- \`21_formal_training_readiness/ROUND21_FINAL_GO_NO_GO.md\`
- \`21_formal_training_readiness/ROUND21_FORMAL_PROTOCOL_REVIEW_MATRIX.md\`
- \`18_independent_training_pipeline/configs/model_registry.json\`
- \`18_independent_training_pipeline/models/forward_adapters.py\`
- \`22_reparameterization_validation/REPARAMETERIZATION_VALIDATION_REPORT_20261129.md\`

## 目标

只实现两个核心消融控制模型、配对初始化和synthetic-only preflight。**不训练、不执行optimizer.step、不读取真实数据集图片、不创建正式checkpoint、不修改主模型registry。**

新增目录建议：
\`22_core_ablation/\`

建议交付：
1. \`22_core_ablation/models/ablation_models.py\`
2. \`22_core_ablation/models/ablation_factory.py\`
3. \`22_core_ablation/configs/ablation_registry.json\`
4. \`22_core_ablation/tests/test_ablation_models.py\`
5. \`22_core_ablation/scripts/run_synthetic_ablation_preflight.py\`
6. \`22_core_ablation/reports/ROUND22_ABLATION_MODEL_PREFLIGHT.md\`
7. \`22_core_ablation/reports/ablation_model_preflight.json\`

## 一、C2：IDWPar_100单分支控制模型

模型ID：\`IDWPar_100_SB\`

处理组：Round18 factory构建的\`IDWPar_100\`。
控制组：由处理组deepcopy后，把六个CBRblock替换成单分支3×3 Conv-BN-ReLU6模块。

必须保持：
- branch1/2/3的全部通道、顺序和下采样stride；
- 六个CBR位置的3×3主分支groups/padding/stride；
- 拼接层、ConvBN(512,512)、GAP、Dropout(0.5)、FC(512,5)；
- 输入、输出、adapter和分类顺序。

初始化配对：
- 每个seed先用Round18 factory创建IDWPar_100处理组；
- 深拷贝处理组；
- 对每个CBR位置，控制组单分支模块的3×3 Conv和BN从处理组\`rbr_dense\`完整复制；
- 复制BN running_mean、running_var、num_batches_tracked；
- 所有非CBR参数和buffer保持逐元素相同；
- 处理组保留1×1分支，控制组不保留、不冻结、不创建未使用的1×1参数；
- 对比前检查shared-state exact equality和initialization SHA。

六个CBR的通道为64/128/256/32/96/192，groups分别等于通道数，stride为8/4/2/2/2/2；主模型实际不启用identity BN。

预期参数（必须实测核验）：
- IDWPar_100处理组训练态：2,430,117；
- 单分支控制训练态：2,427,813（预计与DWPar注册参数相同）；
- 两者BN folding后的部署态：均预计2,427,045。
额外1×1 Conv+BN训练参数应为2,304。

单分支控制模块需要实现正确BN folding/部署转换，使继承或调用模型级\`switch_to_deploy()\`时能正常工作。不得修改历史CBR源码。

## 二、C4：ISTPar_100的LSTM控制模型

模型ID：\`ISTPar_100_LSTM\`

GRU处理组：Round18 factory构建的\`ISTPar_100\`，temporal mode必须是\`correct\`。
LSTM控制组：deepcopy GRU处理组，删除\`gru\`，新增\`nn.LSTM(input_size=9,hidden_size=32,num_layers=2,batch_first=True)\`。

必须保持：
- 三条改进空间分支及其所有通道、CBR结构；
- 空间投影ConvBN(512,64)；
- GAP、Dropout(0.5)、空间FC(64,5)；
- 时序FC(32,5)；
- HWC正确顺序\`[N,3,9,9] -> [N,27,9]\`；
- 最终logits严格为\`(spatial_logits + temporal_logits) * 0.5\`；
- 两个模型都返回有限\`[N,5]\` logits。

配对初始化：
- 每个seed先构建ISTPar_100 GRU处理组；
- deepcopy后替换循环模块；
- 所有非循环参数和buffer（包括fc1、fc2、空间分支、空间投影、BN buffers）必须与GRU处理组逐元素完全相同；
- LSTM按PyTorch默认初始化，使用隔离RNG子流和同一seed，不得扰动共享参数或DataLoader RNG；
- adapter必须因\`lstm\`属性选择LSTM路径，不能走GRU路径。

参数预期（必须实测）：
- GRU模块10,464；整网373,226；
- LSTM模块13,952；整网376,714。
MAC估算单独报告：sequence length 27时GRU循环仿射MAC约272,160/sample，LSTM约362,880/sample；注明不含elementwise门控、激活和内存操作，不把它称为完整FLOPs。

## 三、配对运行与registry

- 保持\`18_independent_training_pipeline/configs/model_registry.json\`不变。
- 新建独立ablation registry，不把控制模型加入11个主模型清单。
- C2处理组复用主IDWPar_100 run，C2只增加IDWPar_100_SB控制run。
- C4处理组复用主ISTPar_100 run，C4只增加ISTPar_100_LSTM控制run。
- 不重复训练处理组。
- 每个seed的控制模型必须绑定其处理组初始化state SHA、数据顺序seed和训练配置digest。
- main registry和V1.0矩阵不得修改。

## 四、Synthetic-only测试

只用程序生成的FP32随机输入\`[N,3,9,9]\`，至少测试batch 1/2/16：
- 两个控制模型构建与参数计数；
- 所有模型输出形状[N,5]、有限值；
- C2六个替换点的stride/groups/padding/通道正确；
- C2所有共享初始化参数和BN buffers逐元素相同；
- C2单分支中不存在1×1分支或无梯度闲置参数；
- C2单分支BN folding前后输出在固定\`rtol=1e-4, atol=1e-5\`内；
- C4所有非循环参数/buffers与GRU arm逐元素相同；
- C4只存在LSTM而无GRU，序列顺序为correct；
- C4反向传播梯度有限且非零，但绝不执行optimizer.step；
- 同一seed重复构建，模型初始化和控制映射可复现；
- 不要求C2多分支/单分支输出相同，也不要求C4 LSTM/GRU输出相同。

如需调用模型前向，使用Round18 forward adapter；不得直接调用原始历史forward中带CUDA Event/设备硬编码的路径。

## 五、no-update全量吞吐量工具（只实现，不执行真实数据遍历）

新增一个独立脚本，支持后续受控运行：
\`22_core_ablation/scripts/full_pass_throughput_probe.py\`

要求：
- 默认拒绝执行，必须显式传入\`--execute-no-update-probe\`；
- 只允许Train和Val，代码中不创建Test loader、不读取Test manifest像素、不输出Test指标；
- 对13种配置使用候选batch16/workers0/pin_memory=false；
- Train模式前向+CE+backward，绝不创建optimizer、绝不调用step；
- 记录\`optimizer_steps=0\`、\`weights_updated=false\`；
- BN running buffers可能更新，只在临时模型中运行并丢弃，不保存checkpoint；
- Val使用eval/no_grad；
- 分别记录数据加载/训练前向反向/验证耗时、samples/s、峰值CUDA allocated/reserved、CPU RSS、环境和模型SHA；
- 不得将其称为正式训练或收敛实验；
- 此脚本本轮只做synthetic tests，不执行完整309k Train和99k Val数据遍历。

## 六、禁止事项

- 不运行正式训练；
- 不创建optimizer、不调用optimizer.step；
- 不读取任何Train/Val/Test图像文件；synthetic-only模型preflight除外；
- 不访问Test像素或标签；
- 不修改历史模型源码、历史权重、Round18主registry、V1.0冻结矩阵或原始数据；
- 不创建正式训练run目录或正式checkpoint；
- 不修改论文；
- 不将候选协议标记为approved。

## 七、交付和汇报

- 执行CPU unit tests和CUDA synthetic-only preflight（如设备可用）；记录GPU环境；
- 输出Markdown和JSON报告；
- 运行前后检查主registry、历史源码、权重和冻结数据SHA不变；
- commit并push到当前研究分支；
- 不合并main；
- 汇报新控制模型参数量、共享初始化检查、synthetic输出/梯度、BN folding、registry边界和工作区状态。

完成后停止，等待Round22正式训练协议审批。