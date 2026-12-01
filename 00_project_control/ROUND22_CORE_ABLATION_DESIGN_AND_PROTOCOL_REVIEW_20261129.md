# Round 22 — 核心消融模型设计与正式训练协议审查

- 日期：2026-11-29
- 基线分支：\`research/22-paper-claim-experiment-matrix\`
- 基线提交：\`d12f8e2e33425b5eb27f4085801c76a928285fbd\`
- 依据：\`PAPER_CLAIM_EXPERIMENT_MATRIX.md\` V1.0、Round 20训练协议/消融方案、Round 21正式训练预检、Round 22历史事故审计和六模型重参数化验证。
- 状态：**设计审查完成；候选方案待用户批准；正式训练未授权。**
- 本轮边界：只确定C2/C4控制模型、配对初始化、训练预算和下一阶段工程任务；不训练、不读取Test、不修改历史模型源码/权重/冻结数据。

---

## 1. Round 22的目标与决策

当前11个注册模型足以开展统一主比较，但其中两个关键机制尚不能通过现有模型对比单独归因：

- C2：IDWPar的多分支CBR训练结构是否带来可重复的学习收益？
- C4：ISTPar中的GRU相对LSTM是否带来可测量的性能—复杂度权衡？

因此，正式训练应保持11个主模型不变，另增加两个严格控制模型：
1. \`IDWPar_100_SB\`：IDWPar_100的单分支3×3 Conv-BN控制模型；
2. \`ISTPar_100_LSTM\`：与ISTPar_100完全共享空间结构和分类融合，仅将GRU替换为LSTM。

C2处理组复用主实验的IDWPar_100；C4的GRU处理组复用主实验的ISTPar_100。**不重复训练这两个处理组**。因此正式比较共13种模型配置（11主模型+2控制模型），每种3个种子时共39个model-seed运行。

本轮不修改V1.0冻结表和Round 18主模型注册表；两个控制模型使用独立的ablation registry和独立run identity。

---

## 2. C2：多分支CBR训练结构的单因素消融

### 2.1 科学问题

IDWPar_100的每个CBRblock由3×3 Conv-BN与1×1 Conv-BN两条分支并行计算，逐元素相加后通过ReLU6。训练后，两个分支可融合为单个3×3卷积。

C2要回答的不是“IDWPar是否优于DWPar”这一整包架构问题，而是：

**在相同IDWPar_100三分支空间网络中，训练期额外的1×1 Conv-BN分支是否带来可重复的学习收益？**

### 2.2 实验组和控制组

| 项目 | C2处理组 | C2控制组 |
|---|---|---|
| 模型ID | \`IDWPar_100\` | \`IDWPar_100_SB\` |
| 六个下采样模块 | 3×3 Conv-BN + 1×1 Conv-BN，求和后ReLU6 | 单个3×3 Conv-BN后ReLU6 |
| 通道、stride、groups、padding | 原始IDWPar_100 | 与处理组完全一致 |
| 三条空间支路及拼接 | 完全一致 | 完全一致 |
| 拼接后Conv、GAP、Dropout、FC | 完全一致 | 完全一致 |
| 输入/标签/数据划分 | ILiPar-B-C-v1.0 | 相同 |
| 优化器、Loss、训练预算、选模 | 相同 | 相同 |

六个CBR位置分别是：
- branch1.conv2：64通道，depthwise，stride 8；
- branch2.conv2：128通道，depthwise，stride 4；
- branch2.conv4：256通道，depthwise，stride 2；
- branch3.conv2：32通道，depthwise，stride 2；
- branch3.conv4：96通道，depthwise，stride 2；
- branch3.conv6：192通道，depthwise，stride 2。

六个位置均不满足identity BN启用条件，因此控制模型不需要identity分支。

### 2.3 配对初始化：必须严格落实

仅使用相同随机种子不够，因为多分支模型多创建了六个1×1分支，随机数消耗顺序不同，会使后续共享层的默认初始化错位。

每个seed按以下顺序构建：
1. 按正式主实验的默认初始化策略构建IDWPar_100处理组；
2. 深拷贝处理组得到控制组；
3. 将控制组六个CBRblock替换为单分支3×3 Conv-BN-ReLU6模块；
4. 对每个位置，将处理组CBR的\`rbr_dense.conv\`和\`rbr_dense.bn\`完整复制到控制组对应3×3 Conv-BN，包括BN running_mean、running_var和num_batches_tracked；
5. 所有非CBR共享参数和buffer保持逐元素相同；
6. 处理组保留1×1分支，控制组不创建、不保留该分支；
7. 分别计算初始化state SHA和共享参数一致性检查。

控制组不得保留不参与前向的1×1参数，也不得通过冻结1×1分支来冒充单分支控制。

这样每个seed下，两个模型的共同空间参数、分类头和3×3主分支初始化一致，唯一结构干预是训练期是否存在额外1×1分支。

### 2.4 与DWPar的关系及参数预期

源码审查表明，DWPar的六个下采样位置本身就是单分支3×3 Conv-BN-ReLU6，通道和后续结构与IDWPar_100对应。因此，\`IDWPar_100_SB\`在结构上应与DWPar等价，但**不能直接复用普通DWPar主实验run作为C2控制**：普通DWPar默认初始化并非与IDWPar_100的3×3主分支配对。

根据六个CBR的输出通道总和：
\`64+128+256+32+96+192 = 768\`

每个1×1 depthwise Conv及其BN的可训练参数为每通道3个，额外参数预期：
\`3 × 768 = 2,304\`

预期参数量（必须由实际模型实例验证）：

| 状态 | IDWPar_100多分支 | IDWPar_100_SB单分支 |
|---|---:|---:|
| 训练态参数 | 2,430,117 | 2,427,813 |
| BN折叠后的部署态参数 | 2,427,045 | 2,427,045 |

控制组训练态参数量预计与主注册表DWPar一致。两组部署态均折叠为单个3×3 Conv+Bias；这使得C2可以比较训练期参数化策略，而不把额外推理分支保留为部署负担。

已有Round 22六模型hook统计给出IDWPar_100训练态Conv2d MACs为10,077,856，融合后为10,072,992；C2单分支控制的预期Conv2d MACs应等于10,072,992。差异约4,864 MAC/sample（约0.0483%）。Codex必须用实际控制模型hook重新核验，不能直接把预期数写成实测。

### 2.5 C2报告指标与解释边界

主指标：
- Val Macro-F1；
- 每个seed的处理组—控制组配对差值；
- 三个seed分别报告及均值、标准差。

辅助指标：
- Val loss、Accuracy、Macro Precision/Recall；
- 五类Precision/Recall/F1、Normal FPR；
- Train/Val loss与Macro-F1逐Epoch曲线；
- 最佳Epoch、停止Epoch；
- 训练态/部署态参数、Conv2d MACs、模型文件字节数；
- 完整训练耗时和统一口径的部署推理延迟（延迟须在独立性能测量阶段完成）。

三种可能结论：
1. 多分支在三个seed上呈一致且有实际意义的Val收益：支持“辅助分支有助于训练期特征学习”的有限主张；
2. 指标差异小或方向不一致：不声称多分支提高精度，只保留“可融合的训练期多分支参数化/部署拓扑转换”；
3. 单分支更好：如实报告，不得强行将多分支解释成性能优势。

三个seed不足以支持强统计显著性结论。不得只报告最佳seed或单次峰值。

---

## 3. C4：同一时空骨干下的LSTM—GRU单因素对照

### 3.1 科学问题

当前STPar与ISTPar同时改变空间支路和循环单元，不能把两者差异归因于GRU。

C4只比较：
**在相同的改进空间特征提取器、相同的时序输入、相同的分类融合下，GRU和LSTM各自的检测性能与复杂度如何？**

### 3.2 两个对照臂

| 项目 | GRU处理组 | LSTM控制组 |
|---|---|---|
| 模型ID | \`ISTPar_100\` | \`ISTPar_100_LSTM\` |
| 三条空间支路 | IDWPar_100宽度1.00的同一结构 | 完全一致 |
| 空间投影 | ConvBN(512,64) | 完全一致 |
| GAP/Dropout | GAP、Dropout(0.5) | 完全一致 |
| 空间分类头 | FC 64→5 | 完全一致 |
| 时序输入 | \`correct\` HWC顺序重构为[N,27,9] | 完全一致 |
| 循环输入/隐藏/层数 | 9/32/2 | 完全一致 |
| 循环模块 | 2层GRU，batch_first=True | 2层LSTM，batch_first=True |
| 时序分类头 | FC 32→5 | 完全一致 |
| 融合 | (spatial_logits + temporal_logits)/2 | 完全一致 |

这里的“同一IDWPar空间特征提取器”指三条改进空间分支及其CBR/通道配置；两臂共同采用ISTPar当前的512→64空间投影与双logit平均融合。不得把它描述成IDWPar_100原本512→512分类头未经改变地接入时序模型。

GRU处理组直接复用主实验ISTPar_100；新增LSTM控制模型仅替换循环单元，不能改变空间分支、投影、分类头或logit平均方式。

### 3.3 配对初始化

每个seed：
1. 按主实验默认初始化构建ISTPar_100 GRU模型；
2. 深拷贝该模型作为LSTM控制的基础；
3. 删除控制模型的GRU模块，创建\`nn.LSTM(input_size=9, hidden_size=32, num_layers=2, batch_first=True)\`；
4. LSTM按PyTorch默认初始化规则初始化，使用该seed的隔离RNG子流；不得影响共享模块和DataLoader RNG；
5. 所有非循环模块（包括fc1、fc2、空间分支、空间投影和BN buffers）与GRU臂逐元素相同；
6. adapter必须识别控制模型中的\`lstm\`属性，按相同\`correct\`顺序形成[N,27,9]输入，并提供有限[N,5] logits。

不允许用旧STPar的空间支路作为LSTM控制，也不允许对一个模型使用historical时序排列、另一个使用correct排列。

### 3.4 复杂度预期

对于input=9、hidden=32、layers=2、sequence length=27，PyTorch标准双bias循环层参数量公式给出：

| 项目 | GRU | LSTM |
|---|---:|---:|
| 循环模块参数 | 10,464 | 13,952 |
| 整体模型预期参数 | 373,226 | 376,714 |
| 每样本循环仿射MAC估算 | 272,160 | 362,880 |

GRU循环模块参数预计比LSTM少25%；但放到整个ISTPar模型，参数总量只少约0.93%。循环仿射MAC估算同样约少25%，但不包括门控逐元素乘加、激活、偏置、内存访问和kernel launch；不能据此直接声称端到端延迟快25%。

上述数值必须由实际模块参数计数和明确说明的MAC公式复核。真实延迟、Median/P95及吞吐率须另行实测。

### 3.5 C4报告指标

- Val Macro-F1及逐seed配对差值；
- Val loss、各攻击类别Recall/F1、Normal FPR；
- Train/Val收敛曲线、最佳Epoch和停止Epoch；
- 循环模块参数、整网参数、Conv2d/Linear MACs、循环仿射MAC估算；
- 每Epoch训练耗时、完整训练耗时；
- 独立统一性能基准下的推理Median/P95。

只有GRU在检测性能和复杂度上形成清楚的权衡时，才在摘要/结论中声称相应优势。若检测性能不如LSTM，也应如实报告其资源收益与性能代价。

---

## 4. 主模型与控制模型的训练组织

### 4.1 模型数量与run数量

| 组成 | 模型配置数 | 每配置种子数 | model-seed runs |
|---|---:|---:|---:|
| 11个主模型 | 11 | 3 | 33 |
| C2单分支控制 | 1 | 3 | 3 |
| C4 LSTM控制 | 1 | 3 | 3 |
| 合计 | 13 | 3 | 39 |

IDWPar_100和ISTPar_100分别作为C2/C4的处理组，已包含在33个主model-seed runs中，不重复增加。

### 4.2 统一候选训练协议

继续沿用Round 20/21的候选方案，不将其误认为已批准：

| 项目 | 候选设置 |
|---|---|
| 数据 | ILiPar-B-C-v1.0 |
| 初始化 | PyTorch默认初始化；控制模型按上述配对映射 |
| Loss | Unweighted CrossEntropyLoss |
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Weight decay | 0 |
| Batch size | 16 |
| Maximum epochs | 30 |
| Scheduler | 无 |
| Early stopping | Val Macro-F1，patience=8，min_delta=1e-4 |
| Seeds | 20261128、20261129、20261130 |
| Precision | FP32 |
| DataLoader | workers=0，pin_memory=false |
| Gradient clipping | 无 |
| Selection | Val Macro-F1 |
| Test | 不读取、不选模；最终评估另行授权 |

Weighted CE、ReduceLROnPlateau、Batch变化等均作为独立敏感性实验候选，不混入主实验。

### 4.3 训练预算上限

Train样本数308,995，Batch 16时每个完整Epoch为19,313个batch。

| 预算 | 11主模型 | 两个额外控制 | 总计 |
|---|---:|---:|---:|
| 3 seeds × 30 epochs最大更新次数 | 19,119,870 | 3,476,340 | **22,596,210** |

这是不考虑Early Stopping的理论上限，不是预计耗时。Batch 8/32的上限分别为45,191,250和11,298,690次更新；不建议在主比较中对不同模型使用不同Batch。

Round 21的两次前向/反向资源探针不是完整Epoch耗时。正式训练审批前，必须完成一次**no-update全量Train/Val吞吐量测量**：使用真实Train/Val DataLoader、训练模式前向+反向但绝不执行optimizer.step，随后Val eval前向；记录完整数据遍历耗时、samples/s、峰值显存、CPU RSS和DataLoader设置。训练模式中的BN buffer变化必须在临时模型中进行并丢弃，不保存为训练checkpoint。不得访问Test。

---

## 5. 当前训练工程的缺口

- Round 20的\`r20/trainer.py\`只允许SyntheticTinyNet和内存合成数据，明确拒绝正式模型/数据集。
- Round 18的\`pipeline/trainer.py\`不能直接作为正式引擎：其早停/恢复/调度支持不完整，确定性使用warn_only=True，且未支持本轮两个配对控制模型。
- Round 20 strict CUDA determinism和native process launcher已有独立测试；未来官方运行必须沿用“torch-free parent先设置CUBLAS_WORKSPACE_CONFIG，再启动子进程”的原则。
- Round 21通过的是预检和有界资源探针，不等于正式Epoch训练验证。
- 因此，控制模型源码和配对初始化通过synthetic-only测试后，还需要独立的official training engine integration review；不能直接打开现有授权门。

---

## 6. Round 22阶段性Go/No-Go

### 可以进入下一工程阶段
- C2/C4模型定义、独立registry、配对初始化和synthetic preflight；
- no-update完整Train/Val吞吐量测量工具；
- 统一训练配置与run identity草案；
- 官方训练引擎的缺口审查。

### 仍不可执行
- 不启动任何正式Epoch；
- 不执行任何optimizer.step；
- 不创建正式模型checkpoint；
- 不访问Test图片或标签；
- 不做Test选模、阈值或超参数调整；
- 不修改V1.0冻结矩阵、Round 18主registry、历史模型源码和权重。

### 正式训练授权条件
1. C2/C4控制模型与配对初始化审查通过；
2. 13种模型配置的no-update全量Train/Val吞吐量和资源预算可接受；
3. 官方训练引擎完成strict deterministic、resume、checkpoint identity和fail-closed验证；
4. 用户审阅并明确批准训练超参数、39个model-seed runs、最大训练预算及日志/停止规则；
5. 用户另行授权未来最终Test评估；该授权不得由训练批准自动推断。

**最终状态：Round 22设计审查完成；正式训练仍为NOT AUTHORIZED。**
