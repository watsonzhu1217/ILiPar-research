# ILiPar 论文核心主张—技术证据—必要实验冻结表 V1.0

- 文档状态：**研究范围与证据需求基线（V1.0）**
- 建立日期：2026-11-29
- 对应论文：ILiPar: Resource-Efficient Spatio-Temporal CAN Intrusion Detection for Connected Vehicles via Structural Reparameterization
- 依据：本会话最新上传的11页论文手稿；ChatGPT_ILiPar_20261128-2249.md 最后阶段关于研究边界、实验规模和下一步工作的讨论；GitHub audit/21-formal-training-readiness 分支及第17—21轮审计材料。
- 数据基线：ILiPar-B-C-v1.0，run ID ilipar-bc-v1-full-20261127-223453。
- Git研究基线：audit/21-formal-training-readiness，结果提交 280d9e055b428a41829cc87d23f3ce3c572248b7。
- **重要：本文件冻结的是论文研究主线、主张边界和实验需求，不是训练授权。正式训练仍须另行批准。**

---

## 0. 本文件的决策原则

### 0.1 论文定位

本文并非试图构建一个涵盖车辆安全、交通管理、多ECU资源调度和跨平台部署的完整智能交通安全系统，而是针对现有LiPar模型在推理结构、时序特征提取和模型规模方面的不足，提出一种改进的轻量级车载网络入侵检测模型。

通过结构重参数化，在训练阶段保留多分支特征提取能力，并在推理阶段转换为更加紧凑的单分支结构；通过时序建模增强对连续CAN报文特征的利用；通过不同通道宽度配置，形成不同模型规模的检测方案。最终通过统一数据协议下的检测性能、模型复杂度和推理效率对比，验证改进方案的有效性，并分析检测能力与部署成本之间的权衡关系。

### 0.2 实验规模原则

1. **论文主线聚焦，不代表科研实验缩水。** 实验和训练应充分覆盖论文已经提出的模型、算法、数据和结果；在此基础上，可以增加机制消融、敏感性分析和审稿储备实验。
2. 论文正文中保留的每一项技术主张、模型结果、图表和数字，都必须有可追溯的实验或计算证据。
3. 论文之外的实验储备可以比正文更充分，但每项实验必须对应明确科学问题、对照对象、评价指标和适用边界。
4. 不预设改进模型一定提高Accuracy。性能略有变化但资源成本显著下降，也可能形成有价值的性能—效率权衡结果。
5. 不把工程预检、历史结果、正式训练结果和最终测试结果混为一谈。
6. 不凭模型参数量推导真实ECU部署能力；没有真实车载硬件验证时，只能报告模型复杂度和指定平台上的推理效率。

### 0.3 核心贡献冻结

| 主线 | 论文名称 | 核心问题 | 主要作用 |
|---|---|---|---|
| 贡献1 | IDWPar | 训练期多分支表示与推理期结构复杂度之间的矛盾 | 训练—推理拓扑解耦，推理前融合为单分支 |
| 贡献2 | ISTPar | LSTM时序建模的循环结构开销 | 以两层GRU构建较紧凑的时序分支 |
| 贡献3 | Width Scaling | 单一模型规模难以适应不同资源预算 | 提供1.00、0.75、0.50三种空间宽度配置 |

三条主线共同服务于轻量化CAN入侵检测。不得把结构重参数化、GRU和宽度缩放写成三个互不相关的创新，也不得把它们的效率收益错误归因于同一机制。

---

## 1. 数据协议与评价边界

### 1.1 正式主实验数据

| 项目 | 冻结值 |
|---|---|
| Protocol | ILiPar-B-C-v1.0 |
| Run ID | ilipar-bc-v1-full-20261127-223453 |
| Protocol SHA-256 | c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6 |
| Manifest SHA-256 | 2bbbe75dc762093cc3810dd0455f30adb98fd9ccedc01317270d11a7ee3a842d |
| 总图像数 | 509,835 |
| 输入 | RGB 9×9，Tensor [N,3,9,9]，float32，范围[0,1] |
| 类别顺序 | normal=0, dos=1, fuzzy=2, gear=3, rpm=4 |
| 主预处理 | CAN_ID按2047归一化；有效Data字节按255归一化；DLC外槽位像素置0并在manifest保留掩码 |
| 像素排列 | 27条CAN报文×9个特征，按行优先重排为9×9×3 RGB |
| 不进入像素的元数据 | Timestamp、Label、Source、DLC、有效字节掩码 |

### 1.2 新协议数据划分

| 类别 | Train | Validation | Test |
|---|---:|---:|---:|
| Normal | 164,301 | 56,110 | 58,073 |
| DoS | 25,303 | 7,575 | 6,870 |
| Fuzzy | 32,550 | 6,929 | 7,849 |
| Gear | 41,765 | 13,658 | 13,465 |
| RPM | 45,076 | 15,194 | 15,117 |
| **Total** | **308,995** | **99,466** | **101,374** |

总计509,835张图像。上述数量来自冻结协议及第19—21轮独立盘点，不得继续沿用最新手稿Table II中的旧7:2:1随机划分数量。

### 1.3 数据协议允许与不允许的结论

允许表述：
- 在冻结协议下，对同一组来源数据进行按时间边界隔离的闭集五分类评价；
- 新协议相较历史划分采用了更严格的数据质量控制、共享尾段排除和时间隔离；
- 评价对象仍是原来的Normal、DoS、Fuzzy、Gear、RPM五类CAN入侵检测任务。

不允许表述：
- 已证明跨车辆、跨设备、跨独立采集会话泛化；
- 已证明未知攻击检测能力；
- 已证明跨场景泛化；
- 将同源时间隔离测试等同于独立外部数据集验证。

协议B排除四个攻击来源中识别出的canonical shared tail，但精确CSV字节不重复不能证明底层物理流量或会话完全独立；共享尾段之外的跨源物理重复仍是证据边界。

### 1.4 时序输入约束

主实验中的时序模型统一使用correct模式：将[N,3,9,9]图像按HWC顺序重构为[N,27,9]，保留27条报文的原始顺序。历史CHW直接reshape模式必须作为独立historical敏感性实验登记，不得与主实验混用。

主实验时序模型：
- STPar；
- ISTPar_100、ISTPar_075、ISTPar_050；
- CANet。

空间模型及EfficientNetB0、MobileNetV3Small不传入temporal_order_mode。

---

## 2. 核心主张—技术证据—必要实验矩阵

状态说明：
- **必须完成**：论文保留该主张前必须获得相应证据。
- **已有部分证据**：工程或历史审计已提供局部证据，但不等于新协议正式实验完成。
- **待实现/待训练**：尚无新协议正式训练或正式测试结果。
- **条件保留**：当前不是核心贡献，只有保留相应正文内容时才必须补齐证据。

| ID | 论文主张 | 手稿位置 | 当前证据与缺口 | 必须完成的实验 | 输出及结论边界 |
|---|---|---|---|---|---|
| C1 | IDWPar通过结构重参数化把训练期多分支结构转换为推理期单分支结构 | Abstract、Introduction、III-B、Conclusion | 第17轮已审计CBR结构并完成有限融合测试；第06轮曾记录特定输入下数值超差；目前未覆盖六个宽度模型的完整训练后状态 | 对IDWPar和ISTPar的100/075/050六个模型逐一检查所有CBRblock；在固定eval BN统计下融合；使用随机输入及真实Val输入比较模块输出和完整模型logits；记录最大绝对误差、相对误差、容差、融合前后结构及参数量；关闭TF32并记录环境 | 六个模型的融合等价性报告；融合前后计算图、参数量和MACs；只能声称等价拓扑转换及推理路径简化，不得把它直接描述成大幅参数压缩 |
| C2 | 训练期辅助分支有助于学习空间特征，且融合后不保留额外推理分支 | III-B关于auxiliary branches和representation learning的表述 | 源码确认CBR训练态包含3×3 Conv+BN与1×1 Conv+BN；主模型实际CBR调用均为stride 8/4/2，identity BN条件未触发；尚无严格单分支训练对照 | 建立IDWPar_100多分支训练模型与单分支3×3 Conv+BN控制模型；保持空间支路、下游层、输入、数据、种子、训练设置和选模规则一致，只替换CBR训练拓扑；至少按主实验种子预算比较Val表现、收敛和复杂度 | 多分支—单分支消融报告；若没有稳定收益，应收缩“增强学习能力”的措辞，保留结构重参数化的拓扑转换事实，不得强行声称精度提升 |
| C3 | 100/75/50宽度配置提供不同模型规模与检测性能的操作点 | Abstract、Introduction、III-B、III-C、IV-B、Conclusion | 历史Table IV有三种宽度结果，但使用旧数据协议；新协议尚无正式训练 | 六个宽度模型全部完成统一训练和最终评价；分别比较IDWPar内部及ISTPar内部的性能、参数量、MACs、模型存储和推理延迟；按宽度绘制性能—参数量及性能—延迟关系 | 两组宽度曲线和结果表；准确说明Width Scaling改变的实际通道范围，不得把它描述为只缩减单一PW层 |
| C4 | ISTPar使用两层GRU替代LSTM，以降低循环结构复杂度 | Abstract、III-C、Conclusion | 源码审计确认ISTPar使用GRU(input=9, hidden=32, layers=2)，STPar使用LSTM；但STPar→ISTPar同时改变空间支路，不是GRU单因素对照 | 新建同一IDWPar空间骨干上的LSTM与GRU控制模型；两者均使用correct时序输入、hidden size=32、两层循环单元、相同融合方式、分类头、初始化策略、数据和训练预算；只改变循环单元 | LSTM—GRU独立消融；比较参数量、MACs、单Epoch耗时、收敛、检测指标和推理延迟；不得将STPar与ISTPar的全部差异归因于GRU |
| C5 | 空间改进与时空改进共同形成对LiPar的轻量化扩展 | Introduction、III-A、IV-B | 已有模型映射和结构审计；新协议下未训练 | 在统一主协议下比较DWPar与IDWPar_100，以及STPar与ISTPar_100；同时报告各自完整模型包的结构、参数和性能差异 | 这是整套结构包的效果比较，不是单因素因果证明；必须与C2、C4独立消融配合解释 |
| C6 | ILiPar在五分类CAN入侵检测任务中保持有效检测能力 | Abstract、IV-A、IV-B、Conclusion | 历史99.99%等结果来自旧数据划分和历史权重/日志，不能作为新协议结果；第21轮只完成有界预检 | 11个注册模型在相同冻结数据和统一训练协议下完成主比较；Val用于选模；所有模型及超参数冻结后，另行授权一次最终Test评价 | 新Table IV及机器可读指标；不预设Accuracy目标，不以Test选择模型或阈值 |
| C7 | 不同模型宽度及空间/时空结构对各类攻击具有不同检测表现 | IV-B Fig.2、Fig.3 | 手稿有历史逐类P/R/F1图，但新协议结果不存在 | 五类逐类Precision、Recall、F1；混淆矩阵；分别报告四种攻击的Recall/F1及Normal误报率；分析宽度变化对各类攻击的影响 | 新攻击类别性能图和表；不能只用总体Accuracy掩盖少数类表现 |
| C8 | IDWPar/ISTPar具有可解释的训练与验证收敛行为 | IV-C Fig.5—Fig.8 | 历史曲线来自旧协议和旧训练设置；新协议尚未训练 | 主模型按预先登记的多个随机种子记录每个Epoch的Train loss、Val loss、Val Accuracy、Val Macro-F1、学习率和最佳Epoch；报告每个种子曲线及汇总 | 新收敛曲线和逐种子记录；只有严格LSTM-GRU控制实验支持时，才可声称GRU收敛更快 |
| C9 | ILiPar在检测能力与模型资源成本之间形成更好的权衡 | Abstract、IV-B Table IV、Fig.4、Conclusion | 历史参数和计时口径混合；旧Memory并非真实运行RAM；旧推理时间主要为GPU batch前向计时 | 统一测量训练态/部署态参数、权重文件字节数、MACs、CPU/GPU前向延迟、Median/P95、吞吐率、CPU RSS及GPU峰值显存；所有模型使用相同输入、硬件、计时边界和预热规则 | 新效率表及性能—复杂度曲线；没有真实ECU测试时，不得宣称已证明车载实时部署 |

### 2.1 C1结构重参数化的专项要求

源码审计已确认：
- CBR训练态由3×3 Conv+BN与1×1 Conv+BN相加；
- 只有输入/输出通道相同且stride=1时才启用identity BN；
- 六个主IDWPar/ISTPar模型中的CBR调用均为stride 8/4/2，因此主模型实际没有启用identity分支；
- 融合后由带bias的单个3×3 Conv实现对应映射。

因此，论文中的一般性融合公式可以说明identity分支的通用条件，但必须明确主模型实际只使用3×3与1×1两条分支。不得把未启用的identity分支写成主模型实际参与计算的结构。

C1至少包含：
1. CBR模块级融合等价性；
2. 六个模型的完整logits等价性；
3. 训练后权重的融合验证；
4. 真实Val样本上的数值误差；
5. 融合前后计算图结构；
6. 融合前后参数量、MACs和推理时间。

融合验证必须覆盖六个宽度模型，不能只用IDWPar_100和ISTPar_100的既有有限测试代替。

### 2.2 C2多分支训练消融的控制原则

推荐的首个控制实验：
- 实验组：IDWPar_100原始多分支CBR训练结构；
- 控制组：相同IDWPar_100空间网络，将CBR替换为单分支3×3 Conv+BN；
- 除CBR训练拓扑外，其余空间支路、通道数、下游结构、数据、初始化规则、随机种子、优化器和训练预算一致。

两组训练态参数量不必强行相同，因为辅助分支本身就是被研究的结构差异；但必须同时报告训练态和最终部署态参数。若要增加参数匹配控制，应作为另一个独立消融，不得混入主对照。

### 2.3 C3宽度缩放必须按真实源码描述

第17轮模型结构审计确认，宽度变化不只作用于一个PW卷积层：

| 宽度 | 空间路径1 | 空间路径2 | 空间路径3 | 拼接通道 | IDW后卷积 | IST后卷积 |
|---|---|---|---|---:|---|---|
| 1.00 | 3→64 | 3→128→256 | 3→32→96→192 | 512 | 512→512 | 512→64 |
| 0.75 | 3→48 | 3→96→192 | 3→24→72→144 | 384 | 384→384 | 384→64 |
| 0.50 | 3→32 | 3→64→128 | 3→16→48→96 | 256 | 256→256 | 256→64 |

ISTPar的GRU input=9、hidden=32、layers=2不随宽度改变；IST后卷积的输出通道固定为64。最终论文方法描述应与实际源码逐层一致。

### 2.4 C4 GRU对照的控制原则

当前STPar与ISTPar不构成严格LSTM-GRU单因素实验，因为二者同时改变了空间特征支路。新建控制模型必须共享同一IDWPar空间支路和相同分类融合方式，仅替换LSTM/GRU单元。不得直接把STPar和ISTPar之间的性能差异解释为GRU单独带来的收益。

---

## 3. 论文现有表格与图件的逐项重建清单

下表确保最新手稿已经写入的每项结果都有对应实验，不因论文主线收敛而漏掉必要证据。

| 手稿位置 | 当前内容 | 新协议下必须完成的工作 | 最终交付 |
|---|---|---|---|
| Table II | 旧7:2:1数据集划分 | 用ILiPar-B-C-v1.0五类Train/Val/Test计数替换；同步修改划分方法描述 | 新数据划分表 |
| Table III | Adam、LR=1e-4、Batch=32、Epoch=15 | 经批准后填写最终统一训练参数和实际软件/硬件环境 | 正式训练设置表 |
| Table IV | 11个模型Accuracy、AUC、参数量、Memory | 11模型新协议训练与最终Test；统一训练态/部署态参数统计；补齐AUC和资源测量 | 新性能—复杂度对比表 |
| Fig.2 | IDWPar逐攻击类别性能 | 使用新协议预测结果重绘五类指标 | IDWPar攻击类别图 |
| Fig.3 | ISTPar逐攻击类别性能 | 使用新协议预测结果重绘五类指标 | ISTPar攻击类别图 |
| Fig.4 | 不同模型推理时间 | 统一CPU/GPU、Batch、预热、同步和计时边界 | 推理延迟对比图 |
| Fig.5—Fig.6 | ISTPar/STPar训练与验证曲线 | 新协议、多随机种子重新记录 | 时序模型收敛图 |
| Fig.7—Fig.8 | IDWPar/DWPar训练与验证曲线 | 新协议、多随机种子重新记录 | 空间模型收敛图 |
| Table V、Section IV-D | 交通事故率及道路安全仿真 | 先执行历史资产专项审计；没有可复现因果链则删除，不沿用0.08% | 条件保留或删除决定 |

### 3.1 Table IV的参数口径

第18轮注册表记录的是原始训练态参数量；手稿中IDWPar/ISTPar数值与融合后部署态参数变化相吻合。例如IDWPar_100从2,430,117变为2,427,045，ISTPar_100从373,226变为370,154。对全部六个宽度模型仍须重新执行融合和参数盘点。

正式表格应至少区分：
- Train-time parameters；
- Deployed parameters；
- Deployed weight-file size；
- MACs/FLOPs；
- CPU/GPU latency；
- CPU/GPU peak memory。

不得把torchinfo中包含前向/反向估计的Memory字段当作运行时RAM，也不得把权重文件字节数当作峰值运行内存。

### 3.2 AUC口径

当前独立训练管线已有Accuracy、Macro Precision/Recall/F1、逐类P/R/F1和混淆矩阵，但尚未完成论文所需的AUC实现。若保留Table IV的AUC，应实现并固定五分类Macro One-vs-Rest ROC-AUC，记录类别顺序、概率输入和实现版本。不得仅写AUC而不说明多分类计算口径。

### 3.3 推理时间口径

历史预测脚本主要使用GPU CUDA Event计量Batch Size=32下模型前向，并丢弃前五个Batch；其结果不能等同于单条报文延迟或端到端处理延迟。

新实验至少覆盖：
- CPU Batch 1、16；
- GPU Batch 1、16、32；
- 统一预热、重复次数、CUDA同步和计时边界；
- Median、P95、throughput；
- 模型纯前向时间与可选端到端数据处理时间分开报告。

当前硬件上的CPU结果不等同于真实车载ECU实时性。

---

## 4. 主模型比较清单

11个模型全部保留在新协议主比较中。参数量以第18轮SHA保护的模型注册表为训练态基准；正式训练前必须重新核验Git commit、源码SHA、类名、参数量和时序模式。

| 类别 | 模型 | 类/工厂 | 训练态参数量 | 时序模式 | 主要比较用途 |
|---|---|---|---:|---|---|
| 原始空间 | DWPar | ParDW | 2,427,813 | 不适用 | 原始空间基线 |
| 原始时空 | STPar | ParDWLSTM | 374,410 | correct | 原始时空基线 |
| 改进空间 | IDWPar_100 | ParDW_100 | 2,430,117 | 不适用 | 完整宽度结构重参数化 |
| 改进空间 | IDWPar_075 | ParDW_075 | 1,370,045 | 不适用 | 75%宽度 |
| 改进空间 | IDWPar_050 | ParDW_050 | 611,669 | 不适用 | 50%宽度 |
| 改进时空 | ISTPar_100 | ParST_100 | 373,226 | correct | 完整宽度GRU时空模型 |
| 改进时空 | ISTPar_075 | ParST_075 | 272,514 | correct | 75%宽度 |
| 改进时空 | ISTPar_050 | ParST_050 | 178,586 | correct | 50%宽度 |
| 对比模型 | CANet | CANet | 6,125 | correct | CAN入侵检测基线 |
| 对比模型 | EfficientNetB0 | efficientnet_b0 | 4,013,953 | 不适用 | 通用轻量网络对比 |
| 对比模型 | MobileNetV3Small | mobilenet_v3_small | 1,522,981 | 不适用 | 通用轻量网络对比 |

源码与注册表：
- DWPar：LiPar-main/DWParNet/par_DWconv2.py
- STPar：LiPar-main/STParNet/par_DW_LSTM4.py
- IDWPar：LiPar-main/new/DW_new/DWpar_new.py
- ISTPar：LiPar-main/new/ST_new/STpar_new.py
- CANet：LiPar-main/BaselineModels/CANet/CANet.py
- EfficientNetB0：LiPar-main/BaselineModels/EfficientNet/EfficientNet.py
- MobileNetV3Small：LiPar-main/BaselineModels/MobileNetV3/model_v3.py
- Registry：18_independent_training_pipeline/configs/model_registry.json

对比模型使用本地实现、无外部预训练权重，统一输入9×9五分类。不得把其历史224×224预处理或外部论文结果直接当作当前公平对比结果。

历史权重没有可靠元数据绑定到新数据协议、训练种子和源代码版本，因此主实验统一采用模型构造函数默认初始化，不加载历史权重。

---

## 5. 论文之外的审稿储备实验

这些实验不一定全部进入正文，但应当登记、执行并保存可追溯结果。它们不是为了增加实验数量，而是提前回答可能影响论文可信度的关键问题。

| ID | 储备实验 | 科学问题 | 实验设计 | 结果与使用边界 |
|---|---|---|---|---|
| S1 | 多随机种子稳定性扩展 | 主结果是否依赖某一次初始化 | 主实验先采用预先确定的3个种子；核心模型若波动明显，再在不查看Test的前提下预注册扩展至5个种子 | 报告每个种子、均值和标准差；不得只报告最佳种子 |
| S2 | 类别不平衡敏感性 | Normal占比较高是否掩盖攻击漏检 | 主实验使用unweighted CE；独立对照使用仅由Train计数计算的inverse-frequency class weights，其他设置不变 | 比较Macro-F1、逐类Recall、Normal FPR；不允许用Val/Test计算权重 |
| S3 | 预处理敏感性 | 结论是否依赖线性归一化 | 主协议保持冻结的CAN_ID/2047与Data/255；另建独立预处理臂，QuantileTransformer只在Train原始特征上拟合，再应用于Val/Test | 新臂必须使用独立协议ID和数据版本，不得修改主数据集或把结果混为同一协议 |
| S4 | 按来源分层的Normal误报分析 | 模型是否对不同来源的Normal流量产生不均衡误报 | 使用manifest中的来源元数据，对最终Test中的Normal预测按来源分层统计FPR和样本数 | 只作为来源敏感性/压力分析；不能据此宣称未知车辆或独立会话泛化 |
| S5 | 短DLC报文分析 | DLC外零填充是否与检测错误有关 | 使用manifest中DLC及有效字节mask，在不把DLC作为模型输入的前提下，预先定义短DLC分组，统计各组样本量、逐类Recall和错误类型 | 说明输入仍不包含DLC元数据；分组定义必须在查看预测结果前冻结 |
| S6 | 统计置信区间 | 高度相关的相邻窗口是否被错误地当作独立样本 | 对最终预测按来源内连续时间块进行Block Bootstrap；预先确定时间块长度和抽样单位 | 报告Accuracy、Macro-F1、攻击Recall等95%区间；禁止按独立PNG简单Bootstrap |
| S7 | 时序排列敏感性 | 正确HWC报文顺序与历史CHW直接reshape对结果有何影响 | 主实验统一correct；historical模式作为单独实验臂，使用独立run ID、模型和结果 | 只能作为输入排列敏感性分析；不得将historical结果混入主模型比较 |
| S8 | 训练策略敏感性 | 结论是否依赖Batch Size或学习率调度 | 在主协议之外，分别登记Batch 8/16/32及固定LR与ReduceLROnPlateau候选；一次只改变预注册因素 | 不得同时堆叠多个未经控制的训练策略；主训练配置由独立审批决定 |
| S9 | 外部数据集验证 | 模型能否在不同公开CAN数据上工作 | 后续选择独立公开数据集，建立独立标签映射、输入编码和训练/测试协议 | 属于后续扩展，不是当前ILiPar-B-C-v1.0同源实验的替代品 |

S2的候选Train-only权重按w_c=N_train/(5n_c)计算，类别顺序为normal、dos、fuzzy、gear、rpm；候选数值约为[0.376133, 2.442359, 1.898587, 1.479684, 1.370996]。该组数值仅是敏感性实验候选，不代表主训练配置已批准。

---

## 6. 两项扩展内容的处理决定

### 6.1 C10：多ECU资源适配算法

当前手稿在Introduction Challenge 2、III-A及III-D保留了多ECU资源适配叙事，涉及：
- ECU处理器空闲率；
- 内存空闲率；
- ECU模块重要性；
- 任务优先级；
- 检测分支资源消耗；
- ECU可用性与资源消耗指数比较。

**研究定位：非核心贡献，条件保留。**

处理规则：
1. 先审计历史代码、参数、资源场景、仿真日志和结果文件。
2. 如果正文保留算法和部署分配结论，必须补充独立、可复现的多ECU仿真。
3. 仿真至少比较原始资源适配、去除任务优先级的消融、完整优先级方法。
4. 指标至少包括任务分配成功率、高优先级任务完成率、未分配任务数量、ECU资源利用率、调度耗时及不同负载下的稳定性。
5. 采用不同ECU数量、CPU/内存资源状态和多组随机场景。
6. 只有仿真时，只能称为多ECU资源分配仿真，不能声称真实车载部署已经验证。

如果历史算法无法得到完整、可复现的证据，且新仿真与核心轻量化主线关系有限，则建议从当前论文中移除III-D，并同步收缩Introduction中Challenge 2、III-A中的多ECU叙事。不得只删实验而保留未经验证的算法主张。

### 6.2 C11：交通安全及事故率仿真

当前手稿IV-D和Table V保留不同IDS模型下的交通事故率，并报告ISTPar事故率0.08%。

**研究定位：当前核心主线之外；历史数字暂不作为有效证据。**

处理规则：
1. 先审计历史仿真源码、原始轨迹、重复运行记录、事故判定规则、Excel和汇总数据。
2. 必须恢复完整因果链：CAN攻击注入→IDS检测/报警→车辆控制或驾驶行为响应→车辆运动→碰撞判定。
3. 必须明确攻击强度、检测延迟、车辆模型、碰撞判据、随机种子、重复次数和统计区间。
4. 如果无法恢复上述证据，不得沿用0.08%或其他历史事故率数字；建议删除Table V、Section IV-D及对应道路安全收益结论。
5. 若未来能够独立建立可信仿真，可作为另一项应用层扩展研究，不应反过来改变ILiPar当前三条核心贡献。

---

## 7. 论文结构与证据映射

| 论文部分 | 应讲述的内容 | 对应证据 |
|---|---|---|
| Abstract | IDWPar、ISTPar、Width Scaling及性能—效率权衡 | C1—C9完成后的真实结果 |
| Introduction | LiPar在推理结构、时序建模和模型规模方面的改进动机 | C1—C9及文献对比 |
| Related Work | CAN IDS、时空特征学习、结构重参数化和轻量化模型 | 文献证据，不以作者姓名作为段落主语 |
| III-A Overall Architecture | 统一框架及训练—推理设计原则 | 总体模型结构与数据流 |
| III-B IDWPar | CBR训练结构、BN folding、分支融合和宽度配置 | C1、C2、C3 |
| III-C ISTPar | GRU门控、时序输入、空间/时序输出融合 | C4、C5 |
| III-D Multi-ECU | 仅在C10通过资产审计且补齐仿真后保留 | C10；否则删除并同步收缩引言 |
| IV-A Experimental Setup | 新协议、五类计数、模型、训练环境和指标 | E1、E2 |
| IV-B Detection and Efficiency | 11模型检测性能、攻击类别和复杂度 | C3、C5—C7、C9；E3—E5、E7 |
| IV-C Training Behavior | Train/Val收敛曲线与种子差异 | C8、E6 |
| IV-D Traffic Safety | 仅在C11因果链和重复仿真可复现时保留 | C11；否则删除 |
| Conclusion | 总结检测性能、模型规模和推理效率的真实权衡 | C1—C9最终证据 |

---

## 8. 训练协议候选与审批边界

第20轮提出的候选主方案如下，全部仍是**候选值**，不是已批准配置：

| 项目 | 候选值 |
|---|---|
| Dataset | ILiPar-B-C-v1.0 |
| Initialization | 构造函数默认初始化；不加载历史/外部预训练权重 |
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
| DataLoader workers | 0 |
| Pin memory | False |
| Gradient clipping | 无 |
| Main selection metric | Validation Macro-F1 |

第21轮资源检查中Batch 8/16/32的33/33个模型×Batch设置均通过有界前向/反向显存检查，Batch 16在工程上可行，但不代表科研参数已获批。17—243小时只是基于有界计时的算术外推，不是完整Epoch或全训练实测时间。

正式训练前必须另行批准：
- 主实验训练参数；
- 11模型×随机种子的执行预算；
- 是否运行C2、C4新增控制模型；
- 是否开展S1—S9中的哪些储备实验；
- 训练停止规则和日志字段；
- Test最终评估授权与执行方式。

Test只允许在所有模型、超参数和阈值冻结后，经单独授权进行最终评估。Test不得参与选模、调参或阈值选择。

---

## 9. 当前已有证据与未完成事项

### 9.1 已有工程证据

第17—21轮已经完成：
- 历史模型、训练入口、类别映射和时序输入审计；
- 11模型SHA保护注册表；
- 独立训练管线；
- 正确/历史时序模式分离；
- 新数据协议及509,835张图像全量构建；
- CUDA合成模型跨进程Checkpoint恢复；
- 冻结数据身份与Train/Val固定样本核验；
- 11个模型真实Train/Val有界前向、反向和完整State恢复；
- Batch 8/16/32资源检查；
- 正式训练fail-closed授权门。

第21轮结论为CONDITIONAL GO FOR FORMAL TRAINING PROTOCOL REVIEW。官方模型优化器更新为0、官方Checkpoint为0、正式Epoch为0、Test像素读取为0。上述工程验证不代表新协议正式检测性能已经得到验证。

### 9.2 尚未完成的科研证据

1. 六个IDWPar/ISTPar宽度模型的完整训练后融合等价性验证；
2. 多分支训练结构与单分支训练控制实验；
3. 新协议下11个模型的正式训练和统一比较；
4. 同一IDWPar空间结构上的LSTM—GRU独立控制；
5. 三种宽度的新协议性能—复杂度曲线；
6. 五分类Macro-AUC实现与计算；
7. 逐类攻击指标、混淆矩阵和Normal误报分析；
8. 多随机种子收敛与统计；
9. 统一CPU/GPU推理计时、MACs、权重大小和运行内存；
10. S1—S9审稿储备实验；
11. 多ECU历史资产专项审计；
12. 交通安全历史资产及因果链专项审计。

---

## 10. 后续执行顺序与停止门

| 顺序 | 阶段 | 输出 | 进入下一阶段的条件 |
|---|---|---|---|
| 1 | 本V1.0研究范围审查 | 主张与实验矩阵 | 用户确认核心主线和实验边界 |
| 2 | 历史实验资产专项审计 | 多ECU、交通安全、图表数字资产报告 | 对C10/C11作出保留或删除决定 |
| 3 | 模型结构专项复核 | CBR、宽度、GRU/LSTM结构说明 | 论文方法表述与源码一致 |
| 4 | AUC、MACs、延迟和统计指标实现 | 统一评估工具 | 单元测试及小规模验证通过 |
| 5 | 正式训练协议审批 | 固定配置、模型列表、种子、资源预算 | 用户明确批准 |
| 6 | 必要控制模型实现 | C2、C4新增模型与源码SHA | 结构和公平对照审核通过 |
| 7 | 小规模训练预实验 | 收敛、吞吐、显存和日志 | 只用于确认流程，不冒充正式结果 |
| 8 | 11模型及控制实验正式训练 | 完整Checkpoint、逐Epoch日志 | 训练配置和身份完全一致 |
| 9 | Val选模与模型冻结 | 最佳Checkpoint和完整记录 | 不再调整模型和超参数 |
| 10 | 最终Test评估 | 一次性最终性能结果 | 单独Test授权 |
| 11 | 储备实验和论文重构 | 完整证据档案及新稿 | 所有正文主张均有证据 |

任何阶段出现数据身份、模型源码SHA、时序模式、结果身份或安全门不一致，必须停止依赖该证据的后续实验，不得通过放宽标准制造PASS。

---

## 11. 上位研究约束

今后所有Codex工程任务、训练任务、消融任务和论文修改任务均应遵守本文件：

1. 不擅自改变三条核心贡献。
2. 不修改冻结数据协议和原始历史模型源码。
3. 新增模型必须独立登记源码SHA、结构、参数量和实验ID。
4. 所有正式实验必须登记Git commit、数据协议SHA、Manifest SHA、模型SHA、训练参数、随机种子、命令、结果路径和Checkpoint SHA。
5. 训练态与部署态参数必须分开。
6. 结构重参数化、Width Scaling和GRU的效率收益必须分别归因。
7. 不以历史结果代替新协议结果。
8. 不以有界预检代替完整训练。
9. 不以Test结果调参或选模。
10. 不以仿真或模型参数推导真实车载部署已完成。
11. 可以增加实验储备，但必须登记科学问题、控制变量、指标和论文用途。
12. 正文中保留的每项主张必须有充分证据；无法证实的内容必须收缩或删除。

**本文件是研究范围和证据需求的V1.0基线，不是正式训练授权，也不意味着所有候选实验必须在同一天启动。**

---

## 12. 主要工程证据索引

- 17_model_source_training_audit/ROUND17_FINAL_SUMMARY.md
- 17_model_source_training_audit/ROUND17_BLOCKERS_AND_GO_NO_GO.md
- 17_model_source_training_audit/ROUND17_MODEL_ARCHITECTURE_AUDIT.md
- 18_independent_training_pipeline/configs/model_registry.json
- 18_independent_training_pipeline/models/forward_adapters.py
- 20_training_protocol_hardening/ROUND20_MODEL_COMPARISON_AND_ABLATION_PLAN.md
- 20_training_protocol_hardening/ROUND20_FORMAL_TRAINING_PROTOCOL_PROPOSAL.md
- 21_formal_training_readiness/ROUND21_FORMAL_PROTOCOL_REVIEW_MATRIX.md
- 21_formal_training_readiness/ROUND21_FINAL_GO_NO_GO.md
- 21_formal_training_readiness/ROUND21_OFFICIAL_MODEL_PREFLIGHT_REPORT.md
- 21_formal_training_readiness/ROUND21_GPU_RESOURCE_AND_THROUGHPUT_REPORT.md
- 11_dataset_builder_pilot/FROZEN_PROTOCOL_V1.md
- 11_dataset_builder_pilot/frozen_protocol_v1.json
- 00_project_control/EXPERIMENT_REGISTRY.md
