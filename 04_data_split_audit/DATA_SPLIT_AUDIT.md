# DATA_SPLIT_AUDIT（P0）

## 范围、方法与证据等级

本轮只读原始 CSV、处理后 CSV、源码和现有图像目录；没有改动原始资产、重建数据或训练。轻量脚本 `04_data_split_audit/data_audit_probe.py:1-108` 对主五类 15 个目录枚举文件名，并从每个目录取 32 个均匀位置及首尾各 16 张，共解码 930 张。执行命令：`& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\04_data_split_audit\data_audit_probe.py'`。文中“代码确定”指给定脚本确实这样处理；“目录证实”指现有目录统计；两者一致仍不等于已逐张重建并验证来源。

## 原始报文 → CSV → 图像

| 环节 | 代码证据 | 审计结论 |
|---|---|---|
| 攻击原始数据 | `LiPar-main/DataProcessing/data_process.py:6-13` | 当前脚本配置为 RPM 原始 CSV；取原始列 1、3–11，形成 CAN_ID、8 字节、Label。其余攻击文件需手工更改输入/输出路径；`LiPar-main/README.md:15` 也如此说明。 |
| 攻击清洗 | `LiPar-main/DataProcessing/data_process.py:16-38` | 缺失值及部分异常 `R` 填零，CAN_ID 与 8 字节由十六进制转十进制。原始第 0 列时间戳未保留。 |
| 正常原始数据 | `LiPar-main/DataProcessing/data_process_normal.py:5-25` | 取原始列 2、4–11，缺失值填零，所有行设 `Label=R`；没有十六进制转换。原始时间戳未保留。 |
| 图像特征 | `LiPar-main/DataProcessing/img_generator_seq.py:15-23,40-54` | 从处理后 CSV 取非 object 列，对**完整输入 CSV**的数值列 `QuantileTransformer.fit_transform`，再乘 255；每行按原列序取除 Label 外 9 个值，累计 27 行后 reshape 为 `(9,9,3)` 并转 `uint8`，存 PNG。没有额外时间戳通道或每图单独归一化。 |
| 窗口与标签 | `LiPar-main/DataProcessing/img_generator_seq.py:28-63` | 窗长 **27 行，步长 27 行**，完成一张后清空缓冲；相邻窗口按该实现不共享行。任意一行 `Label=T` 即该图为攻击类，否则为正常类；末尾不足 27 行丢弃。 |
| 文件名 | `LiPar-main/DataProcessing/img_generator_seq.py:31-32,55-60` | 攻击图和全正常图各有独立计数器，从 `1.png` 开始。攻击图文件名是该源内第几个**攻击窗口**，不等于全局原始报文号；正常图同理。 |
| 类别构建 | `LiPar-main/DataProcessing/img_generator_seq.py:12,35-36`; `LiPar-main/README.md:15-16` | 当前脚本设置 RPM → `train/4`，该 RPM 文件中的全正常窗口 → `train/0_4`。README 说明逐个更改输入路径，四个攻击文件各产两组，纯正常文件产一组，共九组。当前 `0_*` 实际位于 `data_sequential_img/0_train`、`0_val`、`0_test`，而非生成脚本当前写出的 `train/0_*`；后续搬移过程没有在这三个脚本中找到。 |

**正常文件首行问题。** `LiPar-main/OriginalDataset/normal.csv:1` 实际为 `,0,1,2,3,4,5,6,7,8,9,10`；而 `data_process_normal.py:8` 使用 `header=None`。现存 `LiPar-main/DataProcessing/PreprocessedData/normal_dataset.csv:2` 为 `1,3,4,5.0,6.0,7.0,8.0,9.0,10.0,R`，表明这一行被当成了数据。若现有图像按该文件和该生成脚本产生，首个正常窗口会包含一条表头伪报文；这仍待逐张像素溯源确认。

**历史运行路径缺口。** 当前 `data_process.py:6,41` 指向 `../Car-Hacking Dataset` 与 `./DataProcess`，`data_process_normal.py:5,25` 也未指向现存 `OriginalDataset/`、`PreprocessedData/`；`img_generator_seq.py:12,35-36` 仍为旧机器 `F:` 绝对路径。故现存 CSV/PNG 的完整生成命令和路径修改记录未能恢复。四个攻击源原始/处理后 CSV 的首行十六进制转换可逐项对应，见 `DATA_PROVENANCE_MAP.md`；这增强来源判断，但不等于全文件或像素级证明。

## 划分顺序与实际目录

`LiPar-main/DataProcessing/split_trainset.py:26,33-47` 先按每个类目录文件**数量**算 `N_val+test = floor(0.3N)`，把数字文件名尾段 `N-N_val+test+1 … N` 从 train 移至 val。`split_testset.py:28,35-53` 再令 `N_test = floor(N_val+test/3)`，把 val 的数字文件名尾段移至 test。因此约 70%/20%/10%，完全按编号顺序；没有划分阶段的随机打乱或固定种子。`os.listdir()` 只决定类目录遍历顺序并提供数量，**文件枚举顺序本身不决定选中的图像**；但多余/缺失文件会扰乱数量与构造的数字边界。`DWParNet/train.py:45` 的 DataLoader `shuffle=True` 仅在已有训练集内打乱读取，不改变划分。

现有目录数字文件名在 15 个主目录内均连续；命令见上，输出中的 `contiguous=true`。数量与 Table II 一致：

| 类别目录 | train 编号 / 数量 | val 编号 / 数量 | test 编号 / 数量 | 总数 |
|---|---:|---:|---:|---:|
| 0 Normal | 1–25637 / 25637 | 25638–32962 / 7325 | 32963–36624 / 3662 | 36624 |
| 1 DoS | 1–28145 / 28145 | 28146–36187 / 8042 | 36188–40207 / 4020 | 40207 |
| 2 Fuzzy | 1–33439 / 33439 | 33440–42993 / 9554 | 42994–47769 / 4776 | 47769 |
| 3 Gear | 1–49063 / 49063 | 49064–63081 / 14018 | 63082–70090 / 7009 | 70090 |
| 4 RPM | 1–53646 / 53646 | 53647–68974 / 15328 | 68975–76637 / 7663 | 76637 |

目录证据：`LiPar-main/DataProcessing/data_sequential_img/{train,val,test}/{0,1,2,3,4}`；统计算法与可重跑命令在 `04_data_split_audit/data_audit_probe.py:22-80`。类别名称依据 `LiPar-main/README.md:15-16`、`img_generator_seq.py:12,35-36` 及下表行数对应；除 RPM 外缺少每类当年实际运行的配置记录，类 1–3 的映射属于强数量佐证，尚非逐像素证明。

命令 `rg -c '^' -- <CSV>` 给出的原始/处理后行数如下；处理后文件含 1 行表头，数据行数与原始文件物理行数相同。`floor(行数/27)` 与主攻击图＋源内正常图总数全部吻合。代码依据为 `img_generator_seq.py:40-63`，正常图目录 `data_sequential_img/0_{train,val,test}/0_{1,2,3,4}` 的计数经 `os.scandir()` 读取。

| 来源（`OriginalDataset` → `PreprocessedData`） | 原始行 / 处理后行 | 27 行窗口 / 余行 | 主类图 | 该源全正常图 | 合计 |
|---|---:|---:|---:|---:|---:|
| normal.csv → normal_dataset.csv | 988872 / 988873 | 36624 / 0 | 36624 | — | 36624 |
| DoS_Attack_dataset.csv → DoS_dataset.csv | 3665771 / 3665772 | 135769 / 8 | 40207 | 95562 | 135769 |
| Fuzzy_Attack_dataset.csv → Fuzzy_dataset.csv | 3838860 / 3838861 | 142180 / 0 | 47769 | 94411 | 142180 |
| Spoofing_the_drive_gear_dataset.csv → Gear_dataset.csv | 4443142 / 4443143 | 164560 / 22 | 70090 | 94470 | 164560 |
| Spoofing_the_RPM_gauge_dataset.csv → RPM_dataset.csv | 4621702 / 4621703 | 171174 / 4 | 76637 | 94537 | 171174 |

四组全正常图的 train/val/test 数量依次为：`0_1` 66894/19112/9556；`0_2` 66088/18882/9441；`0_3` 66129/18894/9447；`0_4` 66176/18908/9453。主五类共 271327 张；附加全正常窗口共 378980 张。主模型读取 `DWParNet/train.py:29,34,47` 与 `predict.py:32,39` 的 `data_sequential_img/train|val|test`；`0_*` 是平行目录，不在这些 ImageFolder 根目录中。

## 重复、重叠、时间邻近及泄漏判断

| 事项 | 本轮证据 | 判断 |
|---|---|---|
| 跨集合同名文件 | 每类编号 train、val、test 范围互斥且连续；`data_audit_probe.py:30-45` 的目录统计 | 对现有 15 个主目录，**同类同编号**未跨集合；不同类仍可能同名，不能以文件名判重。 |
| 相同文件字节、不同文件名但像素相同、跨类别像素冲突 | `data_audit_probe.py:51-104` 抽样 930 张，文件 SHA256 和 RGB 像素 SHA256 的**全部重复组**均为 0，跨集合/跨类重复组也均为 0；930 张原生 RGB、尺寸 9×9 | **仅抽样未发现**；没有完成 271327 张主图或 650307 张全部图的全量去重，不能宣布不存在重复/标签冲突。 |
| 共享原始报文的窗口 | `img_generator_seq.py:40-63` 每 27 行清空，步长 27；`split_*.py` 只移动文件 | **按所示生成代码生成时可证明窗口不重叠**，同源相邻图不共享原始 CSV 行。现有 PNG 是否逐张由该精确脚本生成仍无全量像素核验。 |
| 时间紧邻 | `img_generator_seq.py:55-60` 顺序编号；目录边界如 `train/0/25637.png` 与 `val/0/25638.png` | 纯正常源若按该脚本生成，这两张代表**连续两个 27 行块**，间隔 0 个完整窗口；val/test 边界同理。攻击类编号相邻只保证是连续的攻击窗口，期间可能有全正常窗口，真实时间差需标签/时间戳映射。 |
| 归一化使用测试数据 | `img_generator_seq.py:15,18-20` 在划分前对整份 CSV `fit_transform`，`split_trainset.py:26-47`、`split_testset.py:28-53` 其后移动图像 | **代码层面可确定的测试/验证特征分布参与预处理拟合**。这是可明确指出的数据依赖；不等同于证明有跨集合相同原始报文。 |

当前历史划分保留作历史对照可以，但**不建议作为后续正式消融和期刊主结果的唯一依据**：时间边界无隔离，且预处理拟合范围包括后续验证/测试数据。见 `split_trainset.py:33-47`、`split_testset.py:35-53`、`img_generator_seq.py:18-20`。更严格的实施设计在 `LEAKAGE_SAFE_SPLIT_PLAN.md`。

## Unresolved Questions

1. 现有每张 PNG 是否与当前 CSV、当前 `img_generator_seq.py` 完全一致？缺少生成日志/逐张像素重建证明；`README.md:16` 仅说明手工换路径运行。
2. 攻击类每个文件名对应的**全局窗口号、精确原始行区间和时间戳**是多少？攻击/正常计数分离；需流式扫描 `PreprocessedData/*_dataset.csv` 的 Label 列和原始时间戳，不在本轮轻量检查范围内。
3. 主类 1–3 与源文件的实际历史配置、`0_*` 从 `train/0_*` 到平行目录的迁移过程是否有记录？目前只有 README、代码及总数对应。
4. 全量跨集合字节/像素重复、跨类别冲突的真实数量是多少？930 张样本不能外推。
5. 各源采集会话与场景边界在哪里？原始 CSV 第 0 列有时间值（例：`OriginalDataset/Spoofing_the_RPM_gauge_dataset.csv:1`），预处理没有保留它；五份文件是否各包含多个独立会话尚无元数据证明。
