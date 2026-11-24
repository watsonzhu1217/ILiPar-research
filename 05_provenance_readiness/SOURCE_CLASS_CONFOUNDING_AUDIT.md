# 05 来源与类别混淆审计

本报告沿用第 04 轮对目录与 CSV 行数的只读核对（`04_data_split_audit/DATA_SPLIT_AUDIT.md:27-49`；`DATA_PROVENANCE_MAP.md:5-17`），本轮仅用 `Get-Item` 验证五份原始 CSV、五份处理后 CSV 仍存在，读取各文件前两行；未全量扫描或重生成图像。下表是**数量强对应的候选链**，不是已逐像素验证的生成记录。

| 任务类 | 原始 CSV → 处理后 CSV → 现有图像 | 主类 / 来源内全正常窗口 |
| --- | --- | ---: |
| 0 Normal | `LiPar-main/OriginalDataset/normal.csv` → `LiPar-main/DataProcessing/PreprocessedData/normal_dataset.csv` → `LiPar-main/DataProcessing/data_sequential_img/{train,val,test}/0` | 36,624 / 无 |
| 1 DoS | `OriginalDataset/DoS_Attack_dataset.csv` → `PreprocessedData/DoS_dataset.csv` → `{train,val,test}/1`；来源内正常在 `{0_train,0_val,0_test}/0_1` | 40,207 / 95,562 |
| 2 Fuzzy | `OriginalDataset/Fuzzy_Attack_dataset.csv` → `PreprocessedData/Fuzzy_dataset.csv` → 主类 `2`，来源内正常 `0_2` | 47,769 / 94,411 |
| 3 Gear | `OriginalDataset/Spoofing_the_drive_gear_dataset.csv` → `PreprocessedData/Gear_dataset.csv` → 主类 `3`，来源内正常 `0_3` | 70,090 / 94,470 |
| 4 RPM | `OriginalDataset/Spoofing_the_RPM_gauge_dataset.csv` → `PreprocessedData/RPM_dataset.csv` → 主类 `4`，来源内正常 `0_4` | 76,637 / 94,537 |

上述相对名均以 `LiPar-main/` 或 `LiPar-main/DataProcessing/` 为前缀，完整绝对/相对位置见 `04_data_split_audit/DATA_PROVENANCE_MAP.md:9-13`。五类主图合计 271,327；四组来源内正常图合计 378,980（`04_data_split_audit/DATA_SPLIT_AUDIT.md:41-49`）。`img_generator_seq.py:40-63` 每 27 行形成一张图，窗口内任一 `T` 则进入当前攻击类目录，否则进入 `0_i`；`README.md:15-16` 描述逐文件运行九组图。`DWtrain_new.py:31,36,51` 和 `STtrain_new.py:36,39,51` 只将主 `train/val` 用作 `ImageFolder` 根，原预测 `STprediction_new.py:40,47` 只用主 `test`。**代码与目录证实**：这四组 `0_i` 没有作为主正常类纳入这些脚本。**未验证**：现存每张 PNG 的精确源行与标签，因为历史路径配置及逐像素对应尚缺。

## 可能的混淆机制

1. **不同正常来源。** 主 0 类来自独立正常记录，攻击类 1–4 分别来自四个攻击文件中至少含一个 `T` 的窗口（`data_process_normal.py:22`；`img_generator_seq.py:43-60`）。即便模型准确，仍不能单凭主五类测试判定它区分的是攻击行为还是采集来源。此为**合理推测的风险**，尚未量化。
2. **来源独立分位拟合。** `img_generator_seq.py:15-23` 对单个整文件、全部数值特征执行 `QuantileTransformer().fit_transform()`，而 `README.md:15-16` 指导逐源重复运行。每份 CSV 有自己的经验分布映射；攻击源和独立正常源的像素尺度不共享同一训练拟合器。拟合发生在按编号 train/val/test 划分前（`split_trainset.py:33-47`、`split_testset.py:35-53`），因此 val/test 的分布参与归一化估计；这是**代码证实的统计交叉使用**，但对指标的影响幅度**未验证**。
3. **源间预处理不对称。** 攻击 CSV 的十六进制字段被转为十进制（`data_process.py:29-38`）；正常 CSV 未做该转换（`data_process_normal.py:8-25`）。现存正常首行 `OriginalDataset/normal.csv:1` 为 `,0,1,...,10`，`header=None`（`:8`）使 `PreprocessedData/normal_dataset.csv:2` 出现伪数据行。是否在 `0/1.png` 中可见仍需取样像素复核。

## 利用 `0_i` 的下一步受控验证（本轮未运行）

固定当前严格加载的六种权重中经审核选定的模型、同一图像变换、同一阈值；从主 `test/0` 与 `0_test/0_1..0_4` 各抽预先登记、按时间/编号覆盖的少量图，均按真实标签 Normal 计算误报率、攻击预测分布与置信度，并报告每来源样本数。先只运行小样本可行性检查，正式全量评估需另行批准。旧主测试结果保留并单独标注“历史划分”。若 `0_i` 的误报显著高于主 0 类，说明来源迁移值得深入调查；若未见差异，也不能排除其他混淆。该方案以 `DATA_SPLIT_AUDIT.md:49` 的独立 `0_test` 数量和 `STprediction_new.py:28-29,47` 的变换/数据根为依据。

## Unresolved Questions

- 各原始 CSV 是否含多个独立采集会话，现有代码与目录未给出会话元数据（`04_data_split_audit/DATA_SPLIT_AUDIT.md:69`）。
- `0_i` 和主类图的逐像素来源映射、同源窗口重叠与跨源重复尚未全量验证。
- 分位归一化与采集来源对预测各自贡献多少，需经过预注册的对照实验才能判断。
