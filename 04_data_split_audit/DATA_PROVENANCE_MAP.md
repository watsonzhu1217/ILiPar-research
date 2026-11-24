# DATA_PROVENANCE_MAP

## 路径与转换

下表是**现存文件的候选来源对应**，不是当年的运行日志：`LiPar-main/DataProcessing/data_process.py:6,41` 当前读取 `../Car-Hacking Dataset/...` 并写 `./DataProcess/RPM_dataset.csv`，`data_process_normal.py:5,25` 也使用与现存 `OriginalDataset/`、`PreprocessedData/` 不同的路径。原脚本不能仅凭现有路径原样复现这些文件；行数与首行转换提供额外佐证，但没有全文件内容级比对。

| 标签 | 原始文件 | 处理后文件 | 图像目录 | 映射证据 |
|---|---|---|---|---|
| 0 正常 | `LiPar-main/OriginalDataset/normal.csv` | `LiPar-main/DataProcessing/PreprocessedData/normal_dataset.csv` | `LiPar-main/DataProcessing/data_sequential_img/{train,val,test}/0` | `data_process_normal.py:5-25`; `README.md:15-16`; 原始 988872 行 = 36624×27，目录也有 36624 张。**强数量对应，缺像素逐张证明**。 |
| 1 DoS | `LiPar-main/OriginalDataset/DoS_Attack_dataset.csv` | `LiPar-main/DataProcessing/PreprocessedData/DoS_dataset.csv` | 主类 `{train,val,test}/1`；全正常 `{0_train,0_val,0_test}/0_1` | `README.md:15-16`; 40207＋95562 = floor(3665771/27)。**强数量对应，缺历史路径配置**。 |
| 2 Fuzzy | `LiPar-main/OriginalDataset/Fuzzy_Attack_dataset.csv` | `LiPar-main/DataProcessing/PreprocessedData/Fuzzy_dataset.csv` | 主类 `{train,val,test}/2`；全正常 `{0_train,0_val,0_test}/0_2` | `README.md:15-16`; 47769＋94411 = 3838860/27。**强数量对应，缺历史路径配置**。 |
| 3 Gear | `LiPar-main/OriginalDataset/Spoofing_the_drive_gear_dataset.csv` | `LiPar-main/DataProcessing/PreprocessedData/Gear_dataset.csv` | 主类 `{train,val,test}/3`；全正常 `{0_train,0_val,0_test}/0_3` | `README.md:15-16`; 70090＋94470 = floor(4443142/27)。**强数量对应，缺历史路径配置**。 |
| 4 RPM | `LiPar-main/OriginalDataset/Spoofing_the_RPM_gauge_dataset.csv` | `LiPar-main/DataProcessing/PreprocessedData/RPM_dataset.csv` | 主类 `{train,val,test}/4`；全正常 `{0_train,0_val,0_test}/0_4` | `data_process.py:6,9-13,41`; `img_generator_seq.py:12,35-36`; 76637＋94537 = floor(4621702/27)。当前脚本直接指定源/输出；现有 PNG 同源性尚未逐张验证。 |

以上所有相对路径以工作区根目录为基准；图像目录前缀均为 `LiPar-main/DataProcessing/data_sequential_img/`。CSV 行数命令：`rg -c '^' -- <上述文件>`；目录数量/编号命令：`& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\04_data_split_audit\data_audit_probe.py'`，实现位于 `data_audit_probe.py:22-45`。映射算法的源码依据为 `LiPar-main/DataProcessing/img_generator_seq.py:40-63`。

首行内容核对命令：对每个攻击源执行 `Get-Content <OriginalDataset/文件> -TotalCount 1` 与 `Get-Content <PreprocessedData/文件> -TotalCount 2 | Select-Object -Last 1`。DoS `0316,05,21,68,…,6f,R` → `790,5,33,104,…,111,R`；Fuzzy `0545,d8,…,8a,…,R` → `1349,216,…,138,…,R`；Gear `0140,00,…,10,29,2a,24,R` → `320,0,…,16,41,42,36,R`；RPM `0316,05,22,68,…,75,R` → `790,5,34,104,…,117,R`。这些值符合 `data_process.py:29-38` 的十六进制转换；它们仍只验证首行，不证明整个文件及图像全链一致。

## 图像编号 → 原始行区间

定义 `w` 为某一处理后 CSV 从第 1 个完整 27 行块起的**全局窗口序号**。该窗口对应处理后 CSV 的 0 基数据行 `[27(w−1),27w−1]`，对应含表头的处理后 CSV 物理行 `27(w−1)+2 … 27w+1`。原始 CSV 在现有处理代码使用 `header=None`，对应原始物理行 `27(w−1)+1 … 27w`。公式由 `img_generator_seq.py:40-63` 得出；处理后 CSV 首行表头见 `PreprocessedData/RPM_dataset.csv:1` 等。

- **纯正常源：**所有窗口都为 `R`（`data_process_normal.py:22`），故现有主类 0 的文件名 `n.png` 在代码规则下对应 `w=n`。例如 `train/0/25637.png` → 原始物理行 692173–692199；`val/0/25638.png` → 692200–692226。`val/0/32962.png` → 889948–889974；`test/0/32963.png` → 889975–890001。上述是**基于脚本与连续编号的推导映射**，尚未将 PNG 解码后与重新生成的像素逐项核对。正常原始文件第 1 行是类似表头的内容，却被 `data_process_normal.py:8` 当成数据；因此 `1.png` 的第一条并非真实 CAN 报文（见 `OriginalDataset/normal.csv:1`、`PreprocessedData/normal_dataset.csv:2`）。
- **攻击源：**主类 `n.png` 是按顺序遇到的第 `n` 个“27 行块中至少一条 `T`”的窗口；同源 `0_k/n.png` 是第 `n` 个全 `R` 窗口。两个计数器彼此独立（`img_generator_seq.py:31-32,55-60`），所以仅凭文件名**不能**计算全局 `w` 或原始行区间。需按 CSV 的 Label 列作一次顺序扫描，记录每个窗口是否含 `T`，再生成 `source, w, raw_start, raw_end, label, image_path, split` 清单。当前未做这项大规模扫描。
- **划分后的文件名：**`split_trainset.py:38-47`、`split_testset.py:44-53` 使用 `shutil.move` 保留原数字名，故在代码规则下编号可以跨 train/val/test 延续，不会因为划分重新编号。

原始时间戳在攻击文件第 0 列、正常文件第 1 列的样例见 `OriginalDataset/Spoofing_the_RPM_gauge_dataset.csv:1`、`OriginalDataset/normal.csv:2`；两种预处理的 `usecols` 均不选取该列（`data_process.py:9`、`data_process_normal.py:8`）。**能用行号确定记录相邻；没有时间戳映射时不能声称相隔多少毫秒或属于相同会话。**

## 现有文件范围

所有主类的 train→val→test 编号紧接，详见 `DATA_SPLIT_AUDIT.md` 的目录表。四个附加全正常类的 train/val/test 数量依次是 `0_1` 66894/19112/9556、`0_2` 66088/18882/9441、`0_3` 66129/18894/9447、`0_4` 66176/18908/9453；这些位于 `data_sequential_img/0_train`、`0_val`、`0_test`。`DWParNet/train.py:29,34,47` 和 `DWParNet/predict.py:32,39` 读取主 `train|val|test` 目录，附加目录不在其根路径下。

## Unresolved Questions

1. 当前图像是否精确由这些 CSV 和这些源码版本生成；需要逐张或足够覆盖的再现核验，不能只凭计数等式认定。
2. 攻击类每个文件名的全局窗口序号及原始时间戳；需要流式 Label/时间戳清单。
3. 原始文件内部是否有独立采集会话及其边界；当前路径与源码没有会话 ID 字段（`data_process.py:9-13`、`data_process_normal.py:8-12`）。
4. `0_*` 目录从生成脚本指定的 `train/0_*` 迁移至当前平行目录的具体步骤；当前三个脚本没有记录。
