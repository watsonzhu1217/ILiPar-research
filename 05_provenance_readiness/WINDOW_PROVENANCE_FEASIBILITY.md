# 05 CAN 报文到图像的流式溯源可行性

## 已知对应关系与证据等级

**代码证实**：`LiPar-main/DataProcessing/img_generator_seq.py:40-63` 连续取 27 条处理后记录，按行序整形为 9×9×3；第 `w` 个完整窗口的处理后 CSV **0 基数据行**为 `27(w−1)..27w−1`，含表头的物理行是 `27(w−1)+2..27w+1`。四个攻击文件分别维护 `count_attack`、`count_normal`，所以攻击类的 `n.png` 是“第 n 个含 T 窗口”，不是全局第 n 个窗口；同理 `0_i/n.png` 是对应攻击源的第 n 个纯正常窗口（`:30-32,55-63`）。独立正常源全为 `R`（`data_process_normal.py:22`），若现有图确按此脚本顺序生成，`0/n.png` 可推导为第 n 个全局窗口。

**代码/文件证实**：攻击原始 CSV 时间戳在第 0 列，样例 `LiPar-main/OriginalDataset/DoS_Attack_dataset.csv:1`；正常原始 CSV 时间戳在第 1 列，样例 `OriginalDataset/normal.csv:2`。处理代码 `data_process.py:9` 与 `data_process_normal.py:8` 均不选择时间戳。正常 `OriginalDataset/normal.csv:1` 是表头样行，但 `data_process_normal.py:8` 指定 `header=None`；现存 `PreprocessedData/normal_dataset.csv:2` 是对应伪数据行。对于按这段代码重现的数据，窗口 1 的第 1 个原始物理行并非 CAN 报文。

**数量证据**：第 04 轮的只读行数和图片目录核对 `04_data_split_audit/DATA_SPLIT_AUDIT.md:27-49` 显示，Normal 36,624、DoS 135,769、Fuzzy 142,180、Gear 164,560、RPM 171,174 个完整 27 行窗口，与各源主类+`0_i` 数量完全相等。现存主五类 train/val/test 数量及连续编号见同文件 `:31-35`。这支持候选映射，但并不证明逐张像素一致。

## 下阶段流式映射方案（本轮未执行）

1. 先只读记录各原始/处理后 CSV 的大小与 SHA-256、图像目录清单和脚本基准 commit，定义 CSV 读取编码及物理行解释；任何异常表头/坏行必须单列，不默默跳过。当前原始五 CSV 大小为 64,439,516、190,058,708、198,520,767、230,320,414、239,581,936 字节；处理后五 CSV 为 39,375,404、97,088,740、109,901,218、123,428,032、129,987,880 字节（本轮 `Get-ChildItem ... -File | Select Name,Length` 输出）。
2. 用 Python `csv` 模块按行流式读取处理后 CSV 的 Label 和原始 CSV 的时间戳，逐源并行推进两个迭代器；每累计 27 行即写一个 manifest 记录：`source_id, global_window, original_physical_start/end, processed_physical_start/end, start/end_timestamp, attack_T_count, normal_R_count, output_class, within_class_filename, present_split/path`。攻击源分别递增 T 窗口和 R 窗口计数，正常源单独计数。依据 `img_generator_seq.py:40-63`，不需要加载像素或原始全部特征到内存。
3. 将 manifest 的文件名与现有 `train/val/test`、`0_train/0_val/0_test` 清单连接；检查每源总窗口、两种计数、缺文件、重复编号、边界相邻时间差。只有在映射数量与少量按预注册编号重新计算的 PNG 像素均一致后，才把索引关系升级为“验证过的逐图映射”。当前脚本中的历史 `F:` 路径（`img_generator_seq.py:12,35-36`）与现有目录不一致，需在独立审计器中按现有路径读取，不改历史脚本。
4. 时间顺序方案按**每个来源的全局窗口号或恢复的时间戳**分 train/val/test，并在每个边界隔离至少一个完整窗口、另报告实际秒数与消息数；现有 27 行不重叠，故没有共享报文的滑窗交叉（`img_generator_seq.py:40-63`），但边界紧邻（`split_trainset.py:38-47`、`split_testset.py:44-53`）。隔离大小须根据时间相关性和攻击事件长度预先设定，不可由准确率倒推。
5. 归一化需先在原始/清洗记录级确定 split，再**只用训练部分拟合**统一的转换器，并对 val/test 使用 `transform`；这会改变图像像素，必须在获批后生成新版本数据，不能覆盖当前 `data_sequential_img`。现有 `fit_transform` 在分割前对整个来源文件运行（`img_generator_seq.py:15-23`），不能靠移动现有 PNG 修复统计交叉使用。

**资源与执行边界。** 原始+处理后文本约 1.42 GB；完整流式行连接仍是大规模 I/O，用户要求先提出方案，故本轮未执行。当前只读审计无新依赖。新的 manifest 应写到独立目录，命名含数据版本与 commit；正式运行前先提交预计时长、磁盘输出预算与校验抽样方案。单个采集文件划分不能自动保证所有五类在各集合出现；攻击窗口时间分布需要 manifest 后验证。跨场景独立测试还需独立会话元数据，当前未见（`04_data_split_audit/DATA_SPLIT_AUDIT.md:69`）。

## Unresolved Questions

- 当前 PNG 与候选 CSV 的逐张精确对应尚未验证；攻击图文件名不能直接换算为原始行号。
- 窗口间实际时间间隔、会话边界、攻击持续段与边界隔离所需长度尚无全流统计。
- 历史图是否使用当前两树源码的某次路径改写版本与同一 sklearn 版本未有运行日志证明。
