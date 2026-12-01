# 05 两棵源码树的预处理版本差异

基准 `15a35b9944cc11ed698324566dcc13b9481a8dac`。候选原始树的实际嵌套路径为 `LiPar-main_new/LiPar-main/DataProcessing/`；后续树为 `LiPar-main/DataProcessing/`。只读比较命令：`Get-FileHash <path> -Algorithm SHA256` 与 `& 'C:\Program Files\Git\cmd\git.exe' diff --no-index -U1 -- <candidate> <later>`；本轮未运行任何数据处理脚本。

| 文件 | 哈希/源码结论 | 行为影响 |
| --- | --- | --- |
| `data_process.py` | 两树 SHA-256 均 `19D9696E4FAF75CDC7BBAE46A019B97C48B7285EA3B940CA6D1A9EA173E217EB`。后续树 `:6,9-13,16-41` 读取攻击 CSV，取 CAN ID、8 字节和 Label，填缺失并将十六进制转十进制。 | 逐字节相同；无版本差异。 |
| `data_process_normal.py` | 两树 SHA-256 均 `9BF77008F0A55DD2145BA6A76D9793691D4250E24422A50AE7B6594B01044C36`。后续树 `:5,8-25` 取另一组列，填缺失，加入 `R` 标签；没有攻击脚本的十六进制转换。 | 逐字节相同；正常/攻击预处理**本身不同**，是来源差异之一。 |
| `img_generator_seq.py` | 候选 SHA `A6F66E6760FDEF2C18312310B63F271CCA34F40801D5639BF0696A7ED191D981`；后续 SHA `96A2693FEF2A0A56715289230DCA05D9FF5B5475ACF55E33D3C39B49867A8CC3`。候选 `:10-11,33-38` 用相对路径与普通 `range`；后续 `:11-12,35-40` 改旧电脑 `F:` 绝对路径并加 `tqdm`；后续 `:66-67` 加输出。 | `QuantileTransformer.fit_transform`、27 行窗口、标签/保存核心逻辑一致（后续 `:17-23,40-63`；候选对应 `:15-21,38-61`）。现有绝对路径在此工作区不可直接复跑。 |
| `split_trainset.py` | 候选 SHA `0B311783D627F056E47FCA18ECF0088B12FB51BD1BA9C3EEA9626ECDC57803D4`；后续 SHA `DABCE64BA21689AEFE565A0B008906F3CE2A7CBF7F9E1E39687795587DE62F18`。候选 `range(start,sum)`；后续 `:33-47` 为 `range(start+1,sum+1)`，另改路径。 | **会改变边界文件**：后续选择编号 `start+1..sum`，候选选择 `start..sum-1`。两者数量相同但归属不同。 |
| `split_testset.py` | 候选 SHA `27F6B8FCEB293480D860E944B4FA70EB28E135B0DE40F9CFCC854C5FE3B0CC51`；后续 SHA `8252B0AA56B9E6966BBEF4860234D3E2B2C5D11E751DD0453BD63CCAB23BC4AB`。候选 `range(start_v,sum+sum_v)`；后续 `:35-53` 为 `range(start_v+1,sum+sum_v+1)`，另改路径与进度条。 | **会改变 val/test 边界文件**；属于实际分割语义差异，不能只称路径调整。 |

**代码证实**：后续图像脚本 `LiPar-main/DataProcessing/img_generator_seq.py:15-20` 对整个当前输入 CSV 的数值列执行一次 `fit_transform`；`README.md:15-16` 要求逐文件更改路径重复运行。因此各来源分别拟合分位数，且拟合包含日后被划为 val/test 的行。`data_process.py:9` 与 `data_process_normal.py:8` 均不保留时间戳列；原始文件时间戳只能通过行序重连。**合理推测**：独立拟合可能留下来源特征，也造成数据划分前的统计信息使用；具体影响量尚无验证。详见 [SOURCE_CLASS_CONFOUNDING_AUDIT.md](SOURCE_CLASS_CONFOUNDING_AUDIT.md)。

## Unresolved Questions

- 现有 PNG 究竟由哪一树、哪一组临时路径配置/依赖版本生成，没有完整运行日志或逐像素重建证据。只读行数与首行对应见 `04_data_split_audit/DATA_PROVENANCE_MAP.md:5-17`。
- 旧版划分脚本是否曾用于现存目录，不可仅凭源码版本断定；现存边界目录与后续版逻辑一致，见 `04_data_split_audit/DATA_SPLIT_AUDIT.md:27-35`。
