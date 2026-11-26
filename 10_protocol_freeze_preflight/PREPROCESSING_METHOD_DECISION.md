# 统一预处理方法决策

**推荐主方案：B，固定物理范围缩放。** `feature_range_results.json` 对五份原始 CSV 全部 CAN ID 作只读扫描，最小值依来源为 `0` 或 `2`，最大值 DoS/正常/Gear/RPM `0x690`、Fuzzy `0x7FF`；**全部可解析 ID 满足 `0≤ID≤2047`，负数 0、解析错误 0**。`byte_range_results.json` 对有效 DLC 范围内共约 139,210,551 个数据字节检查，五源均为整数且在 `[0,255]`，无解析错误。原始 CSV 没有 IDE/frame-type 位；**数值不超过 0x7FF 不能证明帧必为标准帧**。本版本可预注册“只接受数值 ID≤2047 的当前数据”，未来若有负数、>2047 ID 或需区分扩展帧，必须拒收并建立新版本，不静默截断或混入当前缩放。

只读命令：`& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\10_protocol_freeze_preflight\feature_range_scan.py'`；`& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\10_protocol_freeze_preflight\byte_range_scan.py'`。两份小型 JSON 分别记录逐来源范围、越界/解析异常数。

| 步骤 | B 固定缩放主方案 | A 全训练集统一 QuantileTransformer 对照 |
| --- | --- | --- |
| 九特征 | `[CAN_ID,Data[0],...,Data[7]]`，见 `LiPar-main/DataProcessing/data_process.py:11-13` | 同左 |
| 数值 | CAN ID 将攻击原始十六进制与正常源十进制分别解析为整数；按 `id/2047` 缩放。有效 DLC 字节解析为 0–255 整数，按 `byte/255` 缩放。DLC 外空槽用 0 数值填充，同时保留有效字节掩码于 manifest，不当作真实 0；不增加模型输入通道 | 同一九个原始数值特征，**仅用训练记录统一 fit**，val/test/C 压力源只 transform；DLC 外空槽规则与 B 相同。固定 `n_quantiles=1000`、`output_distribution='uniform'`、`random_state=42`，具体 sklearn 版本及训练样本范围须在实施前锁定；不逐文件拟合 |
| 量化与排布 | 对缩放值先限于 `[0,1]`，乘 255 后向零截断为 `uint8`；每 27 行按原顺序取 27×9，再行优先重排为 RGB 9×9×3；Label 不进入像素。历史 `img_generator_seq.py:15-23,40-63` 仅作为排布参考 | 相同量化与排布 |
| 资源与状态 | 无 fit；逐窗流式转换，常量级内存；保存公式、边界 2047/255、DLC 掩码规则、源码 commit、输入 SHA、输出 PNG/manifest SHA。无随机性，仍记录 seed=42 协议字段 | B 方案候选训练窗约 309,000 张，即约 834 万行×9 特征；仅原始 float64 矩阵约 600 MB，pandas/sklearn 中间副本可能使 RAM 超过 2 GiB。实施前须测量或使用版本锁定的仅训练集确定性抽样、另立敏感性协议；保存 scaler 对象/分位点、训练行索引及 SHA、依赖版本和 seed |

主方案 B 不从 val/test 学统计量，计算和复现边界清楚；从 `feature_range_results.json` 与 `byte_range_results.json` 看，当前数据的取值范围支持该公式。代价是 CAN ID 的数字距离本身不一定表达物理语义，固定缩放可能与历史分位图像的分布显著不同；这必须作为结果解释的一部分。A 更接近旧分位表示，但只有**统一训练集拟合**才符合新协议，且内存/依赖敏感，应预注册为敏感性对照，不按测试准确率倒选。两者新 PNG 都**无需与历史 PNG 逐像素一致**；旧权重和旧准确率只保留为历史参考，不作同条件比较。

本轮未安装 sklearn、未 fit 转换器、未生成 PNG。最终 Python/Numpy/Pillow/sklearn 版本、PNG 编码参数、训练集名单 SHA 和随机种子应在实施前写入冻结 manifest。若任何新输入出现非整数、超范围 ID/字节或缺 IDE 但需要区分帧类型，应拒绝该样本并报告，不自动 clip。
