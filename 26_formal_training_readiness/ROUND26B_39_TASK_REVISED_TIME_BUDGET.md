# 39 任务时间预算重估

冻结 main/tag：`2d36a9ae6f8b1de06ec22e3f3593b0b510575f75` / `formal-training-v1.0`。有界测量时审核分支 HEAD：`1a7d88c5bab3558b786b6fdc44aa925b221f9dbf`。源代码：`26_formal_training_readiness/scripts/benchmark_round26b.py`、`18_independent_training_pipeline/pipeline/data_io.py`、`24_formal_training_engine/engine/worker.py`。

数学工作量：每 Epoch Train=⌈308,995/16⌉=19,313 批，Val=⌈99,466/16⌉=6,217 批；39 任务最大 30 Epoch 为 Train 22,596,210、Val 7,273,890 批。各模型独立计算 `Ntrain×(实测同步Train批次+合成Adam稳定步)+Nval×实测同步Val批次+合成Last/Best保存+额外Epoch假设`。另将每任务模型初始化与数据文件枚举计入启动项。完整公式、39 行任务明细和 10/20/30 Epoch 敏感性数据见 `reports/round26b_budget.json`，由 `scripts/summarize_round26b.py:calculate()` 重算。

| 模型 | 乐观单Epoch小时 | 基准单Epoch小时 | 保守单Epoch小时 | 基准三Seed×30Epoch小时 |
|---|---:|---:|---:|---:|
| DWPar | 0.072 | 0.127 | 0.197 | 11.4 |
| STPar | 0.069 | 0.092 | 0.207 | 8.3 |
| IDWPar_100 | 0.056 | 0.078 | 0.169 | 7.0 |
| IDWPar_075 | 0.067 | 0.091 | 0.204 | 8.2 |
| IDWPar_050 | 0.062 | 0.086 | 0.199 | 7.7 |
| ISTPar_100 | 0.070 | 0.096 | 0.228 | 8.7 |
| ISTPar_075 | 0.066 | 0.088 | 0.191 | 8.0 |
| ISTPar_050 | 0.066 | 0.089 | 0.189 | 8.0 |
| CANet | 0.040 | 0.058 | 0.130 | 5.2 |
| EfficientNetB0 | 0.164 | 0.215 | 0.482 | 19.4 |
| MobileNetV3Small | 0.136 | 0.174 | 0.331 | 15.7 |
| IDWPar_100_SB | 0.059 | 0.080 | 0.156 | 7.2 |
| ISTPar_100_LSTM | 0.073 | 0.097 | 0.186 | 8.8 |

| 情景 | 10 Epoch小时 | 20 Epoch小时 | 30 Epoch小时 | 30 Epoch按24h天 | 按12h天 | 按8h天 |
|---|---:|---:|---:|---:|---:|---:|
| optimistic | 30.1 | 60.2 | 90.2 | 3.8 | 7.5 | 11.3 |
| baseline | 41.2 | 82.4 | 123.5 | 5.1 | 10.3 | 15.4 |
| conservative | 86.2 | 172.3 | 258.4 | 10.8 | 21.5 | 32.3 |

乐观使用实测批次与合成Adam中位数，额外 Epoch 开销取 0；基准使用均值×1.25、另加每 Epoch 15 秒；保守使用 P95×2、另加每 Epoch 60 秒。倍率和额外秒数属于**情景假设**，不是置信区间，也不是实测长时间频率降档。Checkpoint 每 Epoch 假设 Last+Best 都保存，可能高估 Best 写盘。读取、传输与计算已包含在同步全批时间中，未再次相加。

Round 26-A 旧三档 30 Epoch 为 179.6 / 582.3 / 1829.7 小时，来自统一人为批次假设。本轮 30 Epoch 为 90.2 / 123.5 / 258.4 小时，来自 13 模型分别测速。降低的主因是 9×9 PNG 缓存条件下的实测批次仅数毫秒至数十毫秒；长时温控、真正 Adam 布局、正式指标与事务成本、磁盘缓存变化尚未实测。10/20 Epoch 只是工作量敏感性，不能预测 EarlyStopping。

测速进程没有调用正式训练入口的 `r20.reproducibility.seed_strict()`，因此其 CUDA 确定性算法开关与正式 Worker 未经等价核验。这是预算外推的额外限制；本轮未以重新读取 Train/Val 图片的方式消除该缺口。
