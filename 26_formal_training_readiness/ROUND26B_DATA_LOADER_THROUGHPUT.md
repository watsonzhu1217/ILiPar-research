# Train/Val 加载耗时

冻结 main/tag：`2d36a9ae6f8b1de06ec22e3f3593b0b510575f75` / `formal-training-v1.0`。有界测量时审核分支 HEAD：`1a7d88c5bab3558b786b6fdc44aa925b221f9dbf`。源代码：`26_formal_training_readiness/scripts/benchmark_round26b.py`、`18_independent_training_pipeline/pipeline/data_io.py`、`24_formal_training_engine/engine/worker.py`。

`FixedClassImageFolder` 的全名枚举在 Train 为 7.376 秒（308,995 项），Val 为 2.678 秒（99,466 项）；每模型 DataLoader 构造与迭代器构造另见逐批 JSON。文件枚举不等于 PNG 解码。`data_io.py:load_png()` 要求 RGB、9×9、FP32 ToTensor。

下表为 `next(iterator)` 含 PNG 解码的毫秒数；P90/P95/标准差来自每模型两段各 48 或 24 个实测批，首批时间另存原始 JSON。窗口 1 是较早测量，窗口 2 是后续测量；未清除 Windows 文件缓存。

| 模型 | 集合 | 窗口1均值 | 窗口2均值 | 中位数 | P90 | P95 | 标准差 |
|---|---|---:|---:|---:|---:|---:|---:|
| DWPar | train | 16.91 | 6.75 | 6.93 | 8.34 | 8.69 | 48.02 |
| DWPar | val | 5.51 | 3.53 | 4.75 | 6.07 | 6.16 | 1.08 |
| STPar | train | 5.31 | 3.93 | 4.37 | 6.10 | 6.33 | 1.05 |
| STPar | val | 3.79 | 3.83 | 3.35 | 5.30 | 5.72 | 0.93 |
| IDWPar_100 | train | 3.62 | 3.51 | 3.40 | 4.28 | 4.60 | 0.46 |
| IDWPar_100 | val | 3.38 | 3.93 | 3.56 | 4.43 | 4.65 | 0.52 |
| IDWPar_075 | train | 4.27 | 3.96 | 3.98 | 5.13 | 5.28 | 0.65 |
| IDWPar_075 | val | 3.72 | 3.30 | 3.39 | 4.15 | 4.82 | 0.65 |
| IDWPar_050 | train | 3.78 | 3.76 | 3.52 | 4.67 | 4.93 | 0.61 |
| IDWPar_050 | val | 3.65 | 3.19 | 3.04 | 4.59 | 5.05 | 0.87 |
| ISTPar_100 | train | 3.92 | 3.84 | 3.56 | 4.99 | 5.31 | 0.75 |
| ISTPar_100 | val | 3.38 | 3.51 | 3.11 | 4.21 | 4.68 | 0.60 |
| ISTPar_075 | train | 3.56 | 3.64 | 3.35 | 4.31 | 4.58 | 0.55 |
| ISTPar_075 | val | 3.15 | 3.12 | 3.16 | 3.46 | 3.63 | 0.28 |
| ISTPar_050 | train | 3.72 | 3.72 | 3.74 | 4.23 | 4.39 | 0.44 |
| ISTPar_050 | val | 3.31 | 3.01 | 3.01 | 3.63 | 3.70 | 0.35 |
| CANet | train | 3.96 | 3.77 | 3.71 | 4.96 | 5.42 | 0.75 |
| CANet | val | 3.61 | 3.25 | 3.40 | 3.88 | 4.19 | 0.57 |
| EfficientNetB0 | train | 3.95 | 4.80 | 4.23 | 5.45 | 5.78 | 0.76 |
| EfficientNetB0 | val | 3.34 | 4.01 | 3.70 | 4.33 | 4.63 | 0.50 |
| MobileNetV3Small | train | 5.08 | 5.25 | 5.15 | 6.03 | 6.30 | 0.68 |
| MobileNetV3Small | val | 4.46 | 4.63 | 4.56 | 4.98 | 5.03 | 0.47 |
| IDWPar_100_SB | train | 4.41 | 4.44 | 4.33 | 5.05 | 5.18 | 0.44 |
| IDWPar_100_SB | val | 3.99 | 3.89 | 3.92 | 4.12 | 4.29 | 0.22 |
| ISTPar_100_LSTM | train | 4.24 | 4.38 | 4.22 | 4.87 | 5.13 | 0.41 |
| ISTPar_100_LSTM | val | 4.75 | 4.16 | 4.33 | 5.03 | 5.41 | 0.51 |

Train 与 Val 实际读取分别为 21,632、10,816 次；Test 为 0。DWPar 首段平均读取显著高于次段，并存在长尾，不能称首段是严格冷缓存。读取、传输和计算分项没有在预算中重复相加：预算直接使用同步端到端批次时间，再另加独立合成 Adam 近似值。
