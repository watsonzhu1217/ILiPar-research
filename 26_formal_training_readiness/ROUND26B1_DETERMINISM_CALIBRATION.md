# 严格确定性模式合成校准

`scripts/probe_round26b1.py` 启动两个**独立 Python 子进程**，在导入 Torch 前均设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 与 `PYTHONHASHSEED=20261128`。严格子进程调用 `20_training_protocol_hardening/r20/reproducibility.py:seed_strict(20261128, device='cuda:0')`；默认子进程只设置同种子，用于同输入对照。两者均使用 [16,3,9,9] FP32 合成张量和相同 13 模型工厂，不读取真实 PNG。

严格子进程实测标志：deterministic algorithms=True、cuDNN deterministic=True、benchmark=False、matmul TF32=False、cuDNN TF32=False、默认 dtype=float32；`CUBLAS_WORKSPACE_CONFIG`、`PYTHONHASHSEED` 均正确。默认子进程 deterministic algorithms=False、cuDNN deterministic=False、cuDNN TF32=True。原始标志和环境见 `reports/round26b1_results.json:children.*.flags`。

每模型 Train 3 次预热+12 次测量，Val 1 次预热+8 次测量；下表毫秒，合成 Train 计算=前向+Loss+反向的各段中位数之和。全部 13 模型严格模式成功，无 CUDA 报错；没有构建正式优化器、没有正式 `optimizer.step()`。

| 模型 | 默认合成计算 | 严格合成计算 | 严格/默认比 | 梯度检查 | 独立参数检查 | Val 指标更新 |
|---|---:|---:|---:|---:|---:|---:|
| DWPar | 3.19 | 4.80 | 1.65 | 4.15 | 3.91 | 0.64 |
| STPar | 5.16 | 6.71 | 1.32 | 7.23 | 6.19 | 0.57 |
| IDWPar_100 | 4.78 | 6.07 | 1.24 | 5.56 | 5.27 | 0.28 |
| IDWPar_075 | 4.06 | 5.62 | 1.37 | 5.85 | 5.09 | 0.26 |
| IDWPar_050 | 4.10 | 5.77 | 1.30 | 6.37 | 5.62 | 0.26 |
| ISTPar_100 | 4.76 | 6.81 | 1.39 | 7.35 | 6.92 | 0.38 |
| ISTPar_075 | 4.83 | 7.40 | 1.53 | 7.44 | 7.06 | 0.26 |
| ISTPar_050 | 5.05 | 7.13 | 1.46 | 7.77 | 7.18 | 0.27 |
| CANet | 1.55 | 2.06 | 1.31 | 1.20 | 1.03 | 0.32 |
| EfficientNetB0 | 14.63 | 17.27 | 1.12 | 19.14 | 17.69 | 0.35 |
| MobileNetV3Small | 8.52 | 11.15 | 1.19 | 13.17 | 12.47 | 0.28 |
| IDWPar_100_SB | 3.24 | 5.00 | 1.54 | 4.65 | 4.33 | 0.30 |
| ISTPar_100_LSTM | 5.02 | 8.03 | 1.70 | 7.79 | 7.52 | 0.26 |

13 个模型的严格合成 Train 计算中位数均高于本轮默认子进程；这一观察不能单独归因于 deterministic algorithms，因为 cuDNN TF32 也同时改变。两子进程都设置了 cuBLAS workspace，而 Round 26-B 原始实图测速没有记录这一环境值；本轮使用严格/默认的**合成计算比**只调整旧数据的计算部分，不能称为正式完整 Epoch 的严格确定性实测比。
