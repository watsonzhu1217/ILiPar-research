# 独立合成 Adam 与 Checkpoint

冻结 main/tag：`2d36a9ae6f8b1de06ec22e3f3593b0b510575f75` / `formal-training-v1.0`。有界测量时审核分支 HEAD：`1a7d88c5bab3558b786b6fdc44aa925b221f9dbf`。源代码：`26_formal_training_readiness/scripts/benchmark_round26b.py`、`18_independent_training_pipeline/pipeline/data_io.py`、`24_formal_training_engine/engine/worker.py`。

`benchmark_round26b.py:synthetic_adam_and_checkpoint()` 按正式模型参数形状创建完全独立的 CUDA Parameter 并检查 storage 指针不共享；每模型 4 次合成 Adam step。`checkpoint_probe_round26b.py` 另在独立合成参数上做 1 次 step，使用 `engine/checkpoints.py:save_checkpoint()` 和 `load_checkpoint(weights_only=True)` 保存及验证格式正确的合成 Last/Best。文件仅写入被 Git 忽略的独特 `24_formal_training_engine/outputs/round26b-*` 目录，校验后只删除本轮新建的大文件；历史产物未动。

| 模型 | Adam首步ms | 稳定步中位ms | 稳定步P95ms | Adam状态MiB | Last MiB | Best MiB | Last保存+fsync+SHA ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| DWPar | 81.99 | 0.54 | 0.70 | 18.5 | 27.9 | 9.3 | 65.37 |
| STPar | 3.17 | 0.59 | 0.61 | 2.9 | 4.4 | 1.5 | 20.82 |
| IDWPar_100 | 4.31 | 0.73 | 1.35 | 18.5 | 27.9 | 9.3 | 67.73 |
| IDWPar_075 | 3.30 | 0.66 | 0.74 | 10.5 | 15.8 | 5.3 | 43.48 |
| IDWPar_050 | 3.33 | 0.85 | 1.15 | 4.7 | 7.1 | 2.4 | 33.11 |
| ISTPar_100 | 2.94 | 0.69 | 0.81 | 2.8 | 4.4 | 1.5 | 25.32 |
| ISTPar_075 | 3.65 | 0.75 | 0.79 | 2.1 | 3.2 | 1.1 | 21.12 |
| ISTPar_050 | 2.89 | 0.77 | 0.79 | 1.4 | 2.2 | 0.7 | 20.10 |
| CANet | 0.72 | 0.16 | 0.28 | 0.0 | 0.1 | 0.0 | 6.41 |
| EfficientNetB0 | 17.00 | 2.68 | 2.80 | 30.6 | 46.4 | 15.6 | 132.47 |
| MobileNetV3Small | 8.66 | 1.59 | 1.87 | 11.6 | 17.7 | 5.9 | 85.72 |
| IDWPar_100_SB | 2.36 | 0.60 | 0.65 | 18.5 | 27.9 | 9.3 | 64.65 |
| ISTPar_100_LSTM | 3.21 | 0.74 | 0.79 | 2.9 | 4.4 | 1.5 | 22.56 |

39 任务按每任务保留 Last×2 与 Best×1 的实测合成文件大小求和约 1.30 GiB，未计日志、文件系统分配单元和安全余量。合成 Adam 共 65 次 step；正式模型 optimizer step 为 0。合成参数不保留真实模型的梯度布局与 CUDA 调度，Adam 值仅是增量成本近似；Checkpoint 不包含真实训练结果，但载荷结构通过现有验证器。
