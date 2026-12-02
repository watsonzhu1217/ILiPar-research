# 13 模型无更新计算测量

冻结 main/tag：`2d36a9ae6f8b1de06ec22e3f3593b0b510575f75` / `formal-training-v1.0`。有界测量时审核分支 HEAD：`1a7d88c5bab3558b786b6fdc44aa925b221f9dbf`。源代码：`26_formal_training_readiness/scripts/benchmark_round26b.py`、`18_independent_training_pipeline/pipeline/data_io.py`、`24_formal_training_engine/engine/worker.py`。

模型由 `engine/worker.py:_make_model()` 构造，C2/C4 直接处理组初始 SHA 与配对构建 SHA 相等；时序模型经 `pipeline/model_factory.py:build_model()` 和 `models/forward_adapters.py` 使用 `correct` 顺序。输入 [16,3,9,9]，五类 logits，CrossEntropyLoss。Train 只做 `forward/backward`，每批 `model.zero_grad(set_to_none=True)`；Val 用 `eval()` 与 `torch.no_grad()`。无正式优化器，无参数更新。

下表单位毫秒，均值来自每模型 96 Train 和 48 Val 测量批；Train 全批包含读取、传输、前向、反向及同步，分项不再额外相加。GPU 峰值为 `torch.cuda.max_memory_allocated`，不等于整卡显存占用。逐批原始值和窗口差异见 `reports/round26b_model_timings.json`。

| 模型 | 参数 | Train全批 | 前向+Loss | 反向 | Val全批 | GPU分配峰值MiB | 初态恢复 |
|---|---:|---:|---:|---:|---:|---:|---|
| DWPar | 2,427,813 | 15.82 | 2.04 | 1.77 | 5.86 | 51.8 | PASS |
| STPar | 374,410 | 10.71 | 3.01 | 2.86 | 5.54 | 57.3 | PASS |
| IDWPar_100 | 2,430,117 | 8.28 | 2.45 | 2.07 | 5.43 | 51.9 | PASS |
| IDWPar_075 | 1,370,045 | 10.35 | 3.30 | 2.70 | 5.89 | 55.4 | PASS |
| IDWPar_050 | 611,669 | 9.43 | 3.09 | 2.35 | 5.69 | 56.3 | PASS |
| ISTPar_100 | 373,226 | 10.97 | 3.65 | 3.22 | 6.25 | 43.3 | PASS |
| ISTPar_075 | 272,514 | 10.11 | 3.32 | 3.01 | 5.23 | 45.4 | PASS |
| ISTPar_050 | 178,586 | 10.18 | 3.55 | 2.71 | 5.27 | 43.9 | PASS |
| CANet | 6,125 | 6.32 | 0.97 | 1.29 | 4.56 | 34.7 | PASS |
| EfficientNetB0 | 4,013,953 | 25.70 | 10.43 | 10.65 | 9.80 | 56.2 | PASS |
| MobileNetV3Small | 1,522,981 | 20.58 | 8.16 | 7.02 | 9.64 | 69.2 | PASS |
| IDWPar_100_SB | 2,427,813 | 8.90 | 2.37 | 1.91 | 5.49 | 98.8 | PASS |
| ISTPar_100_LSTM | 376,714 | 10.83 | 3.30 | 3.05 | 7.16 | 73.1 | PASS |

13/13 通过有限 logits/loss/梯度检查，13/13 经 `load_state_dict(strict=True)` 恢复到构建前 state_dict 的逐 Tensor 完全相等。BN 的运行统计在 Train 测量中会暂时改变，之后恢复；模型不保存。每模型实际 Wall Time、GPU reserved 峰值、剩余显存和初始化耗时均见原始 JSON。EfficientNetB0 和 MobileNetV3Small 最慢；CANet 最快。有限时间测量不代表正式模型效果或完整 Epoch。
