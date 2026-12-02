# Round 26-B 有界测量方案与实际范围

冻结 main/tag：`2d36a9ae6f8b1de06ec22e3f3593b0b510575f75` / `formal-training-v1.0`。有界测量时审核分支 HEAD：`1a7d88c5bab3558b786b6fdc44aa925b221f9dbf`。源代码：`26_formal_training_readiness/scripts/benchmark_round26b.py`、`18_independent_training_pipeline/pipeline/data_io.py`、`24_formal_training_engine/engine/worker.py`。

本轮仅对 Train/Val 实图进行两段固定窗口测量；13 个模型，每段 Train 48 批、Val 24 批；每段预热 Train 4 批、Val 2 批。Batch=16、CUDA FP32、`num_workers=0`、`pin_memory=False`、Train shuffle=True、Val shuffle=False、无加权交叉熵。全局上限 60 分钟，脚本在每批开始前检查期限。实际命令：`python -B 26_formal_training_readiness/scripts/benchmark_round26b.py --output 26_formal_training_readiness/reports/round26b_model_timings.json`。

`benchmark_round26b.py:verify_identity()` 核对审核分支、39 任务、五项冻结文件 SHA、未授权状态及数据 COMPLETE 标记；`safe_split()` 拒绝 Test；`datasets_with_counter()` 只枚举 Train/Val 名称并计数每次真实解码；`one_window()` 将文件读取、CPU→GPU、前向与反向分开计时。每阶段用 `torch.cuda.synchronize()`，所以分项时间含同步开销，不等于无额外同步的持续训练吞吐。`synthetic_adam_and_checkpoint()` 只在独立参数上调用 Adam。

执行结果：13/13 模型完成；Train PNG 解码 21,632 次，Val 10,816 次，Test 0 次；真实模型 `optimizer.step()` 0 次。每模型 96 Train 测量批 + 8 预热批、48 Val 测量批 + 4 预热批。逐批记录见 `reports/round26b_model_timings.json`；其输入路径由 `pipeline/constants.py:DATASET_REL` 指向已冻结的完整数据集。

合成 Checkpoint 另运行 `python -B 26_formal_training_readiness/scripts/checkpoint_probe_round26b.py`，不读 PNG。CPU 内存补测仅枚举文件名并建立 CPU 模型，未解码 PNG。未启动正式 Run，未写入 `training_runs/`。
