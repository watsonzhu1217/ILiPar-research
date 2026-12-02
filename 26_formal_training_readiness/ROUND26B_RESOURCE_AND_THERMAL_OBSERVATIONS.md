# 资源与热状态观察

冻结 main/tag：`2d36a9ae6f8b1de06ec22e3f3593b0b510575f75` / `formal-training-v1.0`。有界测量时审核分支 HEAD：`1a7d88c5bab3558b786b6fdc44aa925b221f9dbf`。源代码：`26_formal_training_readiness/scripts/benchmark_round26b.py`、`18_independent_training_pipeline/pipeline/data_io.py`、`24_formal_training_engine/engine/worker.py`。

`benchmark_round26b.py:monitor()` 在开始、文件枚举后、每模型前后和两窗口之间采样；共 55 个带 UTC 时间戳的 nvidia-smi / 电源 / 磁盘记录（逐条见原始 JSON）。GPU 为 RTX 5060 Laptop；PyTorch 2.7.1+cu128，CUDA runtime 12.8，cuDNN 90701。采样到 GPU 温度最高 52°C、功耗最高 33.03W、利用率最高 44%、整卡显存已用最高 2607MiB。最低可用磁盘空间 152.19GiB。所有电源采样 AC=1。

Windows 平衡电源方案只读 `powercfg /q SCHEME_CURRENT SUB_SLEEP STANDBYIDLE` 返回交流睡眠 0 秒（从不）；`HIBERNATEIDLE` 返回交流休眠 0x708=1800 秒。短时无异常不能排除长时温控或休眠；本轮未更改设置。`Get-CimInstance Win32_Processor` 因访问被拒而未取得 CPU 利用率，应标为不可用。

原始测量进程中 Windows `GetCurrentProcess` 的 ctypes 返回类型未声明为指针，故 CPU RSS 采样为 null；已在脚本修正句柄声明，**未重复实际 PNG 测速**。随后独立仅枚举文件名、构造 CPU 模型的补测（`reports/round26b_cpu_memory_supplement.json`）在枚举前工作集 486.8 MiB、枚举后 664.1 MiB，模型构造采样最高 711.4 MiB，PNG 解码 0；这些不是与 GPU 批次同步取得的正式峰值。原始测量 CPU 利用率和工作集峰值均无法可靠补填。
