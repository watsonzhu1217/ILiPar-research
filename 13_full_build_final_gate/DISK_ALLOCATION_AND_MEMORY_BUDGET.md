# 磁盘分配与内存预算

[`measure_allocation.py`](measure_allocation.py) 使用 Windows `GetDiskFreeSpaceW` 获取 4,096 B 分配单元，`GetFileInformationByHandleEx(FileStandardInfo)` 逐文件读取实际 `AllocationSize`。命令与结果见 [`final_gate_results.json`](final_gate_results.json) 的 `commands.allocation` 与 `allocation`。目标卷为 NTFS。1,500 PNG 的逻辑大小 **372,315 B**、文件数据分配 **377,608 B**；PNG 范围 123–320 B，平均数据分配 251.74 B。manifest 逻辑 **2,623,903 B**、数据分配 **2,625,536 B**。这些小文件可能驻留于 NTFS 文件记录；API 的分配量不包含目录项和 MFT 等文件系统元数据，不能将 377,608 B 当作 1,500 个文件的总磁盘成本。`fsutil fsinfo ntfsinfo C:` 和 `Get-Volume` 因当前权限拒绝，未测得 MFT 记录实际大小。

以本次样本比例线性外推 509,835 张：PNG 逻辑约 **126.5 MB**、manifest 约 **891.8 MB**；这只是内容量。为预算采用每 PNG **4,096 B 分配单元 + 1,024 B 元数据余量** 的保守规划假设，并加 manifest 约 891.8 MB，约 **3.50 GB（3.26 GiB）**。1,024 B 不是本次实测 MFT 大小；真实目录与 MFT 增长、簇驻留、持续写入波动仍有不确定性。正式启动门槛设为至少 **6 GiB 空闲**（[`stream_build.py`](stream_build.py) `preflight()`）；如果运行前同卷实测或环境变化显示需求更高，必须提高门槛后再执行。不能只按 PNG 压缩后字节数预留空间。

真实 1,500 图构建进程峰值工作集 **30,216,192 B**；这不是 509,835 图的上界。构建器逐窗写图与 manifest，不累积全体图像（[`stream_build.py`](stream_build.py) `run()`），但完整执行应监视内存，规划峰值不超过约 2 GiB，超出即停。17.641 s/1,500 图线性外推约 **5,996 s（100 分钟）**，不含全量输入预检、持续写盘波动、最终复核与文件系统元数据开销；规划约 **2–4 小时**，不保证实际耗时。`verification.json` 中的峰值确实来自同一 1,500 图进程，未借用 20 图或恢复进程数据。

构建前的空闲空间由 `run_meta.json:preflight.free_bytes_before` 保存。运行后同卷空闲变化受其他进程并发写盘影响，不能归因给本次试验；因此本报告用每文件 API 分配和保守规划假设，不把共享磁盘空闲差值说成本次实际占用。
