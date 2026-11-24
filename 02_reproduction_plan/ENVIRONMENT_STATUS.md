# ILiPar 环境与资产状态（2026-11-24）

本次仅执行环境查询、文件读取、哈希比较与目录计数；未导入或执行模型，未安装包。命令在工作区 `C:\Users\23646\Desktop\各种改稿\ILiPar` 执行。历史依据为根目录五份报告：`LEGACY_INVENTORY.md`、`CODE_DIFF_REPORT.md`、`MODEL_MAPPING.md`、`EXPERIMENT_ASSETS.md`、`REPRODUCIBILITY_RISKS.md`。

## 实际运行环境

| 项目 | 当前结果 | 查询依据 |
|---|---|---|
| 操作系统 | Windows，64 位；`cmd /c ver` 报 `10.0.26200.9974`；Python 的 `platform.platform()` 报 `Windows-10-10.0.26100-SP0`，版本 API 显示值不一致，取命令行版本作机器标识。 | `cmd /c ver`; `python -B -c "import platform; print(platform.platform())"` |
| 默认 Python | `D:\python\python.exe`，3.8.5，64 位；`py -0p` 只列这一份 Python。 | `where.exe python`; `py -0p`; `python -B -c "import sys; print(sys.executable, sys.version)"` |
| PyTorch / torchvision / torchmetrics | 在默认 Python 均未安装。 | `python -B -c` 使用 `importlib.util.find_spec` 和 `importlib.metadata.version` 查询。 |
| 其他首批相关包 | `numpy`、`Pillow`、`tqdm`、`matplotlib`、`torchinfo` 均未安装于默认 Python。 | 同一 `python -B -c` 查询。 |
| NVIDIA GPU | GeForce RTX 5060 Laptop GPU，计算能力 12.0，显存 8151 MiB；驱动 573.22。 | `nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader` |
| CUDA | `nvidia-smi` 报 CUDA Version 12.8，这是驱动可支持的 CUDA 版本显示值；当前无 PyTorch，故 `torch.version.cuda`、`torch.cuda.is_available()` 尚无法测量。`nvcc` 未在 PATH 中发现。 | `nvidia-smi`; `Get-Command nvcc -ErrorAction SilentlyContinue`；包查询同上。 |

`Get-CimInstance Win32_OperatingSystem` 返回访问拒绝，故没有用它作系统版本依据。

## 与历史审计的核对

* 原始 LiPar 快照 `LiPar-main_new/LiPar-main` 和后续工作树 `LiPar-main` 的 Python 文件仍为 **22 个同内容、10 个同路径但内容不同、快照独有 0 个**；使用相对路径与 SHA-256 重算。历史 `CODE_DIFF_REPORT.md` 把后续树独有 Python 文件写为 16 个，当前实数 **17 个**；这是报告计数笔误，列表实际包含 17 个，而非新的源码变更。
* 历史关键源码大小和 SHA-256 均匹配：`LiPar-main/DWParNet/par_DWconv2.py` 3152 B，`4BD33D83F1A79BF614EFFC067453DB9B2F6FCE532994819340A9E2AC1BF04582`；`STParNet/par_DW_LSTM4.py` 6517 B，`E25FF0C2D14478150699A193AFB58B0FB37C2E18F8BC53DA5E44E5CDC8E2476D`；`new/DW_new/DWpar_new.py` 14418 B，`50F50A68563C014083E68C09888BF1D1EF715E9D8E1E84F46A830CB79BBEB148`；`new/ST_new/STpar_new.py` 16480 B，`D65B08F3F47DF4277FC4BBE1AB928CE33B5BC5596B85DD0205B4B1E27374175F`。依据：`Get-FileHash -Algorithm SHA256`、`Get-Item`；历史哈希来自上轮审计命令输出。
* 两棵源码树的 `DWParNet`、`STParNet`、`DataProcessing`、`BaselineModels` 等目录仍在；后续树额外有 `new/DW_new`、`new/ST_new`。这表示目录/关键脚本未缺失，尚不能证明所有权重与源码能严格加载匹配。依据：`Get-ChildItem` 与 `rg --files`；具体模型映射见 `MODEL_MAPPING.md`。

## 数据与权重现存情况

| 资产 | 当前状态 | 查询依据 |
|---|---|---|
| 原始 DWPar 权重 | `LiPar-main/DWParNet/weight_res_seq/ParDWconv2.pth` 存在，9,752,181 B，SHA-256 `EE17750D47999F74786F52A2A7CDA9A5AA5A124C705936FA069E0789D8559039`。 | `Get-ChildItem -LiteralPath LiPar-main\DWParNet\weight_res_seq -File`; `Get-FileHash` |
| 其余历史权重 | 原 ST 2 个、改进 DW 6 个、改进 ST 3 个 `.pth` 均存在；对应文件名和大小仍与 `LEGACY_INVENTORY.md`/`EXPERIMENT_ASSETS.md` 所述一致。 | 对四个 `weight_res_seq` 目录执行 `Get-ChildItem -File`。 |
| 原始 CAN 数据 | 后续树 `OriginalDataset` 中 5 个 `.csv` 与 5 个 `.rar` 均在；快照 `OriginalDataset` 中 5 个 `.rar` 在。 | 对两棵树的 `OriginalDataset` 执行 `Get-ChildItem -File`。 |
| 处理后数据 | `LiPar-main/DataProcessing/PreprocessedData` 的 DoS/Fuzzy/Gear/normal/RPM 五个 `.csv` 均在。 | `Get-ChildItem -LiteralPath ...\PreprocessedData -File`。 |
| 图像数据 | `LiPar-main/DataProcessing/data_sequential_img/{train,val,test}/{0..4}` 的 15 组文件数与 `EXPERIMENT_ASSETS.md` 中 Table II 完全一致：train `25637/28145/33439/49063/53646`；val `7325/8042/9554/14018/15328`；test `3662/4020/4776/7009/7663`。 | 对 15 个具体目录执行 `Get-ChildItem -File` 计数。 |

## 当前可运行性判断

当前默认 Python 没有 `torch`、`torchvision` 等包，直接运行 `LiPar-main/DWParNet/predict.py:5--13` 会在导入阶段停止。即使以后使用 CPU 安装包，`LiPar-main/DWParNet/par_DWconv2.py:53--60` 的前向也无条件创建 CUDA event 并调用 `torch.cuda.synchronize()`，所以这份后续树原始 DWPar 实现要求 CUDA 路径；其测试脚本 `predict.py:71--85` 也使用 CUDA event。

现有驱动/GPU 为选择 CUDA 12.8 构建提供硬件前提，但 **不能据此判定 PyTorch 已能使用 GPU**；必须在隔离环境安装后用 `torch.cuda.is_available()` 和一个小张量卷积验证。官方 PyTorch Windows 安装页当前列出 Python 3.10--3.14，当前 Python 3.8.5 不在范围内；官方历史安装页列出 `torch==2.7.1` + `torchvision==0.22.1` 的 CUDA 12.8 Windows wheel 组合，PyTorch 社区确认 2.7 CUDA 12.8 构建支持 `sm_120`。来源：<https://pytorch.org/get-started/locally/>、<https://pytorch.org/get-started/previous-versions/>、<https://discuss.pytorch.org/t/rtx-5050-sm-120-support-timeline-when-in-stable-pytorch/224288>。

## Unresolved Questions

1. 无 PyTorch 环境，尚未读取 `.pth` 的 state dict 键或执行 `load_state_dict`；文件存在不能证明模型和权重匹配。
2. 当前未运行任何前向，所以图像解码、Tensor 形状、GPU 实际执行和单批次输出仍待确认。
3. 本机是否另有未注册到 `py -0p` 的 Python/Conda 环境未做磁盘级搜索；只确认当前 PATH 与 Python Launcher 环境。
