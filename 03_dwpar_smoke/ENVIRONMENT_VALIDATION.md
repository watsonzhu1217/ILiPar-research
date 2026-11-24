# ILiPar 隔离环境验证（2026-11-24）

## 结果

**通过。** 工作区内创建了 `.python311/`（独立 Python 3.11.9）和 `.venv-ilipar-dw/`（虚拟环境）。默认 `python` 仍解析到 `D:\python\python.exe`，版本仍为 3.8.5，依据安装后 `where.exe python` 与 `python -B -c "import sys; print(sys.version.split()[0],sys.executable)"` 的输出。Python Launcher 现在能列出 3.11，但未把 3.11 加入默认 PATH。

| 验证项 | 实际输出 | 判定 |
|---|---|---|
| 隔离 Python | `.venv-ilipar-dw/Scripts/python.exe` 报 `3.11.9` | 通过 |
| 官方 Python 安装包 | `python-3.11.9-amd64.exe`，26,216,840 B，Authenticode `Valid`，签名者 `Python Software Foundation`，SHA-256 `5EE42C4EEE1E6B4464BB23722F90B45303F79442DF63083F05322F1785F5FDDE` | 通过 |
| PyTorch / torchvision | `2.7.1+cu128` / `0.22.1+cu128`，`torch.version.cuda=12.8` | 通过 |
| GPU 识别 | `torch.cuda.is_available()=True`；`NVIDIA GeForce RTX 5060 Laptop GPU`；计算能力 `(12,0)` | 通过 |
| 实际 CUDA Tensor 运算 | `torch.arange(12, device='cuda:0').reshape(3,4)` 经 `a*2+1` 求和得 `144.0`，设备 `cuda:0` | 通过 |
| 实际 CUDA Conv2d 运算 | `Conv2d(3,4,3).cuda()` 对 `[2,3,9,9]` 输入，输出 `[2,4,7,7]`，设备 `cuda:0`，全部有限 | 通过 |
| 包依赖一致性 | `python -B -m pip check` 输出 `No broken requirements found.` | 通过 |
| 全工程依赖/完整训练 | 未安装、未执行；本阶段不要求 | 未测试 |

## 安装过程与复建命令

1. 初始 `py -0p` 只列 `D:\python\python.exe`（3.8.5）。官方 Python 3.11.9 Windows 64 位安装包取自 `https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe`，先校验签名与上述 SHA-256。Python.org 的 [3.11.9 发布页](https://www.python.org/downloads/release/python-3119/)给出 Windows 64 位安装器；3.11 后续安全版本不再发布 Windows 二进制安装器。
2. 在工作区根目录运行：

   ```powershell
   .\python-3.11.9-amd64.exe /quiet InstallAllUsers=0 TargetDir="C:\Users\23646\Desktop\各种改稿\ILiPar\.python311" Include_launcher=0 PrependPath=0 AssociateFiles=0 Shortcuts=0 Include_pip=1 Include_test=0
   & '.\.python311\python.exe' -B -m venv '.\.venv-ilipar-dw'
   & '.\.venv-ilipar-dw\Scripts\python.exe' -B -m pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
   & '.\.venv-ilipar-dw\Scripts\python.exe' -B -m pip check
   ```

   第一遍 pip 命令在受限网络中返回 `No matching distribution found for torch==2.7.1`；同一命令经网络授权重试成功，安装输出为 `Successfully installed ... torch-2.7.1+cu128 torchvision-0.22.1+cu128`。这不是 GPU 兼容失败。

3. GPU 运算验证命令：

   ```powershell
   & '.\.venv-ilipar-dw\Scripts\python.exe' -B -c "import sys,torch,torchvision; print('python=',sys.version.split()[0]); print('torch=',torch.__version__,'torchvision=',torchvision.__version__,'built_cuda=',torch.version.cuda); print('cuda_available=',torch.cuda.is_available()); print('gpu=',torch.cuda.get_device_name(0),'capability=',torch.cuda.get_device_capability(0)); a=torch.arange(12,device='cuda:0',dtype=torch.float32).reshape(3,4); b=(a*2+1).sum(); print('tensor_device=',a.device,'tensor_result=',b.item()); conv=torch.nn.Conv2d(3,4,3).cuda(); x=torch.ones(2,3,9,9,device='cuda:0'); y=conv(x); torch.cuda.synchronize(); print('conv_device=',y.device,'conv_shape=',tuple(y.shape),'conv_finite=',torch.isfinite(y).all().item())"
   ```

安装版本清单（`& '.\.venv-ilipar-dw\Scripts\python.exe' -B -m pip freeze`）：

```text
filelock==4.2.4
fsspec==2026.9.0
Jinja2==3.1.6
MarkupSafe==3.0.3
mpmath==1.3.0
networkx==3.6.1
numpy==2.4.6
pillow==13.0.0
sympy==1.14.0
torch==2.7.1+cu128
torchvision==0.22.1+cu128
typing_extensions==4.16.0
```

PyTorch 与 torchvision 版本组合来自[官方历史安装命令](https://pytorch.org/get-started/previous-versions/)；本次未安装 torchmetrics、torchinfo、matplotlib、pandas、tqdm。`nvidia-smi` 在安装前显示驱动 573.22、CUDA 支持 12.8、GPU 计算能力 12.0；安装后的实际 CUDA 运算通过，才作为兼容性判据。

## 失败项与限制

没有未解决的环境验证失败。初次 pip 查询因受限网络未找到 wheel，授权网络重试后成功。没有执行完整预测脚本，因为它会遍历全测试集且依赖额外的指标包（`LiPar-main/DWParNet/predict.py:39--44,59--96`）；本阶段仅验证一批前向。Python 3.11.9 和本次 pip 的传递依赖版本已记录，但要长期精确复建还应保留本报告与官方 wheel 来源信息。

下一阶段优先级：`DATA_SPLIT_AUDIT` = **P0**，依据 `REPRODUCIBILITY_RISKS.md` 的数据划分风险和 `DataProcessing/split_trainset.py:26--47`、`split_testset.py:35--53`。
