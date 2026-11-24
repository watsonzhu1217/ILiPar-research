# 原始 DWPar 单批次恢复方案（待确认）

状态：**方案阶段**。未安装依赖、未改代码、未运行模型。`DATA_SPLIT_AUDIT` 标为下一阶段 **P0 / 最高优先级**；该阶段需先核查跨集合相邻或重复窗口，方可解释精度指标。历史风险依据：`REPRODUCIBILITY_RISKS.md` 的 split leakage 项，`DataProcessing/split_trainset.py:26--47` 与 `split_testset.py:35--53`。

## 首个目标与通过条件

选 `LiPar-main/DWParNet/par_DWconv2.py:15` 的原始 `ParDW`，使用 `DWParNet/weight_res_seq/ParDWconv2.pth`。理由：模型只有卷积/BN/池化/FC，不涉及 ST 的 LSTM/GRU 或改进模型的 deploy 融合；`DWParNet/predict.py:13,49--52` 明确指定这个类和权重；`DataProcessing/data_sequential_img/test/0` 有样本。通过条件为：严格载入权重、对一批最多 32 张测试图像执行 `eval()` + `no_grad()`、得到形状 `[B,5]` 且数值有限的 logits，并记录设备与所选文件名。此时不声称复现 99.99% 或论文时延。

## 最小环境方案

1. 在工作区另建独立 Python 3.11 环境（例如 `\.venv-ilipar-dw`），保留当前 `D:\python\python.exe` 3.8.5 原状。Python 3.11 要先取得；当前 `py -0p` 只列 3.8.5。选择 3.11 是为了满足当前 PyTorch Windows 支持范围，并减少对旧 3.8 的包兼容约束；来源见 `ENVIRONMENT_STATUS.md` 的官方 PyTorch 链接。
2. 只安装单批次前向所需的 `torch==2.7.1`、`torchvision==0.22.1` CUDA 12.8 组合及其必要依赖；`Pillow` 若没有随 `torchvision` 安装则单独加入。**暂不装** `torchmetrics`、`matplotlib`、`tqdm`、`torchinfo`、`pandas` 或整个工程依赖集合，因为单批次方案不调用 `DWParNet/predict.py` 的完整指标/汇总功能。官方 Windows CUDA 12.8 配对命令在 <https://pytorch.org/get-started/previous-versions/>，实际安装前先核实 Python 3.11 wheel 是否可取得。
3. 环境验证命令计划：`python -B -c "import torch, torchvision; print(torch.__version__, torch.version.cuda, torchvision.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"`；另以一个小型 `torch.nn.Conv2d(3,3,3).cuda()` 输入跑一次，确认 `sm_120` 能实际执行。`nvidia-smi` 只显示驱动支持 CUDA 12.8，不能代替这些验证。

## 单批次执行设计

在单独的临时启动脚本中引用 `LiPar-main/DWParNet/par_DWconv2.py`，不改原脚本。工作目录与数据/权重使用从工作区根解析的绝对路径，避免 `predict.py:30--34,51` 对启动目录的隐含要求。按 `predict.py:23--24` 应用 `ToTensor()` 和 `Normalize([0.5]*3,[0.5]*3)`；按 `predict.py:39--44` 从 `test` 的 `ImageFolder` 取一批，设 `batch_size<=32`、`shuffle=False`、`num_workers=0`，便于记录确切样本。创建 `ParDW(num_classes=5)`，以 `torch.load(..., map_location='cpu', weights_only=True)` 读取 state dict，并 `load_state_dict(..., strict=True)`；随后移到 GPU，`eval()`、`torch.no_grad()` 下运行一次。其 `forward` 返回 `(logits,timetime)`，依据 `par_DWconv2.py:47--66`。将结果只打印到终端，不写回权重、数据或源码。

优先 GPU 是因为 `par_DWconv2.py:53--60` 的 CUDA event 无条件执行。若 GPU 构建或权重载入失败，先记录具体错误及版本；不修改模型算法。备用 CPU 路线须另备临时兼容适配层，跳过前向中的 CUDA 计时而保持计算层和已载入权重不变；该变更需要单独确认，不在本阶段执行。

## 兼容性与最小改动边界

| 情况 | 最小处置 | 依据 |
|---|---|---|
| Python 3.8 无依赖 | 新建 Python 3.11 隔离环境；不升级系统 3.8。 | `ENVIRONMENT_STATUS.md` 包查询与 `py -0p`。 |
| GPU 架构较新 | 使用官方 Windows `cu128` 的 torch/torchvision 配对 wheel，并验证真实 CUDA 卷积。 | `nvidia-smi` 的计算能力 12.0；官方历史安装页。 |
| 原 `predict.py` 会扫完整测试集并初始化指标包 | 单批次采用独立临时启动脚本；保持 `par_DWconv2.py`、`predict.py` 文件不变。 | `predict.py:39--44,59--96`。 |
| CPU 不能直接运行原 DW 前向 | 首轮使用 GPU；若需 CPU，再批准临时适配方案，仅隔离计时调用。 | `par_DWconv2.py:53--60`。 |
| 加载旧权重可能受版本差异影响 | 先尝试 `weights_only=True` 与 `strict=True`；失败时检查键名、dtype/shape，不自动放宽 strict 或更改网络。 | `predict.py:49--52` 指向 state dict 加载。 |

## 下一阶段：DATA_SPLIT_AUDIT（P0）

先检查 `DataProcessing/img_generator_seq.py` 的窗口构造和序列步长，再将生成图片的文件名、内容哈希/像素哈希及可能的源消息区间与 `train/val/test` 对照。`split_trainset.py:26--47` 与 `split_testset.py:35--53` 在图片生成后按目录枚举移动文件，尚未证明源消息序列隔离。该审计要先于完整测试集精度复现或论文性能主张。

## 待确认范围

确认后才开始取得 Python 3.11、创建隔离环境、安装上述最小包并实施单批次测试。若希望只做 CPU 验证，应先明确允许一个独立的计时兼容适配层；模型结构和权重保持不变。
