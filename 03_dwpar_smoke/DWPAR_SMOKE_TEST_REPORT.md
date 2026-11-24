# 原始 DWPar 单批次冒烟测试（2026-11-24）

## 结果

**通过。** 使用独立脚本 `dwpar_smoke_test.py`，从 `LiPar-main/DWParNet/par_DWconv2.py:15` 导入原始 `ParDW`，加载原有 `LiPar-main/DWParNet/weight_res_seq/ParDWconv2.pth`，只对一批测试图像执行前向。未编辑模型源码、原预测脚本、数据或权重。

执行命令：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\dwpar_smoke_test.py'
```

| 检查项 | 实际输出 | 判定 |
|---|---|---|
| 模型 | `ParDW(num_classes=5)`；原源码 `DWParNet/par_DWconv2.py:15--44` | 通过 |
| 权重读取 | `torch.load(..., map_location='cpu', weights_only=True)`；`load_state_dict(..., strict=True)`；`missing_keys=[]`，`unexpected_keys=[]` | 通过 |
| 数据来源 | `DataProcessing/data_sequential_img/test/0/32963.png` 至 `32994.png`；`ImageFolder` 映射 `{'0':0,'1':1,'2':2,'3':3,'4':4}`；`shuffle=False`，`num_workers=0` | 通过 |
| 输入变换 | `ToTensor()` 后 `Normalize([0.5]*3,[0.5]*3)`，与 `DWParNet/predict.py:23--24` 一致 | 通过 |
| 输入 Tensor | `[32,3,9,9]`，`cuda:0` | 通过 |
| 输出 Tensor | `[32,5]`，`cuda:0`，`torch.isfinite(logits).all()=True` | 通过 |
| 本批标签/预测 | 32 个标签均为 `0`；32 个 argmax 预测均为 `0` | 通过运行检查；不构成总体准确率 |
| 原文件完整性 | 源码 SHA-256 `4BD33D83F1A79BF614EFFC067453DB9B2F6FCE532994819340A9E2AC1BF04582`；权重 SHA-256 `EE17750D47999F74786F52A2A7CDA9A5AA5A124C705936FA069E0789D8559039`，运行前后相同 | 通过 |

该模型 `forward` 的返回值是 `(logits, timetime)`，依据 `par_DWconv2.py:47--66`；本次内部 CUDA event 给出 `9.791935920715332 ms`，这是一次局部计时输出，**不作为论文推理时延**。脚本只运行一个 `DataLoader` batch，没有 warm-up、重复统计或完整测试集扫描。

## 失败项、原因与边界

本次严格加载与单批前向没有失败项。`state_dict` 的加载键匹配通过；因此没有使用 `strict=False`，没有执行不安全反序列化。未做五类总体精度、AUC、F1 或论文表格复现；选中的首批样本全部来自类别 `0`，不能据此推断其他类别表现。`DWParNet/predict.py:43--44` 原脚本使用 `shuffle=True`，独立冒烟脚本改用 `shuffle=False` 以固定样本，未改变图像变换或模型计算。

## 复查与下一步

独立脚本每次会输出 Python/PyTorch/torchvision/CUDA 版本、GPU、源码和权重 SHA-256、文件列表、输入/输出形状、设备、有限性与预测标签。单批次运行能力已恢复。下一阶段按约定执行 **`DATA_SPLIT_AUDIT`（P0）**，重点检查 `DataProcessing/img_generator_seq.py` 的窗口生成和 `split_trainset.py`、`split_testset.py` 的跨集合关系，再讨论完整精度复现。
