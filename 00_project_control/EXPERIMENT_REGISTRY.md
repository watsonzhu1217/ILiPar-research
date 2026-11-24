# EXPERIMENT_REGISTRY

用于后续可追溯实验。正式实验应在代码和数据版本固定后新增一条记录；不要覆盖已有记录。结果目录、权重和日志放在 Git 之外，记录其路径及摘要。

## 记录模板

| 字段 | 必填内容 |
|---|---|
| experiment ID | 唯一、稳定，例如 `DWPAR-SMOKE-20261124-01` |
| Git commit | 完整 commit SHA；Git 尚不可用时写 `UNAVAILABLE`，不可猜测 |
| 模型 | 类名与源码路径，例如 `ParDW` / `LiPar-main/DWParNet/par_DWconv2.py` |
| 数据版本 | 数据集标识、划分协议、数据清单/哈希与来源路径 |
| 参数配置 | Python/PyTorch 版本、设备、batch size、epoch、优化器、学习率、预处理、权重加载方式 |
| 随机种子 | Python、NumPy、Torch、CUDA、数据划分的具体数值或 `未设置` |
| 运行命令 | 可复制的完整命令及工作目录 |
| 结果路径 | 日志、指标、输出、权重的本地路径；说明是否已校验 SHA-256 |
| 状态 | `planned` / `running` / `passed` / `failed` / `archived`；附日期与失败原因 |

## 登记表

| experiment ID | Git commit | 模型 | 数据版本 | 参数配置 | 随机种子 | 运行命令 | 结果路径 | 状态 |
|---|---|---|---|---|---|---|---|---|
| `DWPAR-SMOKE-HISTORICAL` | `UNAVAILABLE` | `ParDW`，`LiPar-main/DWParNet/par_DWconv2.py:15` | 现有历史 test 图像；未经重建，见 `04_data_split_audit/DATA_SPLIT_AUDIT.md` | 见 `03_dwpar_smoke/ENVIRONMENT_VALIDATION.md`、`DWPAR_SMOKE_TEST_REPORT.md` | 见原报告；不补填未知值 | 见 `03_dwpar_smoke/DWPAR_SMOKE_TEST_REPORT.md` | `03_dwpar_smoke/` 两份报告 | `passed`，单批次冒烟；非完整精度复现 |

## 新实验复制模板

```text
experiment ID:
Git commit:
模型（类名、源码路径）:
数据版本（来源、划分协议、manifest SHA-256）:
参数配置（环境、设备、batch size、epoch、优化器、学习率、预处理、权重）:
随机种子（Python/NumPy/Torch/CUDA/划分）:
运行命令（含工作目录）:
结果路径（日志/指标/权重及 SHA-256）:
状态（日期、结果或失败原因）:
```
