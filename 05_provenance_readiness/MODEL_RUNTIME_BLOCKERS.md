# 05 模型运行阻断项

基准：`15a35b9944cc11ed698324566dcc13b9481a8dac`；分支：`audit/05-provenance-readiness`。证据标签：**代码证实**、**运行证实**、**推测**、**未验证**。本轮未执行训练。诊断命令与环境见 [IMPROVED_MODEL_SMOKE_REPORT.md](IMPROVED_MODEL_SMOKE_REPORT.md)。

| 项目 | 证据与判定 | 影响 |
| --- | --- | --- |
| 六种 `forward` 返回值 | **代码证实**：`LiPar-main/new/DW_new/DWpar_new.py:184,258,328` 的 `ParDW_075/_050/_100`；`LiPar-main/new/ST_new/STpar_new.py:200,284,370` 的 `ParST_075/_050/_100` 均返回 `(logits, timetime)`。**运行证实**：`improved_model_probe.py:72-78,187-203` 对六种模型解包成功，详见 `smoke_results.json`。 | 高：调用者须显式取第一项。 |
| 训练脚本直接用元组 | **代码证实**：`LiPar-main/new/DW_new/DWtrain_new.py:89-91,113-117`；`LiPar-main/new/ST_new/STtrain_new.py:96-99,116-119`。**运行证实**：`runtime_diagnostics.json` 中 `cross_entropy_tuple` 为 `TypeError: ... must be Tensor, not tuple`，`torch_max_tuple` 亦为 `TypeError`。 | 阻断训练；当前脚本无法按原样完成一次优化步。 |
| 设备冲突 | **代码证实**：两训练脚本实例化模型、取 `images` 后未 `.to(device)`，见 `DWtrain_new.py:63,86-90` 与 `STtrain_new.py:62-63,92-96`。ST 三类在 `STpar_new.py:174-181,259-266,345-351` 按 CUDA 可用性把 `h0` 移至 GPU；六类均使用 CUDA Event（DW `DWpar_new.py:171-183,237-243,311-319`；ST 前述行）。**运行证实**：在当前 CUDA 可用的机器上将 `ParST_100` 保持 CPU 并输入 CPU tensor，报 `Input and hidden tensors are not at the same device ... cpu ... cuda:0`，见 `runtime_diagnostics.json`。 | 高：ST 当前 CPU 训练路径在 GRU 处失败；DW 的 CUDA Event 使无 CUDA 环境不能原样运行。未完整执行训练脚本，具体首个错误顺序未验证。 |
| DW 宽度与保存路径不一致 | **代码证实**：`DWtrain_new.py:63` 选择 `ParDW_075`，`:74` 路径为 `ParDWnew_100_epoch15_NS.pth`，`:128` 保存语句注释。 | 高：该脚本不会写入权重；不能由现存 `_100` 权重反推此脚本的训练过程。 |
| ST 训练/预测宽度不同 | **代码证实**：`STtrain_new.py:62-63,76,134` 选择、保存 `_075`；`STprediction_new.py:55-60` 和 `STprediction_new_class.py:54-59` 选择并加载 `_100`。 | 中：属于历史脚本版本/用途不一致，无法判定 `_100` 权重的实际训练命令。 |
| 内部 `timetime` 范围不一致 | **代码证实**：DW `_075` 只含合并与分类头（`DWpar_new.py:166-184`），`_050` 只含 `branch1`（`:236-258`），`_100` 含三个分支、排除分类头（`:310-328`）。ST `_075/_050` 只含 GRU（`STpar_new.py:173-200,258-284`），`_100` 含隐状态准备、GRU 与 `fc1`（`:342-370`）。 | 高：六个 `timetime` 不能作为同一口径的全模型速度横向比较。预测脚本另设外层 Event（例如 `STprediction_new.py:80-94`），但其批量、预热与统计也应单独审计。 |

## 最小适配建议（尚未改历史代码）

在独立调用脚本中将模型及输入放到同一 CUDA 设备，仅对返回的 `logits` 计算损失/预测；不要将内部 `timetime` 用于论文速度指标。`improved_model_probe.py:172-203` 已验证这种推理包装可行。若以后需要训练，先提交只改调用层的明确补丁供审核，并另定统一计时协议；权重与网络定义均不应为绕过错误而改动。

## Unresolved Questions

- 现存 `_100` 与 `_050` 权重的真实训练脚本/提交历史未恢复；`DWtrain_new.py:63,74,128` 和 `STtrain_new.py:62,76,134` 不能提供完整来源链。
- 现有历史速度表到底调用哪个外部预测脚本及计时方法，尚无可核对的运行日志绑定。
