# 05 六个改进模型单批次冒烟

**运行证实。** 基准 commit `15a35b9944cc11ed698324566dcc13b9481a8dac`，分支 `audit/05-provenance-readiness`。命令：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\05_provenance_readiness\improved_model_probe.py'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\05_provenance_readiness\runtime_diagnostics.py'
```

环境与设备由 `smoke_results.json` 实录：Windows 工作区 Python 3.11.9、torch 2.7.1+cu128、torchvision 0.22.1+cu128、CUDA runtime 12.8、NVIDIA GeForce RTX 5060 Laptop GPU、`cuda:0`。脚本位置 `improved_model_probe.py:27-48,123-155`；固定种子 20261125；随机输入 `[2,3,9,9]`；真实输入 `[5,3,9,9]`，每类只读一张 `LiPar-main/DataProcessing/data_sequential_img/test/{0/32963,1/36188,2/42994,3/63082,4/68975}.png`。图像变换 `ToTensor` 和每通道 `Normalize(0.5,0.5)`（探针 `:111-120`；原预测 `LiPar-main/new/DW_new/DWpredict_new.py:22-23`、`LiPar-main/new/ST_new/STprediction_new.py:28-29`）。

权重均通过 `torch.load(..., weights_only=True, map_location='cpu')` 与 `load_state_dict(..., strict=True)`，缺失和多余键均为零（探针 `:170-182`，逐模型 JSON `strict_load`）。六个模型在 CUDA 上前向成功、输出 logits 形状 `[5,5]`、元素全有限；这**只证明推理链路可用，不是准确率复现**（探针 `:186-193`）。

| 模型（源码） | 权重：均位于对应 `weight_res_seq/` | SHA-256 | 权重字节 | 严格加载 | 随机/真实输出 |
| --- | --- | --- | ---: | --- | --- |
| `ParDW_100` (`LiPar-main/new/DW_new/DWpar_new.py:278`) | `LiPar-main/new/DW_new/weight_res_seq/ParDWnew_100_epoch15_NS.pth` | `8895eafa7cb916bf4ab59bcf6764892cba5a76cd8a12882483618ef520861b16` | 9,780,825 | 通过 | `[2,5]` / `[5,5]` |
| `ParDW_075` (`DWpar_new.py:134`) | `LiPar-main/new/DW_new/weight_res_seq/ParDWnew_075_epoch15_NS.pth` | `cae8e1ca8d94d578283589ad9b3cdc872d30e53fec1b52c7ca8b047bd8812fd3` | 5,534,041 | 通过 | 同上 |
| `ParDW_050` (`DWpar_new.py:204`) | `LiPar-main/new/DW_new/weight_res_seq/ParDWnew_050_epoch15_NS.pth` | `faf5d33c52f4c05c5e7264d5cd17f5858bd323ea908c2810de66037e5ae5e1f0` | 2,495,705 | 通过 | 同上 |
| `ParST_100` (`LiPar-main/new/ST_new/STpar_new.py:304`) | `LiPar-main/new/ST_new/weight_res_seq/ParSTnew_100_epoch15.pth` | `d5be4d1f3802156dfee7de051b0363974230ff977d09f46d9f44c59475acd970` | 1,552,517 | 通过 | 同上 |
| `ParST_075` (`STpar_new.py:135`) | `LiPar-main/new/ST_new/weight_res_seq/ParSTnew_075_epoch15.pth` | `6eb4ad2959c1e965f713e2254bf068f2d439fd16793b2221cb9e8ef8daeb90ee` | 1,144,261 | 通过 | 同上 |
| `ParST_050` (`STpar_new.py:220`) | `LiPar-main/new/ST_new/weight_res_seq/ParSTnew_050_epoch15.pth` | `07fe548fcfd08f47f1e8953c7976dfd03cdd666be41587e195803046c7e03438` | 764,677 | 通过 | 同上 |

原预测脚本有其他权重选择：DW 普通预测 `_075_NS`（`DWpredict_new.py:50-52`），ST 普通预测 `_100`（`STprediction_new.py:55-59`）。本轮三种 DW 均选现存 `_NS` 权重，其他历史候选权重未测；权重来源的训练历史未验证。

独立适配仅包含安全加载、CUDA 同设备、取 `forward` 返回元组首项，以及直接读取五张现有 PNG；没有修改历史文件。`improved_model_probe.py:123-127,170-208` 还拒绝覆盖先前结果，并限制测试范围。完整逐项数值见 `smoke_results.json` 和 `runtime_diagnostics.json`。

## Unresolved Questions

- 权重对应哪次真实训练、数据版本和超参数未有完整实验记录。
- 单批次不能估计泛化性能、速度分布或论文精度。
