# 06 ParST_100 融合数值定向诊断

基准提交 `55f70d5dc00104f51e88aaa3a383bcdf71a866b0`（其父提交为统一基准 `15a35b9944cc11ed698324566dcc13b9481a8dac`）；本地分支 `audit/06-targeted-validation`。原模型 `LiPar-main/new/ST_new/STpar_new.py:304-388` 与权重 `LiPar-main/new/ST_new/weight_res_seq/ParSTnew_100_epoch15.pth` 未修改。权重 SHA-256 为 `d5be4d1f3802156dfee7de051b0363974230ff977d09f46d9f44c59475acd970`，以 `weights_only=True`、`strict=True` 加载（`fusion_numerical_probe.py:21-25,84-94,218-221`）。

## 实际运行与判据

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\06_targeted_validation\fusion_numerical_probe.py'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\06_targeted_validation\fusion_bridge_probe.py'
```

两个脚本的运行结果分别在 `fusion_numerical_results.json` 与 `fusion_bridge_results.json`。Python 3.11.9、torch 2.7.1+cu128、torchvision 0.22.1+cu128、CUDA runtime 12.8、RTX 5060 Laptop GPU；随机输入沿用第 05 轮种子 `20261125` 和 `[2,3,9,9]`，真实输入仍为第 05 轮五张 `test/{0/32963,1/36188,2/42994,3/63082,4/68975}.png`，图像变换同 `LiPar-main/new/ST_new/STprediction_new.py:28-29`。代码位置 `fusion_numerical_probe.py:25-31,71-82,212-260`。预先固定逐元素容差 `rtol=1e-4, atol=1e-5`，归一化误差为 `|前−后|/(atol+rtol×|前|)`，最大值 ≤1 才通过（`:47-56`）。模型仅 `eval()` 推理，未训练、未计性能。

| CUDA 数值设置 | 输入 | 最终 logits 最大绝对误差 | 最大归一化容差误差 | 逐元素容差 | 预测类别改变 |
| --- | --- | ---: | ---: | --- | ---: |
| 默认 | 第 05 轮随机批次 | 1.797676e-4 | 3.711 | **未通过** | 0/2 |
| 默认 | 五张真实图 | 1.306534e-4 | 0.612 | 通过 | 0/5 |
| 关闭 TF32 | 第 05 轮随机批次 | 1.192093e-5 | 0.190 | 通过 | 0/2 |
| 关闭 TF32 | 五张真实图 | 1.335144e-5 | 0.030 | 通过 | 0/5 |

表格来自 `fusion_numerical_results.json:modes[].cases[]`。默认设置实录：`torch.backends.cuda.matmul.allow_tf32=False`、`torch.backends.cudnn.allow_tf32=True`、cuDNN `90701`、`benchmark=False`、`deterministic=False`、`float32_matmul_precision='highest'`。第二组仅把允许 TF32 的两个开关置 False；实际变化的是 cuDNN 开关，因为 matmul 开关原本已 False（`fusion_numerical_probe.py:58-69,231-259`）。结束时设置已恢复，见 JSON `settings_restored`。

## 定位第三空间支路

`STpar_new.py:326-333` 的顺序是 `conv2` CBRblock → `conv3` ConvBN → `conv4` CBRblock → `conv5` ConvBN（其中 `[0]` 为 1×1 Conv2d，`[1]` 为 BN；`STpar_new.py:16-23,331`）→ `conv6` CBRblock。`fusion_numerical_probe.py:96-122,159-208` 用 hook 比较三个 CBRblock 的输入/输出，并把融合后的单块施加到**相同的融合前输入**；`fusion_bridge_probe.py:27-47,80-94` 对中间的 `conv3/conv5` 卷积和 BN 作同样记录。

| 默认 CUDA，第 05 轮随机输入 | 输入最大绝对误差 | 输出最大绝对误差 | 输出最大归一化误差 |
| --- | ---: | ---: | ---: |
| `branch3.conv2` CBRblock | 0 | 9.54e-7 | 0.055 |
| `branch3.conv4` CBRblock | 4.77e-7 | 1.04e-6 | 0.040 |
| `branch3.conv5[0]` 1×1 Conv2d | 1.04e-6 | **3.77e-4** | **12.126** |
| `branch3.conv5[1]` BatchNorm | 3.77e-4 | 4.11e-4 | 14.608 |
| `branch3.conv6` CBRblock | 4.11e-4 | 5.08e-4 | 10.728 |

因此，**实际运行证实**最早显著放大处是未被融合的 `branch3.conv5[0]`，不是 `conv6` 自身；`conv5[0]` 对同一融合前输入重复计算的输出差为 0（`fusion_bridge_results.json` 的 `same_prefusion_input_difference`）。关闭 TF32 时随机输入下 `conv5[0]` 输出误差降为 1.43e-6，归一化误差 0.068。真实五图在默认设置下 `conv5[0]` 输出最大差 1.00e-5，归一化误差 0.769。三个 CBRblock 的逐项数据见 `fusion_numerical_results.json:modes[].cases[].branch3`；桥层数据见 `fusion_bridge_results.json:modes[].cases[].layers`。

## 核与偏置校验及解释边界

三个 CBRblock 在四种“数值设置×输入”组合中，计算出的等效核/偏置均有限且形状正确，部署参数与转换前计算值逐元素完全相同；固定融合前输入下单块融合输出均在预设容差内（`fusion_numerical_probe.py:163-203`，对应 JSON `kernel_finite/bias_finite/deployed_*_exactly_matches_computed/same_prefusion_input_deployed_vs_original`）。独立用 CPU FP64 按 Conv+BN、1×1 补零、条件 identity BN 重算：与源码 FP32 等效核的最大差为 `4.10e-7`，偏置最大差为 `2.37e-7`；CPU FP64 原块和手工融合输出最大局部差在约 `1.3e-15..2.7e-15`（`:117-156`，JSON `float32_formula_vs_independent_fp64_*`、`cpu_fp64_original_vs_manual_fused`）。这**支持**被测 CBRblock 融合公式在这些输入上的正确性。

**判断：**默认 CUDA 允许 cuDNN TF32 时，小的上游差异在特定随机输入的 `conv5` 卷积处放大；关闭该开关后误差回到原定容差内，五张真实图在两设置下均通过。证据支持浮点数值敏感性与输入相关性；不能由四个小批次证明所有输入严格等价，也不能仅凭设置开关断言 cuDNN 实际选用了哪一个底层卷积算法。没有放宽容差、修改历史网络或把该结果当作速度测量。

## Unresolved Questions

- 其他硬件、cuDNN 算法选择及更广输入范围是否重现超差，尚未验证；此次没有做性能基准或广泛扫描。
- 现有五张历史 PNG 与原始 CAN 行的逐像素来源对应仍属于第 05 轮未解决项（`05_provenance_readiness/WINDOW_PROVENANCE_FEASIBILITY.md`）。
