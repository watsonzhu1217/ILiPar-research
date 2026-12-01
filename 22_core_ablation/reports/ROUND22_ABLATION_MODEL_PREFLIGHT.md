# Correction after independent review (2026-11-29)

The original statement that global torch RNG was unchanged was based on CPU-only evidence and was incorrect for CUDA. The corrected CPU and all-device CUDA RNG tests, hardened no-update tool, and rerun results are documented in [ROUND22_RNG_AND_THROUGHPUT_REVIEW_FIX.md](ROUND22_RNG_AND_THROUGHPUT_REVIEW_FIX.md) and [ablation_model_preflight_rng_fix_20261129.json](ablation_model_preflight_rng_fix_20261129.json). The original JSON remains historical evidence.

---

# Round 22 C2/C4 控制模型与合成输入预检

**状态：工程实现及 synthetic-only preflight 通过；正式训练未授权。** 本报告基于 `00_project_control/CODEX_TASK_ROUND22_ABLATION_IMPLEMENTATION_20261129.md`、`ROUND22_CORE_ABLATION_DESIGN_AND_PROTOCOL_REVIEW_20261129.md`。当前研究分支的实现基准为 `389cc86e98c97d6a5c90d47217ea04e278bf7f23`；本报告和脚本的正式提交 SHA 以 Git 提交后核验值为准。

## 实现边界

- 新增独立 `22_core_ablation/`，不修改 `LiPar-main/` 历史模型、不加载历史 checkpoint、不修改 `18_independent_training_pipeline/configs/model_registry.json` 的 11 个主模型、不修改 `11_dataset_builder_pilot/frozen_protocol_v1.json` 或 V1.0 矩阵。
- 模型均通过第18轮 `pipeline.model_factory.build_model()` 的 SHA 守卫构建；前向使用 `18_independent_training_pipeline/models/forward_adapters.py:forward_logits()`。C4 两臂均使用 `correct` 时序排列 `[N,3,9,9] → [N,27,9]`。
- 新独立注册表 `configs/ablation_registry.json` 标记 `SYNTHETIC_PREFLIGHT_ONLY`、`training_authorized=false`；控制模型只增加 `IDWPar_100_SB`、`ISTPar_100_LSTM`，处理组分别复用主实验 `IDWPar_100`、`ISTPar_100`。正式训练候选配置的 SHA 为 `29228eb23b78367e6a46bdecd8bcd59a7920ad293e6cc72d85d3875c934d7aff`，仍是 `PROPOSAL_ONLY`。
- 此轮只生成内存 FP32 合成张量；**未读取任何 Train/Val/Test PNG、原始 CSV 或数据 manifest**。也未启动完整数据遍历、创建 optimizer、调用 `optimizer.step()`、保存正式 checkpoint 或修改论文。

## C2：多分支与单分支的配对构建

`models/ablation_factory.py:build_pair("C2", seed)` 在隔离 RNG 中先由第18轮 factory 构建 `IDWPar_100`，再深拷贝处理组。六个位置 `branch1.conv2`、`branch2.conv2/conv4`、`branch3.conv2/conv4/conv6` 被 `models/ablation_models.py:SingleBranchCBR` 替换。控制块的 `rbr_dense.conv`、`rbr_dense.bn`（包括 running_mean、running_var、num_batches_tracked）来自处理组的完整深拷贝；控制组**没有** `rbr_1x1` 参数。所有其余共享参数和 buffer 完全相同，处理组保留原1×1分支。没有使用普通 DWPar 的随机初始化冒充配对控制。

六位置实测配置为通道 `64/128/256/32/96/192`、groups 等于各通道数、stride `8/4/2/2/2/2`、3×3 padding=1；主模型无 identity BN。`SingleBranchCBR.switch_to_deploy()` 在 eval 状态将自身 Conv-BN 折叠为带 bias 的3×3卷积；第18轮适配模型继承的模型级 `switch_to_deploy()` 无须更改历史实现即可调用此方法。

| C2 实测指标（三个种子均一致） | 多分支处理组 | 单分支控制组 |
| --- | ---: | ---: |
| 训练态参数 | 2,430,117 | 2,427,813 |
| 部署态参数 | 2,427,045 | 2,427,045 |
| Conv2d MACs／样本，训练态 | 10,077,856 | 10,072,992 |
| Conv2d MACs／样本，部署态 | 10,072,992 | 10,072,992 |

额外1×1 Conv-BN 分支训练参数为 **2,304**，Conv2d MACs 为 **4,864／样本**。MAC 由真实控制模型 Conv2d 前向 hook 在 batch=1、9×9 输入上计数，一次乘加为1 MAC；不包含 BN、激活、内存开销或延迟。三个种子的处理组／控制组共有 **80 个 state tensor** 逐元素相等，共享 state SHA 相等；逐 seed 的完整 treatment/control/shared SHA 在 `reports/ablation_model_preflight.json:cuda_synthetic.rows` 中。

CPU 单元测试验证六块局部 BN folding 与模型级部署；CUDA 预检在明确关闭 matmul/cuDNN TF32、`rtol=1e-4, atol=1e-5` 下验证 **6个块×3种子＝18次局部比较**和 **3种子×3 batch＝9次整网控制模型部署比较**全部通过。最大局部归一化容差误差 `0.01433`，最大整网误差 `0.00228`。关闭 TF32 是公开记录的预检数值设置，结束后原开关已恢复；此结果不声称默认 CUDA 的所有输入都严格等价，也不要求处理组与控制组训练态输出相同。

## C4：同一改进时空骨干的 LSTM 控制

`build_pair("C4", seed)` 先由第18轮 factory 以 `correct` 模式构建 `ISTPar_100` GRU 处理组，再深拷贝，删除控制组 `gru` 并用同一 seed 的**隔离 RNG 子流**创建 PyTorch 默认初始化的 `nn.LSTM(9,32,2,batch_first=True)`。创建前后的调用者全局 torch RNG 保持一致；单元测试也确认独立 DataLoader generator 状态不变。两臂共有 **118 个非循环 state tensor**（含空间分支、空间投影、`fc1/fc2` 和 BN buffers）逐元素完全相同。

| C4 实测／估算（各 seed 一致） | GRU 处理组 | LSTM 控制组 |
| --- | ---: | ---: |
| 循环模块参数（实测） | 10,464 | 13,952 |
| 整网参数（实测） | 373,226 | 376,714 |
| 27 步、双层循环仿射 MACs／样本（公式估算） | 272,160 | 362,880 |

循环仿射 MAC 公式为 `27 × 门数 × [(9×32+32×32)+(32×32+32×32)]`，GRU门数3、LSTM门数4；未计逐元素门控、激活、偏置和内存操作，**不是整网 FLOPs 或延迟**。adapter 确认使用 LSTM 路径，输出严格按 `(spatial_logits + temporal_logits) * 0.5` 融合。三个种子 × batch 1/2/16 的 CUDA合成前向全部得到有限 `[N,5]` logits；同样九组合的 LSTM backward 在控制模型的临时深拷贝上进行，梯度均有限且非零，配对基模型的 BN buffers 保持原样，没有参数更新。消融两臂因循环单元不同，**不要求 logits 相同**。

## 测试和输入完整性

实际执行命令：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B -m unittest discover -s '22_core_ablation/tests' -p 'test_ablation_models.py' -v
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '22_core_ablation/scripts/run_synthetic_ablation_preflight.py'
```

最终 `reports/ablation_model_preflight.json` 记录：Python 3.11.9、PyTorch 2.7.1+cu128、CUDA 12.8、NVIDIA GeForce RTX 5060 Laptop GPU；**CPU 单元测试 21/21 通过，失败0、错误0；CUDA 6个配对实例全部通过**。三个候选种子 `20261128/29/30` 对 C2/C4 的处理／控制 state SHA、共享 SHA、数据顺序 seed 和候选训练配置 SHA 均逐组记录。单元测试对每个种子重复构建两次，确认初始化和控制映射可复现。

执行前后核验 **13 个受保护文件 SHA**：第18轮主 registry、factory、adapter、候选训练配置、V1.0 冻结配置、两份历史模型源码、六份历史权重；全部未变。主 registry SHA 为 `afc9118a5a5d205f9a26021fac15dd20144f60e440113ffa76482e2d185d9104`，V1.0 配置 SHA 为 `c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6`。为遵守 synthetic-only 边界，本轮**没有重新读取约910 MB 的数据 manifest，也没有打开任何图片**；之前经审计的 manifest SHA 沿用既有项目身份记录，本轮不宣称重新验证数据像素。

## no-update 全量吞吐量工具：仅实现，未执行真实数据遍历

`scripts/full_pass_throughput_probe.py` 默认拒绝执行，真实 Train/Val 全量测量必须显式给出 `--execute-no-update-probe` 和唯一 `--run-id`。工具只针对11个主配置和2个新增控制配置，候选 batch16、workers0、pin_memory=false。每模型以同一 seed 重建 Train shuffle generator；控制行记录处理组初始化 SHA、共享 SHA、数据顺序 seed 和训练配置 digest。Train 路径仅前向、CE、backward、清零梯度；**没有 optimizer 实例或 step**。Val 路径 eval/no_grad。输出记录 data-loading、host-to-device、Train前向反向、Val计算耗时及 samples/s，GPU peak allocated/reserved、Windows进程峰值 working set、初始化／源码 SHA、`optimizer_steps=0`、`weights_updated=false`。训练期 BN running buffer 可能变化，仅在临时模型中测量并丢弃，不保存 checkpoint。源码中只创建 Train 和 Val loader，没有 Test loader。

本轮仅用内存中 **4个Train／2个Val 合成样本**测试该工具的计时与权重不更新断言，并验证不带授权开关的默认入口拒绝运行。**没有执行约309k Train 和约99k Val 的完整遍历，未访问任何真实图像。**该工具仍需未来单独审查并明确授权，不能把本轮合成吞吐当作真实 epoch 预算。

## 文件与 SHA

| 文件 | SHA-256 |
| --- | --- |
| `models/ablation_models.py` | `ccc219c6fd5c6ee9f82ff9304e9752b3ae75d8f0aee69940f4fbd8bb62a3f2fd` |
| `models/ablation_factory.py` | `ec4823505c6ef98530eccd84105251347f98d38b2b444430e67506195d9ec4d9` |
| `configs/ablation_registry.json` | `d5424ee7efd96ed97a3b6359555fe299a464a6580b5709ba8c535fef57d4259b` |
| `tests/test_ablation_models.py` | `163388d5502e4afac713548e71c69e0a67588f2a5fd65302beb1949d640727aa` |
| `scripts/run_synthetic_ablation_preflight.py` | `7faae3a66d8990915a88e6c390c474a5cae66af563bca58e4c0df338f7b4ad47` |
| `scripts/full_pass_throughput_probe.py` | `85507ad70433a1f52c60b7a866116b3c38ade159e6e2774f52929e4ed90d2883` |
| `reports/ablation_model_preflight.json` | `59e8c0ef7dc2d29b9f638e9da594f2d0ad5e4d582876943859393122148a6978` |

上述 SHA 与本报告当前文件内容对应；若归档前调整新脚本，必须重跑合成预检并更新本节。没有提交或推送 `outputs/` 中保留的两份早期合成报告草稿。

## 下一门槛

控制模型和配对初始化已经具备源代码审核条件。下一步仍需对13配置吞吐工具与正式训练引擎进行独立审核、完成**另行授权**的真实 Train/Val no-update 全量预算测量，并由用户批准正式训练超参数、资源与停止规则。此轮不把候选协议标记为 approved，也不启动正式训练或 Test 评估。
