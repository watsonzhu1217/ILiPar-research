"""Render evidence-linked Round 26-B reports from saved JSON; no new measurements."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "26_formal_training_readiness"
summary = json.loads((R / "reports/round26b_results.json").read_text(encoding="utf-8"))
budget = json.loads((R / "reports/round26b_budget.json").read_text(encoding="utf-8"))
raw = json.loads((R / "reports/round26b_model_timings.json").read_text(encoding="utf-8"))
memory = json.loads((R / "reports/round26b_cpu_memory_supplement.json").read_text(encoding="utf-8"))
checkpoint = json.loads((R / "reports/round26b_checkpoint_valid.json").read_text(encoding="utf-8"))


def write(name, content):
    path = R / name
    if path.exists():
        raise FileExistsError(path)
    path.write_text(content.strip()+"\n", encoding="utf-8")


def ms(value):
    return f"{value*1000:.2f}"


model_lines = []
loader_lines = []
checkpoint_lines = []
budget_lines = []
for name, s in summary["model_summary"].items():
    t, v = s["train"], s["val"]
    model_lines.append(f"| {name} | {s['parameters']:,} | {ms(t['synchronized_total_seconds']['mean'])} | "
                       f"{ms(t['forward_loss_seconds']['mean'])} | {ms(t['backward_seconds']['mean'])} | "
                       f"{ms(v['synchronized_total_seconds']['mean'])} | {s['gpu_peak_allocated_bytes']/2**20:.1f} | PASS |")
    for split in ("train", "val"):
        q = s[split]["read_seconds"]
        a = s["two_windows"][split]
        loader_lines.append(f"| {name} | {split} | {ms(a['1']['read']['mean'])} | {ms(a['2']['read']['mean'])} | "
                            f"{ms(q['median'])} | {ms(q['p90'])} | {ms(q['p95'])} | {ms(q['std'])} |")
    c = checkpoint["models"][name]
    adam = s["synthetic_adam"]
    checkpoint_lines.append(f"| {name} | {ms(adam['first'])} | {ms(adam['stable']['median'])} | "
                            f"{ms(adam['stable']['p95'])} | {adam['optimizer_state_tensor_bytes']/2**20:.1f} | "
                            f"{c['last']['bytes']/2**20:.1f} | {c['best']['bytes']/2**20:.1f} | "
                            f"{ms(c['last']['save_with_fsync_and_sha_seconds'])} |")
    x = budget["scenarios"]
    budget_lines.append(f"| {name} | {x['optimistic']['per_model'][name]['epoch_seconds']/3600:.3f} | "
                        f"{x['baseline']['per_model'][name]['epoch_seconds']/3600:.3f} | "
                        f"{x['conservative']['per_model'][name]['epoch_seconds']/3600:.3f} | "
                        f"{x['baseline']['per_model'][name]['three_seed_30_epoch_hours']:.1f} |")

run = "`python -B 26_formal_training_readiness/scripts/benchmark_round26b.py --output 26_formal_training_readiness/reports/round26b_model_timings.json`"
common = ("冻结 main/tag：`2d36a9ae6f8b1de06ec22e3f3593b0b510575f75` / `formal-training-v1.0`。"
          f"有界测量时审核分支 HEAD：`{summary['identity']['commit']}`。"
          "源代码：`26_formal_training_readiness/scripts/benchmark_round26b.py`、"
          "`18_independent_training_pipeline/pipeline/data_io.py`、"
          "`24_formal_training_engine/engine/worker.py`。")

write("ROUND26B_BOUNDED_BENCHMARK_PLAN.md", f"""
# Round 26-B 有界测量方案与实际范围

{common}

本轮仅对 Train/Val 实图进行两段固定窗口测量；13 个模型，每段 Train 48 批、Val 24 批；每段预热 Train 4 批、Val 2 批。Batch=16、CUDA FP32、`num_workers=0`、`pin_memory=False`、Train shuffle=True、Val shuffle=False、无加权交叉熵。全局上限 60 分钟，脚本在每批开始前检查期限。实际命令：{run}。

`benchmark_round26b.py:verify_identity()` 核对审核分支、39 任务、五项冻结文件 SHA、未授权状态及数据 COMPLETE 标记；`safe_split()` 拒绝 Test；`datasets_with_counter()` 只枚举 Train/Val 名称并计数每次真实解码；`one_window()` 将文件读取、CPU→GPU、前向与反向分开计时。每阶段用 `torch.cuda.synchronize()`，所以分项时间含同步开销，不等于无额外同步的持续训练吞吐。`synthetic_adam_and_checkpoint()` 只在独立参数上调用 Adam。

执行结果：13/13 模型完成；Train PNG 解码 21,632 次，Val 10,816 次，Test 0 次；真实模型 `optimizer.step()` 0 次。每模型 96 Train 测量批 + 8 预热批、48 Val 测量批 + 4 预热批。逐批记录见 `reports/round26b_model_timings.json`；其输入路径由 `pipeline/constants.py:DATASET_REL` 指向已冻结的完整数据集。

合成 Checkpoint 另运行 `python -B 26_formal_training_readiness/scripts/checkpoint_probe_round26b.py`，不读 PNG。CPU 内存补测仅枚举文件名并建立 CPU 模型，未解码 PNG。未启动正式 Run，未写入 `training_runs/`。
""")

write("ROUND26B_DATA_LOADER_THROUGHPUT.md", f"""
# Train/Val 加载耗时

{common}

`FixedClassImageFolder` 的全名枚举在 Train 为 {raw['dataset_enumeration']['train']['enumeration_seconds']:.3f} 秒（{raw['dataset_enumeration']['train']['files_enumerated']:,} 项），Val 为 {raw['dataset_enumeration']['val']['enumeration_seconds']:.3f} 秒（{raw['dataset_enumeration']['val']['files_enumerated']:,} 项）；每模型 DataLoader 构造与迭代器构造另见逐批 JSON。文件枚举不等于 PNG 解码。`data_io.py:load_png()` 要求 RGB、9×9、FP32 ToTensor。

下表为 `next(iterator)` 含 PNG 解码的毫秒数；P90/P95/标准差来自每模型两段各 48 或 24 个实测批，首批时间另存原始 JSON。窗口 1 是较早测量，窗口 2 是后续测量；未清除 Windows 文件缓存。

| 模型 | 集合 | 窗口1均值 | 窗口2均值 | 中位数 | P90 | P95 | 标准差 |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(loader_lines)}

Train 与 Val 实际读取分别为 {raw['actual_png_reads']['train']:,}、{raw['actual_png_reads']['val']:,} 次；Test 为 0。DWPar 首段平均读取显著高于次段，并存在长尾，不能称首段是严格冷缓存。读取、传输和计算分项没有在预算中重复相加：预算直接使用同步端到端批次时间，再另加独立合成 Adam 近似值。
""")

write("ROUND26B_MODEL_COMPUTE_BENCHMARK.md", f"""
# 13 模型无更新计算测量

{common}

模型由 `engine/worker.py:_make_model()` 构造，C2/C4 直接处理组初始 SHA 与配对构建 SHA 相等；时序模型经 `pipeline/model_factory.py:build_model()` 和 `models/forward_adapters.py` 使用 `correct` 顺序。输入 [16,3,9,9]，五类 logits，CrossEntropyLoss。Train 只做 `forward/backward`，每批 `model.zero_grad(set_to_none=True)`；Val 用 `eval()` 与 `torch.no_grad()`。无正式优化器，无参数更新。

下表单位毫秒，均值来自每模型 96 Train 和 48 Val 测量批；Train 全批包含读取、传输、前向、反向及同步，分项不再额外相加。GPU 峰值为 `torch.cuda.max_memory_allocated`，不等于整卡显存占用。逐批原始值和窗口差异见 `reports/round26b_model_timings.json`。

| 模型 | 参数 | Train全批 | 前向+Loss | 反向 | Val全批 | GPU分配峰值MiB | 初态恢复 |
|---|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(model_lines)}

13/13 通过有限 logits/loss/梯度检查，13/13 经 `load_state_dict(strict=True)` 恢复到构建前 state_dict 的逐 Tensor 完全相等。BN 的运行统计在 Train 测量中会暂时改变，之后恢复；模型不保存。每模型实际 Wall Time、GPU reserved 峰值、剩余显存和初始化耗时均见原始 JSON。EfficientNetB0 和 MobileNetV3Small 最慢；CANet 最快。有限时间测量不代表正式模型效果或完整 Epoch。
""")

write("ROUND26B_SYNTHETIC_ADAM_AND_CHECKPOINT.md", f"""
# 独立合成 Adam 与 Checkpoint

{common}

`benchmark_round26b.py:synthetic_adam_and_checkpoint()` 按正式模型参数形状创建完全独立的 CUDA Parameter 并检查 storage 指针不共享；每模型 4 次合成 Adam step。`checkpoint_probe_round26b.py` 另在独立合成参数上做 1 次 step，使用 `engine/checkpoints.py:save_checkpoint()` 和 `load_checkpoint(weights_only=True)` 保存及验证格式正确的合成 Last/Best。文件仅写入被 Git 忽略的独特 `24_formal_training_engine/outputs/round26b-*` 目录，校验后只删除本轮新建的大文件；历史产物未动。

| 模型 | Adam首步ms | 稳定步中位ms | 稳定步P95ms | Adam状态MiB | Last MiB | Best MiB | Last保存+fsync+SHA ms |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(checkpoint_lines)}

39 任务按每任务保留 Last×2 与 Best×1 的实测合成文件大小求和约 {budget['matrix_checkpoint_retention_bytes']/2**30:.2f} GiB，未计日志、文件系统分配单元和安全余量。合成 Adam 共 65 次 step；正式模型 optimizer step 为 0。合成参数不保留真实模型的梯度布局与 CUDA 调度，Adam 值仅是增量成本近似；Checkpoint 不包含真实训练结果，但载荷结构通过现有验证器。
""")

scenario_lines = []
for label, b in budget["scenarios"].items():
    row = b["epoch_sensitivity"]
    scenario_lines.append(f"| {label} | {row['10']['hours']:.1f} | {row['20']['hours']:.1f} | {row['30']['hours']:.1f} | "
                          f"{row['30']['days_24h']:.1f} | {row['30']['days_12h']:.1f} | {row['30']['days_8h']:.1f} |")
write("ROUND26B_39_TASK_REVISED_TIME_BUDGET.md", f"""
# 39 任务时间预算重估

{common}

数学工作量：每 Epoch Train=⌈308,995/16⌉=19,313 批，Val=⌈99,466/16⌉=6,217 批；39 任务最大 30 Epoch 为 Train 22,596,210、Val 7,273,890 批。各模型独立计算 `Ntrain×(实测同步Train批次+合成Adam稳定步)+Nval×实测同步Val批次+合成Last/Best保存+额外Epoch假设`。另将每任务模型初始化与数据文件枚举计入启动项。完整公式、39 行任务明细和 10/20/30 Epoch 敏感性数据见 `reports/round26b_budget.json`，由 `scripts/summarize_round26b.py:calculate()` 重算。

| 模型 | 乐观单Epoch小时 | 基准单Epoch小时 | 保守单Epoch小时 | 基准三Seed×30Epoch小时 |
|---|---:|---:|---:|---:|
{chr(10).join(budget_lines)}

| 情景 | 10 Epoch小时 | 20 Epoch小时 | 30 Epoch小时 | 30 Epoch按24h天 | 按12h天 | 按8h天 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(scenario_lines)}

乐观使用实测批次与合成Adam中位数，额外 Epoch 开销取 0；基准使用均值×1.25、另加每 Epoch 15 秒；保守使用 P95×2、另加每 Epoch 60 秒。倍率和额外秒数属于**情景假设**，不是置信区间，也不是实测长时间频率降档。Checkpoint 每 Epoch 假设 Last+Best 都保存，可能高估 Best 写盘。读取、传输与计算已包含在同步全批时间中，未再次相加。

Round 26-A 旧三档 30 Epoch 为 179.6 / 582.3 / 1829.7 小时，来自统一人为批次假设。本轮 30 Epoch 为 {budget['scenarios']['optimistic']['epoch_sensitivity']['30']['hours']:.1f} / {budget['scenarios']['baseline']['epoch_sensitivity']['30']['hours']:.1f} / {budget['scenarios']['conservative']['epoch_sensitivity']['30']['hours']:.1f} 小时，来自 13 模型分别测速。降低的主因是 9×9 PNG 缓存条件下的实测批次仅数毫秒至数十毫秒；长时温控、真正 Adam 布局、正式指标与事务成本、磁盘缓存变化尚未实测。10/20 Epoch 只是工作量敏感性，不能预测 EarlyStopping。

测速进程没有调用正式训练入口的 `r20.reproducibility.seed_strict()`，因此其 CUDA 确定性算法开关与正式 Worker 未经等价核验。这是预算外推的额外限制；本轮未以重新读取 Train/Val 图片的方式消除该缺口。
""")

samples = raw["resource_samples"] + [v["resource_before"] for v in raw["models"].values()] + [v["resource_after"] for v in raw["models"].values()] + [p for v in raw["models"].values() for p in v.get("resource_between_windows", [])]
gpu = [[float(v.strip()) for v in x["gpu"]["raw"].split(",")[1:]] for x in samples if x["gpu"].get("raw")]
write("ROUND26B_RESOURCE_AND_THERMAL_OBSERVATIONS.md", f"""
# 资源与热状态观察

{common}

`benchmark_round26b.py:monitor()` 在开始、文件枚举后、每模型前后和两窗口之间采样；共 {len(samples)} 个带 UTC 时间戳的 nvidia-smi / 电源 / 磁盘记录（逐条见原始 JSON）。GPU 为 RTX 5060 Laptop；PyTorch {raw['environment']['torch']}，CUDA runtime {raw['environment']['cuda_runtime']}，cuDNN {raw['environment']['cudnn']}。采样到 GPU 温度最高 {max(x[0] for x in gpu):.0f}°C、功耗最高 {max(x[1] for x in gpu):.2f}W、利用率最高 {max(x[2] for x in gpu):.0f}%、整卡显存已用最高 {max(x[3] for x in gpu):.0f}MiB。最低可用磁盘空间 {min(x['disk_free_bytes'] for x in samples)/2**30:.2f}GiB。所有电源采样 AC=1。

Windows 平衡电源方案只读 `powercfg /q SCHEME_CURRENT SUB_SLEEP STANDBYIDLE` 返回交流睡眠 0 秒（从不）；`HIBERNATEIDLE` 返回交流休眠 0x708=1800 秒。短时无异常不能排除长时温控或休眠；本轮未更改设置。`Get-CimInstance Win32_Processor` 因访问被拒而未取得 CPU 利用率，应标为不可用。

原始测量进程中 Windows `GetCurrentProcess` 的 ctypes 返回类型未声明为指针，故 CPU RSS 采样为 null；已在脚本修正句柄声明，**未重复实际 PNG 测速**。随后独立仅枚举文件名、构造 CPU 模型的补测（`reports/round26b_cpu_memory_supplement.json`）在枚举前工作集 {memory['samples']['before_enumeration']['working_set_bytes']/2**20:.1f} MiB、枚举后 {memory['samples']['after_enumeration']['working_set_bytes']/2**20:.1f} MiB，模型构造采样最高 {max(x['working_set_bytes'] for x in memory['model_cpu_construction_working_set'].values())/2**20:.1f} MiB，PNG 解码 0；这些不是与 GPU 批次同步取得的正式峰值。原始测量 CPU 利用率和工作集峰值均无法可靠补填。
""")

write("ROUND26B_FINAL_GO_NO_GO.md", f"""
# Round 26-B 结论：CONDITIONAL GO

{common}

13/13 正式模型完成两段有界 Train/Val 无更新测速；Train 实图读取 21,632 次、Val 10,816 次、Test 0 次。真实模型正式优化器构造 0 次、`optimizer.step()` 0 次；合成 Adam 65 次。Train/Val 每类目录计数与 `pipeline/constants.py:EXPECTED_COUNTS` 完全一致。C2/C4 初始化共享状态经 `engine/worker.py:_make_model()` 核验。22 项本轮 CPU 审计单元测试全部通过；合成 Checkpoint 13×2 次保存/安全读取通过。未启动完整 Epoch、39 项训练或正式 Run；未改动训练授权。

**预算结论：** 30 Epoch、39 任务的乐观/基准/保守情景约 {budget['scenarios']['optimistic']['epoch_sensitivity']['30']['hours']:.1f}/{budget['scenarios']['baseline']['epoch_sensitivity']['30']['hours']:.1f}/{budget['scenarios']['conservative']['epoch_sensitivity']['30']['hours']:.1f} 小时。EfficientNetB0、MobileNetV3Small 最耗时。短时多模型读盘和 GPU 计算证据比 Round 26-A 的统一假设强，但长期热状态、真实 Adam 更新、完整指标和 Checkpoint 事务、文件系统缓存变化仍未知，不能把预算当成承诺。建议用户决定是否先单独授权一个完整 Epoch 预实验以缩小长期预算误差；本轮没有执行该实验。

**尚未解决：** CPU 利用率因系统权限未获取；原测速进程 RSS 未采得，仅有不读 PNG 的补测。AC 休眠设置为 1800 秒，需在无人值守前由用户/系统管理员确认运行策略，不能靠本轮短测排除风险。正式训练前仍需用户确认 39 任务、三 Seed、参数与时间预算，并创建绑定冻结身份的独立授权；当前 `training_authorized=false`。

测速进程未调用正式 Worker 的 `seed_strict()` 确定性配置，故 CUDA 算法选择与正式训练可能不同。若要求严格等价的时间预算，应在另行批准的限定测量中补核该差异；本轮结果仍是非正式的短时容量估计。

`CONDITIONAL GO` 仅表示可以进入正式训练参数与资源授权讨论，不代表训练已经获准。需要继续封存 Test，正式训练后对 Test 的访问另行授权。
""")

print("rendered 7 reports")
