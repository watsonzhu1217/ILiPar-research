"""Render B.1 audit reports from saved synthetic timings and immutable B data."""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "26_formal_training_readiness"
data = json.loads((R / "reports/round26b1_results.json").read_text(encoding="utf-8"))
budget = json.loads((R / "reports/round26b1_budget.json").read_text(encoding="utf-8"))
old = json.loads((R / "reports/round26b_budget.json").read_text(encoding="utf-8"))


def write(name, body):
    path = R / name
    if path.exists():
        raise FileExistsError(path)
    path.write_text(body.strip()+"\n", encoding="utf-8")


def med(rows, key):
    return statistics.median(r[key] for r in rows)*1000


def p95(rows, key):
    x = sorted(r[key] for r in rows)
    k = (len(x)-1)*.95
    lo = int(k)
    return (x[lo]+(x[min(lo+1,len(x)-1)]-x[lo])*(k-lo))*1000


strict = data["children"]["strict"]
default = data["children"]["default"]
model_lines = []
budget_lines = []
for name, s in strict["models"].items():
    d = default["models"][name]
    ratio = budget["scenarios"]["baseline"]["per_model"][name]["strict_to_default_synthetic_compute_ratio"]
    model_lines.append(f"| {name} | {med(d['train'],'forward_loss_seconds')+med(d['train'],'backward_seconds'):.2f} | "
                       f"{med(s['train'],'forward_loss_seconds')+med(s['train'],'backward_seconds'):.2f} | "
                       f"{ratio['train']:.2f} | {med(s['train'],'gradient_check_seconds'):.2f} | "
                       f"{med(s['train'],'synthetic_parameter_check_seconds'):.2f} | "
                       f"{med(s['val'],'metric_update_seconds'):.2f} |")
    prev = old["scenarios"]["baseline"]["per_model"][name]["epoch_seconds"]/3600
    b = budget["scenarios"]
    budget_lines.append(f"| {name} | {prev:.3f} | {b['optimistic']['per_model'][name]['epoch_seconds']/3600:.3f} | "
                        f"{b['baseline']['per_model'][name]['epoch_seconds']/3600:.3f} | "
                        f"{b['conservative']['per_model'][name]['epoch_seconds']/3600:.3f} |")

write("ROUND26B1_WORKER_TIMING_PARITY.md", """
# Round 26-B.1 正式 Worker 与测速边界逐项对齐

基线：`audit/26-formal-training-readiness` 的 `661dabb7c420f188b1718c221e67e9de6e9e9cfe`。对照对象：`24_formal_training_engine/engine/worker.py:_run_epoch()` 与 `26_formal_training_readiness/scripts/benchmark_round26b.py:one_window()`。本轮不修改正式 Worker 或 Round 26-B 原始报告。

| Worker 操作与代码行 | Round 26-B 覆盖 | B.1 补测/预算处理 | 重复计数判断 |
|---|---|---|---|
| DataLoader 迭代取数，worker.py:105；benchmark:155,164 | 实图 `next(iterator)` 已计时；迭代器构造另记 | 保留原始批次读数；每 Epoch 加迭代器构造 | 原批次时间已含 PNG 解码，不再另加读取均值 |
| 输入/标签契约及 CPU→GPU，worker.py:106-108 | 传输已计时；形状检查未单列 | 形状检查属于未单列开销，留在情景额外量 | 不重加传输 |
| 清梯度、Forward、logits 有限性、Loss 有限性，worker.py:110-114 | Round 26-B 同步 `forward_loss_seconds` 已计入 | 合成严格模式只估计算法设置差额 | 不重加完整 Forward |
| Backward，worker.py:115 | 原批次已计时 | 严格模式合成对照只估计差额 | 不重加完整 Backward |
| 梯度有限性，worker.py:116-117 | 实际执行但在 Round 26-B 的 t4 **之后**，未计入批次时间 | B.1 用真实临时梯度计时并加入 | 原预算没有该项 |
| Adam，worker.py:118 | Round 26-B 在独立形状匹配参数上合成测量 | 沿用原预算，不重复执行 Adam | 原预算已单独加一次 |
| 更新后参数有限性，worker.py:119-120 | 未测 | B.1 用独立参数按 Worker 语义计时并加入 | 原预算没有该项；未更新正式模型 |
| Val Forward/Loss，worker.py:121-126 | 原批次已同步计时 | 严格模式合成对照只估计差额 | 不重加完整 Val Forward |
| Val 指标累加，worker.py:127；r20/metrics.py:55-67 | 未测 | B.1 调用正式 `FiveClassAccumulator.update()`，含 CUDA→CPU 与混淆矩阵更新 | 原预算没有该项 |
| 样本计数与 Loss 转浮点，worker.py:128-129 | 原批次外；未单列 | B.1 测量 `float(loss.detach())*len(labels)` 并加入；整数计数留在额外量 | 无重复 |
| 心跳，worker.py:130；_heartbeat():89-99 | 未测 | B.1 测跳过写入和强制写入；前者逐批，后者按 30 秒与边界估算 | 原预算没有该项；实际频率待完整 Epoch 证实 |
| Val 汇总 `accumulator.compute()`，worker.py:135 | B.1 调用了但未独立计时 | 留在原预算的每 Epoch 额外假设 | 仍未精确测量 |
| RNG、Checkpoint 事务，worker.py:139-155,285-293 | Round 26-B 已测合成 Last/Best 保存、fsync、SHA | B.1 只加一次 `capture_rng()`；配置 digest 已包含于旧保存验证，不再加；完整事务 JSON 链仍属额外假设 | 避免重复加 Checkpoint 和配置 digest |

原始批次同步计时包含分项同步与有限性检查的开销；正式 Worker 不在每阶段显式同步，因此所有分项相加与实际连续吞吐不等价。`reports/round26b1_results.json` 保存每次合成原始计时，`reports/round26b1_budget.json` 逐模型列出每项新增成本。
""")

write("ROUND26B1_DETERMINISM_CALIBRATION.md", f"""
# 严格确定性模式合成校准

`scripts/probe_round26b1.py` 启动两个**独立 Python 子进程**，在导入 Torch 前均设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 与 `PYTHONHASHSEED=20261128`。严格子进程调用 `20_training_protocol_hardening/r20/reproducibility.py:seed_strict(20261128, device='cuda:0')`；默认子进程只设置同种子，用于同输入对照。两者均使用 [16,3,9,9] FP32 合成张量和相同 13 模型工厂，不读取真实 PNG。

严格子进程实测标志：deterministic algorithms=True、cuDNN deterministic=True、benchmark=False、matmul TF32=False、cuDNN TF32=False、默认 dtype=float32；`CUBLAS_WORKSPACE_CONFIG`、`PYTHONHASHSEED` 均正确。默认子进程 deterministic algorithms=False、cuDNN deterministic=False、cuDNN TF32=True。原始标志和环境见 `reports/round26b1_results.json:children.*.flags`。

每模型 Train 3 次预热+12 次测量，Val 1 次预热+8 次测量；下表毫秒，合成 Train 计算=前向+Loss+反向的各段中位数之和。全部 13 模型严格模式成功，无 CUDA 报错；没有构建正式优化器、没有正式 `optimizer.step()`。

| 模型 | 默认合成计算 | 严格合成计算 | 严格/默认比 | 梯度检查 | 独立参数检查 | Val 指标更新 |
|---|---:|---:|---:|---:|---:|---:|
""" + "\n".join(model_lines) + """

13 个模型的严格合成 Train 计算中位数均高于本轮默认子进程；这一观察不能单独归因于 deterministic algorithms，因为 cuDNN TF32 也同时改变。两子进程都设置了 cuBLAS workspace，而 Round 26-B 原始实图测速没有记录这一环境值；本轮使用严格/默认的**合成计算比**只调整旧数据的计算部分，不能称为正式完整 Epoch 的严格确定性实测比。
""")

scenario = budget["scenarios"]
scenario_lines = []
for key, row in scenario.items():
    vals = row["epoch_sensitivity"]
    scenario_lines.append(f"| {key} | {vals['10']['hours']:.1f} | {vals['20']['hours']:.1f} | {vals['30']['hours']:.1f} | "
                          f"{vals['30']['days_24h']:.1f} | {vals['30']['days_12h']:.1f} | {vals['30']['days_8h']:.1f} |")
write("ROUND26B1_REVISED_39_TASK_BUDGET.md", """
# 39 任务预算最终校准（情景，不是完整 Epoch 实测）

`scripts/budget_round26b1.py:calculate()` 直接读取未覆盖的 Round 26-B 逐批 JSON、旧预算及本轮严格/默认合成计时。每模型先保留旧同步 Train/Val 全批数据和已加的合成 Adam、Last/Best 保存；只向 Train 增加有限梯度检查、独立合成参数检查、Loss 转浮点、心跳跳过检查及严格计算差额；向 Val 增加正式指标 `update()`、Loss 转浮点、心跳和严格计算差额。每 Epoch 另加 RNG 捕获、迭代器创建及估计的周期心跳写入。配置 digest 不加第二次，Checkpoint 和 Adam 也不重复加。

严格计算差额取本轮同合成输入的严格/默认计算比，乘到 Round 26-B 原始计算**分项**；读取和传输保持原值。负差额归零，原始比仍完整保留在 JSON。乐观=中位数，基准=均值及原 1.25 长期倍率，保守=P95 及原 2 倍长期倍率；额外每 Epoch 假设沿用 Round 26-B 的 0/15/60 秒。这些倍率与额外秒数是人为工作量情景，绝非统计置信区间。

| 模型 | Round26-B基准单Epoch小时 | B.1乐观 | B.1基准 | B.1保守 |
|---|---:|---:|---:|---:|
""" + "\n".join(budget_lines) + """

| 情景 | 39任务×10Epoch小时 | ×20Epoch小时 | ×30Epoch小时 | 30Epoch按24h天 | 按12h天 | 按8h天 |
|---|---:|---:|---:|---:|---:|---:|
""" + "\n".join(scenario_lines) + f"""

Round 26-B 的 30 Epoch 旧三档为 {old['scenarios']['optimistic']['epoch_sensitivity']['30']['hours']:.1f}/{old['scenarios']['baseline']['epoch_sensitivity']['30']['hours']:.1f}/{old['scenarios']['conservative']['epoch_sensitivity']['30']['hours']:.1f} 小时；本轮为 {scenario['optimistic']['epoch_sensitivity']['30']['hours']:.1f}/{scenario['baseline']['epoch_sensitivity']['30']['hours']:.1f}/{scenario['conservative']['epoch_sensitivity']['30']['hours']:.1f} 小时。增加主要来自逐参数梯度/参数有限性检查及严格模式计算差额，Val 指标成本相对较小。39 个任务的完整逐项预算及成本拆分见 `reports/round26b1_budget.json`。

完整 Epoch 下 Windows 文件缓存、GPU 长期频率、真正 Adam 梯度布局、全事务写盘、指标汇总和实际心跳次数仍未实测；早停 10/20/30 仅是工作量敏感性，不预测收敛。若用户要求更可信的日历承诺，仍建议单独申请一个完整 Epoch 预实验，不能在本轮启动。
""")

write("ROUND26B1_FINAL_REVIEW.md", f"""
# Round 26-B.1 最终判断：CONDITIONAL GO

本轮 13/13 模型分别在默认与严格 CUDA 子进程完成有界合成前向、Loss、反向；严格标志与正式 `seed_strict()` 一致。实际梯度检查、独立参数有限性检查、正式 Val 指标更新、Loss 转浮点、心跳与 RNG 捕获已补测；正式模型优化器构造和 step 均为 0。原 Round 26-B 数据、报告和冻结文件未覆盖；Test PNG 访问 0；`training_runs/` 前后元数据快照相同。详见两份机器可读 JSON。

关键维护修正：`tests/test_round26b.py::test_20_no_training_runs_output()` 不再假设整个 `training_runs/` 必须不存在，而是确认原测速的合成产物处于允许目录、没有正式 Run 或正式优化器更新。它不会清理用户已有 Run。

新 39 任务 30 Epoch 乐观/基准/保守情景为 """ + "/".join(f"{scenario[s]['epoch_sensitivity']['30']['hours']:.1f}" for s in ("optimistic","baseline","conservative")) + """ 小时。该预算比 Round 26-B 更贴近正式 Worker 的逐批操作，但仍是短时真实 I/O 加合成计算/Adam/Checkpoint 的数学外推。正式 Worker 的参数检查发生在 Adam 更新后，本轮仅在独立同形参数上模拟其检查成本；没有执行真实模型更新。完整事务与长期热状态等仍未实测。

**结论：CONDITIONAL GO，仅可进入正式训练方案与资源预算授权讨论。** 如需要更可靠的长期预算，建议用户单独决定是否批准一个完整 Epoch 预实验。正式训练授权仍为 `false`；本轮没有创建授权文件、正式 Run 或访问 Test。
""")

print("rendered 4 Round 26-B.1 reports")
