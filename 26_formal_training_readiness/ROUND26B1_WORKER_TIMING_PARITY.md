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
