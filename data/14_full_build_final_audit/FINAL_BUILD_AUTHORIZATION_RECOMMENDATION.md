# 第 14 轮正式构建授权建议

**建议：标签阻断风险解除；正式全量构建仍须单独批准。** [`RAW_LABEL_DLC_CROSS_AUDIT.json`](RAW_LABEL_DLC_CROSS_AUDIT.json) 显示五来源 17,558,347 行与 650,307 个窗口完整核对，按末列解析与第 07 轮 TSV 的 T/R 计数差为 0，四来源短 DLC 200,665 行全为显式 R。冻结每来源 `expected_counts` 和总 `expected_total_counts` 均不变，因此第 13 轮 1,500 张有界试运行的原始标签依据仍成立。旧 schema 的 1,500 张图由第 13 轮验证器只读重验 1,500/1,500 通过，证据见 [`LEGACY_1500_READONLY_CHECK.json`](LEGACY_1500_READONLY_CHECK.json)；但其逐图 manifest 缺少 `protocol_version`，不能宣称符合修订后的逐图 schema。

新版本化构建器及验证器在本目录，17 项单元测试通过；**本轮没有生成新 PNG**，所以其新逐图字段尚缺真实输出样本。正式构建前应由用户与 ChatGPT 审核这两份代码及第 14 轮报告，确定并记录代码 Git commit；目前第 13、14 轮文件仍未提交，`data/14-full-build-final-audit` 的 HEAD 仍为第 12 轮提交 `50778d4685d51e196b73d746d6d154d4dab00a88`，不能把该 SHA 当作第 14 轮代码版本。未来正式执行应使用新 run_id、新版本化代码，预检原始 CSV/TSV/配置 SHA、同卷至少 6 GiB 空闲，并验证 509,835 张的各格计数、逐图版本、掩码、像素及身份后才允许 `COMPLETE`（[`stream_build.py`](stream_build.py)、[`independent_verify.py`](independent_verify.py)）。若中断必须另起 run_id，参见 [`FULL_BUILD_INTERRUPTION_POLICY.md`](FULL_BUILD_INTERRUPTION_POLICY.md)。

**当前状态：CONDITIONAL GO，待代码和报告审核及正式全量构建授权。** 不因本次标签一致性而推断采集会话独立、消除所有数据泄漏风险或证明模型性能。本轮未训练、未生成正式数据集、未修改冻结 v1.0 配置、历史 CSV/TSV/PNG/权重或 `main`，也未提交、推送或合并第 14 轮。
