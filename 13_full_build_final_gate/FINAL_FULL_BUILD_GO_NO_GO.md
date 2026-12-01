# 第 13 轮正式全量构建门槛结论

**CONDITIONAL GO（提交审核用，不是正式构建授权）。** 冻结 v1.0 配置未改变；新增 DLC/掩码/R_count 可从原始 CSV 独立复算；16 项单元测试、1,500 张真实图、15 格精确配额、完整像素和哈希验证通过。证据分别见 [`unit_test_results.json`](unit_test_results.json)、[`final_gate_results.json`](final_gate_results.json)、[`MANIFEST_PROTOCOL_COMPLIANCE.md`](MANIFEST_PROTOCOL_COMPLIANCE.md) 与 [`INDEPENDENT_METADATA_VERIFICATION.md`](INDEPENDENT_METADATA_VERIFICATION.md)。

正式执行仍须 ChatGPT 与用户审核并另行授权。获授权后，应在运行前再次确认分支/代码版本、冻结配置 SHA、五份原始 CSV 和五份窗口 TSV 的 SHA；目标输出目录必须不存在，且同卷空闲至少 6 GiB，如实际环境表明需要更多则提高门槛。正式运行需监视磁盘、内存、速度与异常；最终必须核对 509,835 张图、每 split×类别冻结数量、独立逐图验证、无多余 PNG、manifest/verification 哈希及唯一原始窗口身份，之后才允许 `COMPLETE` 标记（[`stream_build.py`](stream_build.py) `run()`、[`independent_verify.py`](independent_verify.py) `verify_run()`）。有界运行只能得到 `BOUNDED_COMPLETE`。若发生中断，保留 `INCOMPLETE`，恢复脚本再次执行逐图和逐格核验（[`recover_bounded.py`](recover_bounded.py)）。

残余限制：真实补测中未观察 DLC 0 报文，仅单元测试覆盖；完整 509,835 张的长期吞吐、目录/MFT 开销和峰值内存尚未实测。真实构建之后补充的冗余校验未重新跑 1,500 图端到端，最终独立验证与单元测试已经针对最终代码重跑。历史第 12 轮故障目录仍为原始审计证据，没有重新标记。第 13 轮未生成正式数据集、未训练、未改模型、未合并或推送本分支。
