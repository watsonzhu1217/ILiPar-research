# 独立 split、输入身份与像素复核

审阅者可只读复核：`& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\12_full_build_readiness\independent_verify.py' bounded_1500`；本轮再次执行得到 `verified_images=1500`、15 格各 100、manifest SHA `0488833c0f616cffe52ddaa77dc966eb713318a4cc1b82923d9313acae0d8d80`，与 `readiness_summary.json` 一致。

`independent_verify.py:independent_split()` 单独实现来源内边界判定，不调用 `stream_build.py:builder_split()` 或第 11 轮的 `dataset_builder.decision()`。它独立按每源原始行、窗口号和真实首末时间戳核对 100 窗/7 秒、伪表头窗和共同尾段；`independent_record()` 在转整数前先验证正常源有效 Data 字节的整数性，避免 `int(float(x))` 隐式截断。第 12 轮 `test_readiness.py` 共 **10/10 项通过**：ID 0/1/2047 与负/超限、DLC 0/2/5/8、非整数、伪表头、100 窗边界、7 秒精确边界、攻击片段贴边、共同尾段、合成中断与完成标记。小型结果在 `unit_test_results.json`。

预检 `stream_build.py:preflight()` 在写任何输出前逐文件核对五份原始 CSV 和五份窗口 TSV SHA，重新计算全部冻结类别数与 509,835 总目标并检查空闲空间。TSV 期望 SHA 来自第 07 轮 `{source}_provenance_summary.json:sha256.manifest`，实际记录在 `input_identity_results.json:window_tsv_sha256`；配置 SHA 固定为第 11 轮冻结值。独立复核器再次核对 TSV SHA 与 run metadata，并对每张 manifest 按来源单调窗口号回读原始 27 行、标签、split、PNG 文件 SHA 与 243 字节 RGB 像素。全量模式还要求五类各集合数量完全等于冻结配置。

真实有界运行：`bounded_1500` **1,500/1,500** 张像素、标签、split、原始窗口身份全部通过，15 格各 100；短 DLC 图 **369**。`bounded_450` 在 instrumentation 故障后由 `recover_bounded.py` 独立重验 **450/450**，15 格各 30，短 DLC 图 **103**；`memory_20` **20/20** 通过，均为 train/Normal，其中 20 张含短 DLC。以上各目录的 `verification.json` 和完成标记在 Git 排除的 `outputs/`，小型概览 `readiness_summary.json`。三次验证合计 **1,970 张完成态**；另有受控中断留下的 30 张明确处于 `INCOMPLETE`，总真实写图 **2,000**，没有启动 509,835 张全量构建。

本轮结论限定于机器规则和上述有界输出；没有证明采集会话独立，也没有训练或模型精度评价。
