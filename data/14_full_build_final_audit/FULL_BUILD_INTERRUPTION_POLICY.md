# 正式 full 构建中断处理规则

查阅第 13 轮 [`stream_build.py`](../../13_full_build_final_gate/stream_build.py) `run()` 第 151–159、227–249 行和本目录同源修订版：输出目录已存在即 `FileExistsError`；新运行一开始写 `INCOMPLETE`，独立验证全部通过后 full 模式才写 `COMPLETE.json`。异常被 Python 捕获时还会写 `failure.json`；断电或进程被终止时可能只留下 `INCOMPLETE` 与部分产物。所有这些状态都**不是完整数据集**。

正式 full 模式目前**没有续跑或原地恢复实现**。[`recover_bounded.py`](recover_bounded.py) 第 13–16 行明确要求 `mode == 'bounded'` 且存在失败记录；不能用于 full，也不能通过把 full 元数据改成 bounded 来绕过验证。full 中断后保留旧 run_id 的部分目录供审计，另起**新的 run_id 从头构建**；不得手工拼接两个运行目录，不得删除、覆盖或重新标记旧目录。即使中断点已写完全部 PNG、尚未完成验证，也要另起 run_id，除非未来另行设计、审核并授权专用 full 恢复工具。

本轮没有执行 full、恢复 full 或生成新 PNG。第 13 轮旧门槛报告中泛称“恢复脚本”的文字应按本政策限定为 bounded 模式；以后正式构建授权以本政策为准。
