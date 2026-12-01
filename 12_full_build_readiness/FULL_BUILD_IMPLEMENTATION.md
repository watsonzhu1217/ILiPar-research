# 冻结协议 v1.0 全量构建器实现

基准 commit `7f8d88d0b693fd4310c50847b97e1186ca0d06c7`；本地分支 `data/12-full-build-readiness`。`stream_build.py` 与 `independent_verify.py` 独立于历史预处理源码，读取第 11 轮 `frozen_protocol_v1.json`（SHA-256 `c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6`）。v1.0 的 27 行锚点、五源边界、7 秒/100 窗、共享尾段排除、ID/字节缩放及 **509,835** 张全量目标均未修改。输入身份校验小型记录见 `input_identity_results.json`：五份原始 CSV 完整 SHA 和五份第 07 轮窗口 TSV 完整 SHA 均在**创建输出目录前**重算，且源内各 split/类别总数须等于冻结配置；输出空间检查也先执行。

构建时按来源顺序同步流式读取原始 CSV 与 TSV，始终只保留当前 27 条原始记录及当前 PNG 字节；不缓存 509,835 张图。原始窗口号必须连续，源内超出可用前段即停止；伪表头污染窗及 embargo 不写图。`parse()` 严格拒收负/超 2047 CAN ID、非法 DLC/载荷、非整数正常源有效字节和不可信 R/T；DLC 外填零，不修改原始文件。每张图以 `images/{split}/{class}/{source}_{global_window}.png` 唯一命名，先写 `.png.tmp`，再在同目录原子替换；对应 manifest JSONL 记录原始文件 SHA、原始行区间、窗口身份、split、T 数、PNG/像素 SHA。每 100 张 flush+fsync manifest；中断时多出的 PNG 或未落盘 manifest 均由 `INCOMPLETE` 标记为待核验，不当成完整集。

每个新 run ID 在 Git 排除的 `12_full_build_readiness/outputs/` 下建独立目录，已有目录一律拒绝覆盖。输出开始即有 `INCOMPLETE`；只有**所有目标图都生成、PNG 数精确相等、`independent_verify.py` 重新按原始 CSV 验证每张图与总类别数**后，才写 `verification.json` 并原子发布 `COMPLETE.json`（仅 full）或 `BOUNDED_COMPLETE.json`（有界），然后移除 `INCOMPLETE`。`failure.json` 明确失败时已登记数量和需重验状态。`recover_bounded.py` 只对带失败记录的有界运行重验全量局部产物，全部通过后才补发有界完成标记；不拼接或覆盖旧目录。

本轮命令（**未运行 full**）：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\12_full_build_readiness\test_readiness.py'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\12_full_build_readiness\stream_build.py' --mode bounded --run-id fault_30 --inject-failure-after 30
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\12_full_build_readiness\stream_build.py' --mode bounded --run-id bounded_1500
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\12_full_build_readiness\recover_bounded.py' bounded_450
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\12_full_build_readiness\stream_build.py' --mode bounded --run-id memory_20 --max-images 20
```

完整模式在代码中要求显式 `--mode full --allow-full`，当前阶段**未授权也未执行**。正式运行前仍须审核 `FULL_BUILD_GO_NO_GO.md`，并设置独立新版本目录及不与试运行混用的 run ID。试运行路径仅供审计，不可用于训练。
