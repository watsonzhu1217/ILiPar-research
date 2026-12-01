# 第 16 轮归档与 GitHub 同步报告

## 归档范围与实测结果

本轮从 `data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/` 复制 `FULL_BUILD_EXECUTION_REPORT.md`、`run_meta.json`、`verification.json`、`independent_recheck.json`、`COMPLETE.json`；从同级 `outputs/` 复制 `.execution.txt` 和 `.stdout.log`。七份证据均逐字节复制，前后 SHA-256 一致，详细文件名、大小和哈希见 `SHA256SUMS.txt`。两个 stderr 日志都是 0 字节，未纳入归档。独立复核 JSON 是原样保留的 UTF-16 文件。

正式数据集始终位于 `data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/`。本轮没有复制、移动或重新生成 509,835 张 PNG、910,284,916 字节的 `manifest.jsonl`、原始 CSV、窗口 TSV、权重或整个 `outputs/`。这些大型文件仍在本地原位置并受 `.gitignore` 的 `**/outputs/` 规则排除。

只读归档前检查再次证实：实际 PNG 数量和 manifest 行数均为 **509,835**；`COMPLETE.json` 所记录的 manifest 与 `verification.json` SHA 等于实际 SHA；`verification.json` 内的独立结果与单独执行的 `independent_recheck.json` 在关键验证对象上完全相同；15 个 split×类别格均等于 `11_dataset_builder_pilot/frozen_protocol_v1.json` 的冻结数量。预期窗口、manifest 记录和精确匹配各为 509,835，缺失、重复、额外、身份替换、顺序错误均为 0。`COMPLETE.json` 存在，`INCOMPLETE`、`failure.json`、`BOUNDED_COMPLETE.json` 均不存在。

`run_meta.json` 的 `status: INCOMPLETE until a verified completion marker exists` 是构建开始时写入的**静态警示语**，见第 15 轮 `data/15_full_build_integrity_gate/stream_build.py:168-172`；源码没有在成功后改写它。真正的完成判据是独立验证通过后写入 `verification.json`，由 `completion_marker()` 生成 `COMPLETE.json` 并移除 `INCOMPLETE`，见该文件 `:52-69,243-258`。本轮没有修改原始 `run_meta.json`。

## 项目目录与状态

新建 `00_project_control/ROUND_INDEX.md`，列出第 01–16 轮实际目录、目的、交付、归档提交及衔接；在 `00_project_control/PROJECT_STATE.md` 尾部追加本轮状态，未删除历史记录。第 01–12 轮仍在根目录原有文件夹，第 13 轮实际在根目录 `13_full_build_final_gate/`，第 14、15 轮在 `data/14_full_build_final_audit/`、`data/15_full_build_integrity_gate/`，第 16 轮在根目录 `16_full_build_execution/`。第 13 轮实际位置与此前预期的 `data/13_full_build_final_gate/` 不同；本轮只据实建立索引，**没有移动任何历史目录或文件**。

## Git 与 Private 远端

| 项目 | 实际结果 |
| --- | --- |
| 仓库 | `watsonzhu1217/ILiPar-research`，GitHub 已认证接口显示 `visibility=private` |
| 分支 | `data/16-full-build-execution-archive` |
| 第 16 轮主体归档提交 | `16ed79579e13a3cedbec08dafb2f03626a930bd6`，`Archive round 16 full build execution` |
| 该提交直接父提交 | `d8fdb92d03da80c8abf6599b81f264de43104dc9` |
| 主体提交范围 | 11 个小型文件，总 43,354 字节；仅 `16_full_build_execution/`、`00_project_control/ROUND_INDEX.md`、`00_project_control/PROJECT_STATE.md` |
| 远端首次推送与核验 | `origin/data/16-full-build-execution-archive` 已指向 `16ed79579e13a3cedbec08dafb2f03626a930bd6` |
| 第 15 轮远端 | `d8fdb92d03da80c8abf6599b81f264de43104dc9`，未变 |
| 第 14 轮远端 | `d329c873cc6526ad76e359fe9edca732bd4af053`，未变 |
| `main` 远端 | `15a35b9944cc11ed698324566dcc13b9481a8dac`，未变 |
| 历史基准标签 | 远端 annotated tag 对象 `9e8cce9c190c4d807ec826ef6e98a86fbff753a1`，指向提交 `001d82aeaf7bbadb262b3d078f8961ccb443f44d`，未变 |

主体提交的暂存清单经逐路径检查，无 PNG、manifest、CSV、TSV、权重、环境、安装程序、凭据或整个 `outputs/`。`.txt` 和 `.log` 被原有忽略规则排除，只有用户指定的三份小型证据通过逐路径 `git add -f` 纳入；没有使用 `git add .`。逐文件检查没有实际尾随空格或制表符，`git -c core.whitespace=cr-at-eol diff --cached --check` 通过；原样复制的 CRLF 证据未改写。没有 force push、merge、rebase、历史改写或算法修改。

本报告是在主体归档提交成功推送并核验之后编写，连同索引中的主体提交 SHA 更新，另作一个仅含文档的后续提交以保留准确的时间顺序。**本报告记录的 SHA 是主体归档提交；报告发布提交的 SHA 以该远端分支最新 ref 和交付答复为准。**

## 下一步

本轮没有进行模型训练、准确率评估或消融。后续应先由用户与 ChatGPT 复核正式数据集和本归档，再另行授权数据集复核、模型复现、基线及消融实验。此处不启动下一轮。
