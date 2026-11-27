# 第 16 轮：正式全量构建归档

本轮只归档第 15 轮已经完成的正式构建证据、建立项目轮次索引并同步私有 GitHub；没有重新构建、训练、修改模型或移动历史文件。

- 冻结协议：`ILiPar-B-C-v1.0`；配置见 `../11_dataset_builder_pilot/frozen_protocol_v1.json`，SHA-256 为 `c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6`。
- 正式数据集仍位于 `../data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/`。本目录只保存七份小型、逐字节复制的执行证据及本轮文档，不包含 PNG 或 910,284,916 字节的 `manifest.jsonl`。
- 正式 PNG 和 manifest 记录各 509,835；15 个 split×类别格与冻结配置完全一致。`verification.json` 和独立复核 `independent_recheck.json` 均报告全窗口精确匹配、无缺失/重复/额外/替换/顺序错误、像素与标签检查通过。
- `COMPLETE.json` 存在；`INCOMPLETE`、`failure.json`、`BOUNDED_COMPLETE.json` 不存在。`run_meta.json` 中的 `status` 是构建开始时写入的静态警示语，见第 15 轮 `stream_build.py:168-172`，并非事后更新的最终状态；完成判据见 `stream_build.py:52-69,243-258`。
- 七份复制证据的文件名、字节数与 SHA-256 见 `SHA256SUMS.txt`。`independent_recheck.json` 保留原有 UTF-16 编码，没有改写或重新序列化。构建和独立复核的 stderr 日志均为空，未复制到 Git。

下一阶段可以在用户与 ChatGPT 审核该数据集和归档后，安排数据集复核、模型复现、基线实验与消融实验；这些工作本轮均未开始。项目总目录和各轮提交见 `../00_project_control/ROUND_INDEX.md`。
