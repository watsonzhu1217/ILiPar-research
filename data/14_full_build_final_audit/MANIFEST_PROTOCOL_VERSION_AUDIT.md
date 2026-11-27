# 逐图协议版本字段审计

冻结 [`frozen_protocol_v1.json`](../../11_dataset_builder_pilot/frozen_protocol_v1.json) 的 `protocol_version` 为 `ILiPar-B-C-v1.0`；第 13 轮 [`stream_build.py`](../../13_full_build_final_gate/stream_build.py) 在 run_meta 保存该值，但第 13 轮已完成的逐图 `manifest.jsonl` 没有独立 `protocol_version` 键。只读扫描 1,500 行得到含字段 0 行、manifest SHA-256 `13d3bf54c4b2e8b5f785306135f07db5184bf7848f1c3a65a0c4d38665179e03`（[`LEGACY_1500_READONLY_CHECK.json`](LEGACY_1500_READONLY_CHECK.json)）。因此旧产物作为**旧 schema 的历史证据**保留，不改写、不重新标记为新 schema。

第 14 轮复制第 13 轮构建器与独立验证器到本目录，按新目录深度调整 `ROOT`。新 [`stream_build.py`](stream_build.py) 第 92–93、211 行将冻结配置中的 `protocol_version` 写进**未来每张图**的 JSONL 项；新 [`independent_verify.py`](independent_verify.py) 第 64–66、95 行从冻结配置独立核对，缺失或错误即失败。未改 27×9 像素、9×9×3 排布、DLC/掩码、标签、边界、目标数量。新 [`test_readiness.py`](test_readiness.py) 的 `test_per_image_protocol_version_required` 验证匹配通过、缺失和错误版本拒收；17 项单元测试全通过，见 [`unit_test_results.json`](unit_test_results.json)。

没有授权新 PNG，因此**新版本字段尚无真实生成 manifest 的端到端样本**；旧 1,500 张不能由新 schema 验证器直接接受，应该继续使用第 13 轮验证器解读。`check_legacy_1500.py` 只读重跑第 13 轮验证器，仍逐图通过 1,500/1,500、15 格各 100，并保存独立的 [`LEGACY_1500_READONLY_CHECK.json`](LEGACY_1500_READONLY_CHECK.json)，其 SHA-256 为 `7a6c9ff7b0166de09ec7bba690f105953896388b22780e33d856cd786d0349bf`。这项新记录没有覆盖旧 manifest、旧验证 JSON 或完成标记。
