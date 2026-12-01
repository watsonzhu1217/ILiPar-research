# 第 13 轮 manifest 与冻结协议 v1.0 一致性

## 结论

本轮在独立目录复制并修正第 12 轮工具；历史源码、旧 PNG、CSV、权重和第 12 轮输出均未改写。基准为 `data/12-full-build-readiness` 的 `50778d4685d51e196b73d746d6d154d4dab00a88`。冻结配置 [`11_dataset_builder_pilot/frozen_protocol_v1.json`](../11_dataset_builder_pilot/frozen_protocol_v1.json) 的 SHA-256 仍为 `c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6`，见 [`final_gate_results.json`](final_gate_results.json) 的 `protocol_config_sha256`。

[`stream_build.py`](stream_build.py) 的 `parse()` 保持 CAN ID/2047、有效 Data/255 后执行 `floor(255*x)` 的既有像素规则（约第 71–91 行）；第 209–221 行的逐图 JSONL 增加 `raw_physical_rows`、27 项 `DLC_values`、27×8 的 `valid_byte_masks`、`T_count`、`R_count`。掩码 1 只表示 DLC 内有效字节，0 表示 DLC 外填充，真实值为零的有效字节仍标 1。27×9 像素仍按顺序转 9×9×3 RGB，标签、时间戳、DLC 和掩码没有进入像素（同文件 `pixels=b''.join(...)` 与 `atomic_png()`）。原始行号区间、原始路径及 SHA、窗口序号、来源、类别和 split 仍逐图保存。

[`independent_verify.py`](independent_verify.py) 的 `independent_record()`（第 33–50 行）直接解析原始 CSV，自行生成 DLC 和掩码；`verify_metadata()`（第 52–62 行）逐项比较 27 条记录的行号、DLC、掩码及 R/T 计数，没有复用构建器产生的掩码。`verify_run()` 还核对来源路径和 SHA、时间戳、PNG 路径身份、原始输入 SHA、窗口 TSV SHA、类别、切分、像素、PNG 哈希与各格数量（第 67–148 行）。

## 可复核结果

- [`final_gate_results.json`](final_gate_results.json) 与排除 Git 的 [`outputs/finalgate_1500_20261126/manifest.jsonl`](outputs/finalgate_1500_20261126/manifest.jsonl)：1,500 个唯一窗口，40,500 条原始报文，R=27,981、T=12,519；DLC/掩码 1,500 张均通过独立核验。
- 清单 SHA-256：`13d3bf54c4b2e8b5f785306135f07db5184bf7848f1c3a65a0c4d38665179e03`。原始 CSV 和第 07 轮窗口 TSV 的五份 SHA 记录在结果 JSON 的 `input_sha256`、`window_tsv_sha256`。
- [`test_readiness.py`](test_readiness.py) 的 16 项测试包括 DLC 0/2/5/8、真实零与填充零、异常掩码拒收及恢复时逐格配额拒收；结果见 [`unit_test_results.json`](unit_test_results.json)。真实 1,500 图仅出现 DLC 2/5/8，DLC 0 的实际流覆盖尚未证实。

本轮没有修改冻结协议参数，也没有生成正式数据集。
