# 独立元数据与逐图核验

## 方法

执行 `.\\.venv-ilipar-dw\\Scripts\\python.exe 13_full_build_final_gate/independent_verify.py finalgate_1500_20261126`。验证器 [`independent_verify.py`](independent_verify.py) 不调用构建器的 `parse()` 或 `builder_split()`；分别在 `independent_record()`、`independent_split()` 从原始 CSV 和冻结配置重算字段、类别及 split。`verify_run()` 对每张 PNG 重算原始行 27×9 字节、像素 SHA，重读图片做逐像素比较，并校验文件 SHA、时间戳、来源和窗口身份；输入 SHA、TSV SHA 在验证前再次检查。结果汇总于 [`final_gate_results.json`](final_gate_results.json) 的 `verified`。

## 实测

| 项目 | 数值 | 证据 |
| --- | ---: | --- |
| 逐图验证 | 1,500/1,500 | `final_gate_results.json:verified.verified_images` |
| 每个 split×类别 | 100，共 15 格 | `final_gate_results.json:verified.counts` |
| 有短 DLC 的图 | 369 | `final_gate_results.json:verified.short_DLC_images` |
| DLC=2/5/8 报文 | 265 / 161 / 40,074 | `final_gate_results.json:DLC_record_counts` |
| 有效/无效字节槽 | 321,927 / 2,073 | `final_gate_results.json:byte_mask_counts` |
| 有效零/填充零 | 146,199 / 2,073 | 同上 |

`DLC_values` 长度为 27，每项 `valid_byte_masks` 长度为 8；合计 324,000 个字节槽。有效零与无效填充零在像素中都可能为 0，只有 DLC/掩码元数据可以区分（[`test_readiness.py`](test_readiness.py) 的 `test_valid_zero_distinguished_from_padding_zero`）。

[`test_readiness.py`](test_readiness.py) 共 16 项通过、0 失败、0 错误；`test_independent_metadata_recomputation` 人为破坏一个掩码后验证器拒收。`test_equal_total_wrong_cells_rejected` 将一格移出 1 张、另一格移入 1 张，总数仍为 1,500，独立配额检查仍拒收；`test_recovery_refuses_wrong_cell_quotas` 确认恢复路径保持 `INCOMPLETE`。真实数据核验是独立代码路径，但使用同一份冻结配置及原始 CSV，不能视作不同采集来源的独立证据。
