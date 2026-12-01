# 像素边界与逐图回环测试

在生成前运行 `test_dataset_builder.py`：CAN ID `0→0`、`1→0`、`2047→255`；`-1` 与 `2048` 必须抛错；DLC 0/2/5/8 的有效字节和无效槽 mask 均按预期；27×9 元素按行优先成为 RGB 9×9×3；Pillow 写 PNG 后读回与预期 243 字节完全相同。10 项单元测试全部通过，具体函数为 `dataset_builder.py:parse_record/image_bytes` 与 `test_dataset_builder.py:BuilderTests`。上述是固定量化公式 `floor(255×ID/2047)` 的边界行为，不将 ID=1 人为抬高到像素 1。

生成后运行 `verify_pilot.py`：独立重读五份原始 CSV 的所选 27 行，重新解析十进制/十六进制 CAN ID、有效 DLC 数据字节和掩码，逐图重算 243 个预期 RGB 字节，再比对 PNG 重读字节、PNG 文件 SHA 与 manifest 里的像素 SHA。`pixel_roundtrip_results.json` 记录 **189/189 张、45,927 个像素通道字节全部精确一致**，其中 **42 张含短 DLC**。例：`test/normal/normal_29807.png` 对应正常源原始物理行 804,763–804,789，文件 SHA-256 `600613ed0339986dd0c3ea497f4494ec0ad16d4f99bd27d90e947c706e4ddd73`；完整相对路径及身份见 `pixel_roundtrip_results.json:first_example`。每张图的独立 PNG SHA 和像素 SHA 在 Git 排除的 `outputs/v1_pilot/manifest.jsonl`。

测试使用 Python 3.11.9、Pillow 13.0.0；没有将 Label、时间戳、DLC、来源或 mask 写入像素。新图**不要求**与历史分位归一化 PNG 逐像素相同。
