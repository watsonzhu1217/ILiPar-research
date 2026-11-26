# 独立流式构建器设计与执行边界

`dataset_builder.py` 不导入历史预处理脚本。`make_protocol_config.py` 生成冻结配置；`test_dataset_builder.py` 先运行 10 项单元测试；`dataset_builder.py plan` 仅读第 07 轮五份窗口 TSV，按配置重算**全部来源×split×类别**计数并与配置预期相等后，等距挑选 189 个候选，固定清单及哈希。`dataset_builder.py build` 随后顺序流式重读五份原始 CSV，计算完整 SHA，只缓存所选 189×27 条报文；**全部五源哈希通过之后**才写新 PNG 与 manifest。`verify_pilot.py` 再独立读取所选原始行、重算像素和 split/标签，逐 PNG 比较字节及哈希。所有历史输入只读，输出仅进 Git 排除的 `outputs/v1_pilot/`。

原始模式：攻击源 `[timestamp,hex CAN_ID,DLC,恰好 DLC 个十六进制字节,显式 R/T]`；独立正常源 `[行索引,timestamp,十进制 CAN_ID,DLC,8 固定字节槽]`，其第 1 物理行伪表头拒收，DLC 外空/零槽无效。`parse_record()` 对 ID、DLC、字节范围逐条拒收，保留八位 mask。`image_bytes()` 检查 27 条×9 字节，再以 Pillow RGB `(9,9)` 写 PNG；重开图像核对精确像素。`decision()` 在来源内可用前段限制、伪表头拒收、贴边后边界和两侧 100 窗/7 秒上确定 split；尾段返回 `tail_excluded`。`pilot_selection.json` 在 build 前产生，包含原始行号、来源、类别和窗口身份；模型预测从未进入选择。

试运行构建器**只为小样本**：虽然输入扫描流式，内存中保留所选窗口。正式全量构建必须另行实现按完整窗口顺序写入的真正流式输出、检查点/失败回滚与磁盘空间门槛，并在每个文件生成完成后核对总数和哈希；不能把本轮脚本直接改参数变成 50 万图全量生成。当前配置只含 B；C 共同尾段压力测试需独立 canonical 组实现与审批。

可复现命令依次为：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\11_dataset_builder_pilot\make_protocol_config.py'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\11_dataset_builder_pilot\test_dataset_builder.py'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\11_dataset_builder_pilot\dataset_builder.py' plan
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\11_dataset_builder_pilot\dataset_builder.py' build
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\11_dataset_builder_pilot\verify_pilot.py'
```

上述生成命令会拒绝覆盖已有配置、清单、结果或试运行目录；复查已有产物应直接读取 `pilot_results.json` 与两个验证 JSON，不重复执行生成命令。
