# 运行元数据与输出卷

[`independent_verify.py`](independent_verify.py) 的 `verify_run()` 现核对 `run_meta.protocol_version == frozen_config.protocol_version`；缺失、错误均拒绝。原有配置 SHA、逐图版本、mode、target_images、每格配额检查保留。合成测试对正确运行元数据通过，对缺失版本、错误版本和错误配置 SHA 均实际调用验证器并拒绝（[`test_full_integration.py`](test_full_integration.py)、[`unit_test_results.json`](unit_test_results.json)）。

只读查询显示根目录、`data/` 和本轮目录均在 `C:\`，这些已存在祖先均非 reparse point；本轮 `outputs/` 尚不存在，最近已存在父目录是本轮目录。当前实际输出卷与 `ROOT` 同卷，原有 `shutil.disk_usage(ROOT)` 检查在此环境针对正确卷。新 [`stream_build.py`](stream_build.py) 预检记录目标相对路径、最近已存在父目录、两侧卷、空闲字节、最低要求及通过状态；若将来 `outputs/` 变成异卷联接，改按解析后的输出卷查询。full 最低要求仍为 `6*1024**3` B。只读现场记录在 [`round15_summary.json`](round15_summary.json)，没有创建真实运行目录。正式执行时仍应再次检查实际卷和空闲空间。
