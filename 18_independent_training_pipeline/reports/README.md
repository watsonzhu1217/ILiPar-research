# 第18轮小型验证记录

本目录仅保存训练前有限范围验证的 JSON 与测试记录；不保存正式 PNG、manifest 或权重。`preflight_results.json` 由 `scripts/run_preflight.py` 生成，只读取第17轮固定的 train/val 十张样本，test 仅检查目录和已存在的构建元数据。`unit_test_results.json` 由 `scripts/run_unit_tests.py` 记录实际运行的测试数、失败、错误和跳过数。
