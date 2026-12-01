# 第 11 轮小规模构建器试运行结果

Git 基准 `189357623335e5dd786f7f1e0efbef7c25e8121d`；本地分支 `data/11-dataset-builder-pilot`。按 `DATASET_BUILDER_DESIGN.md` 所列顺序执行，**先运行 10 项单元测试全部通过**，再冻结 `pilot_selection.json`，最后只生成 189 张新 PNG。首次单元测试曾发现配置生成器漏写 `sources`；在任何 PNG 生成前修正并重跑 10/10 通过。没有修改历史文件、拟合 scaler、训练或计算模型精度。

| 产物 | 结果 |
| --- | --- |
| 配置 SHA-256 | `c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6` |
| 冻结抽样清单 SHA-256 | `31b76c9dcb43e9350e5e73b9d2748678fdde1564ad91d261865e6e5a107c6fb5` |
| 试运行 manifest SHA-256 | `91a8e21aa0400bd9040c3776ff9b1bedb4096a06c77b9cdc35a0e24233f0446c` |
| PNG | **189 张**；每 split×攻击类 12，Normal 每 split 15（五源各 3），最大格 15<100 |
| PNG 总大小 | 47,298 B；manifest 342,864 B；总输出 390,162 B |
| 合法短 DLC 图 | **42 张**，均通过解析与独立核验 |
| 像素 / 身份 / split 核验 | **189/189 全部通过**，见两个测试报告与 JSON |

五份原始 CSV 的完整 SHA 全部与冻结配置一致，详见 `pilot_results.json:input_sha256`；构建器在写 PNG 前完成此核对。试运行产物路径为 Git 排除的 `11_dataset_builder_pilot/outputs/v1_pilot/`，其中 `manifest.jsonl` 逐图记录原始 27 行、时间、来源、split、类别、DLC 掩码及 PNG/像素 SHA。小型摘要 `pilot_results.json`、`pixel_roundtrip_results.json`、`split_label_integrity_results.json` 与冻结抽样清单留在本目录供审核。**这只是 189 张试运行，不是完整新数据集，也不代表模型准确率复现。**

当前唯一待定：正式全量写盘构建器、C 共享尾段单组压力集及全量生成授权。见 `FULL_BUILD_RESOURCE_ESTIMATE.md`；本轮停止于试运行结果审核。
