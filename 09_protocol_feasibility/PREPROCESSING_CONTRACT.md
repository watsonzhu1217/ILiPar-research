# 统一预处理契约（设计稿，未执行）

1. **固定输入与身份。** 以原始 CSV 的 SHA-256、来源、物理行号建原始记录键；四份共享尾段先映射到唯一 `(shared-tail-08, relative_row)`，四个前段与独立正常流使用各自组键。保留原时间戳、DLC、原标签、填充掩码及伪表头异常（`DATA_UNIVERSE_AND_GROUPS.md`；`LABEL_QUALITY_RULES.md`）。
2. **先清洗与分组，后划分。** 清洗规则预注册；先确定原始/清洗记录组及其 train/val/test/embargo 归属，任何相同 canonical raw-stream 组不能跨集合。27 行窗口不得跨集合或隔离带；跨边界、缺失标签、不完整窗口均单列。历史 `img_generator_seq.py:40-63` 的 27×9→9×9×3 表示保持，但历史窗口边界可能须因新划分重新编号。
3. **只在训练记录拟合统一转换器。** 使用一个版本锁定的 `QuantileTransformer` 或经过独立论证的替代器，仅对训练集九个数值特征 `fit`；val/test/stress 只 `transform`。不能重复历史 `img_generator_seq.py:15-23` 的逐完整来源 `fit_transform()`，那会让 val/test 参与来源内分位统计。是否采用 `QuantileTransformer` 以及 `n_quantiles` 等超参数，在正式生成前冻结，不按测试精度选择。
4. **确定性图像与映射。** 对转换后九特征定义 `[0,1]`、乘 255、整数截断/溢出、数组行优先顺序、RGB 通道与 PNG 编码的确切规范；27×9 元素重排为 9×9×3。每张图的 manifest 必含源文件哈希、原始行区间、时间区间、canonical 组/相对行、27 个记录 ID、T/R 计数、标签与可信度、split、scaler ID、PNG SHA。历史编码参考 `img_generator_seq.py:15-23,40-63`，但不复用旧图像证明新协议。
5. **审计与版本。** 保存 scaler 参数/状态、sklearn/numpy/Python 版本、训练记录索引与 SHA、随机种子（即使方案不用随机切分也记录）、命令、Git commit、数据版本、异常报告。旧 CSV、PNG、权重原位保留；新数据只写独立版本目录。共享尾段若用于压力测试，只保留一个 canonical 观察组，或显式保持四副本配对且仅在同一集合，不能伪作四个独立样本。

这是实施规范，**本轮未拟合 scaler、未清洗或写入数据、未生成 PNG**。最终数值超参数、异常剔除阈值和时间隔离长度需要先审核冻结。

## Unresolved Questions

- 历史 scaler 及精确依赖版本缺失，无法保证新图与旧 PNG 逐像素相同（`07_window_provenance_validation/SOURCE_LABEL_VALIDATION.md`）。
