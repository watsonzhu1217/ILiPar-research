# ILiPar 新数据协议 v1.0：试运行冻结说明

配置的 `shared_tail` 字段固定 canonical ID `shared-tail-08`、每源 891,068 条、DoS/Fuzzy/Gear/RPM 的原始起始物理行 `2774704/2947793/3552075/3730635`；同一相对行号是同一原始流观察，B 全部排除。该身份来自 `08_shared_tail_investigation/tail_identity_results.json`，不由 PNG 名称决定。

机器配置为 `frozen_protocol_v1.json`，SHA-256 `c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6`；配置由 `make_protocol_config.py` 从第 08、09、10 轮已审核 JSON 生成。Git 基准提交 `189357623335e5dd786f7f1e0efbef7c25e8121d`。环境记录在配置的 `environment`：Python 3.11.9、Pillow 13.0.0、Windows 10 build 26200；本轮未使用 sklearn。逐来源原始 CSV 相对路径、完整 SHA-256、原始行数、可用完整窗口数、60/80% 原始与攻击片段贴边后的边界号、边界时间戳、预期各集合计数均冻结在 `sources`。构建时五份原始文件逐字节重新计算 SHA 并与配置核对（`dataset_builder.py:build`）。

协议 B 保持原始**物理行 1 起每 27 行一窗**，不因隔离一窗而重锚；独立正常源首个伪表头污染窗整窗拒收。四攻击源原始末字段必须显式 `R/T`；任一不可信标签、非法 ID/DLC/载荷或 DLC 外非空非零值所在窗整窗隔离，不填 R 后继续。四攻击来源共同尾段采用第 08 轮的单一 canonical raw-stream 身份，B **完全排除**；本轮仅从各源间隔前及独立正常源构建。各源初始 60/80% 顺序边界在连续 T 片段内时贴至最近边缘，边界两侧分别至少 100 窗且 7 秒隔离；冻结边界与中点时间见配置 `sources.*`，清洗后五类预期数见 `expected_total_counts`。第 10 轮 `freeze_candidate_results.json` 为依据。**精确 CSV 字节无重复不能证明底层物理流量或会话独立**。

主预处理固定：九特征依次 `[CAN_ID,Data[0],...,Data[7]]`；仅接收 `0≤ID≤2047`、`0≤有效字节≤255` 的整数值，超范围**拒收**。像素 `CAN_ID=floor(255×ID/2047)`，有效 Data 字节因 `floor(255×byte/255)=byte` 保持原值；DLC 外置 0，同时在 manifest 保留 DLC 与八位有效字节掩码。27×9 按原报文顺序行优先重排为 RGB 9×9×3；时间戳、Label、DLC、来源与掩码均不写入像素。当前源的 ID 数值落在 11 位范围，但无 IDE 标志，不能从数值证明真实帧类型（`10_protocol_freeze_preflight/feature_range_results.json`）。QuantileTransformer **仅为后续预注册、只用训练记录拟合**的敏感性对照，本轮未拟合。

每张新图的身份为 `(协议版本、source、原始全局窗口号、原始行区间)`；manifest 还必须保存原始文件 SHA、27 行号、时间、T/R 计数、split、类别、DLC/掩码、PNG 与像素 SHA。旧 CSV/PNG/权重保留原位，新试运行仅写 `11_dataset_builder_pilot/outputs/v1_pilot/`。试运行采样在读取原始图像内容前冻结：每 split×攻击类 12 窗、Normal 从五来源各 3 窗，每格上限 100；Normal/train 显式含正常源窗口 2，以验证合法短 DLC。清单 `pilot_selection.json` SHA-256 `31b76c9dcb43e9350e5e73b9d2748678fdde1564ad91d261865e6e5a107c6fb5`。抽样只按来源、时间顺序、类别和短 DLC 预设规则，不看预测结果。

实施遇协议矛盾、输入 SHA 变化、候选数不守恒、像素不一致或跨隔离/共享尾段样本，**立即停止并报告**；不得根据后续模型表现改协议。本轮小样本通过不授权全量生成或训练。
