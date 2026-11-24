# 07 逐图片预测复核

第 06 轮冻结清单 `06_targeted_validation/sample_manifest.json`（SHA-256 `b8fd203c110bf54040d68975dccf519a2d095802e2f79eaf068cbf4d9424c6fc`）提供五组各 100 张图片，顺序和路径均未改。第 07 轮 `per_image_prediction_probe.py:23-49,55-94` 验证清单与第 06 轮 `source_normal_results.json` 中的哈希相同，并将 500 个候选窗口与 `outputs/sample_provenance_map.jsonl` 逐路径连接；只有 `T_count=0,R_count=27` 才进入推理。

运行命令：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\07_window_provenance_validation\per_image_prediction_probe.py'
```

**运行证实**：Python 3.11.9、torch 2.7.1+cu128、torchvision 0.22.1+cu128、RTX 5060 Laptop GPU，模型 `cuda:0`、`eval()`、**未融合**；使用第 06 轮相同 `ToTensor` + 每通道 `Normalize(0.5,0.5)`、每批 25 张、`torch.load(weights_only=True)` 与 `strict=True`。权重 SHA-256：`ParDW_100` 为 `8895eafa7cb916bf4ab59bcf6764892cba5a76cd8a12882483618ef520861b16`，`ParST_100` 为 `d5be4d1f3802156dfee7de051b0363974230ff977d09f46d9f44c59475acd970`；代码 `per_image_prediction_probe.py:78-113` 复用第 06 轮 `source_normal_probe.py:50-67` 的严格加载方法。未训练、未重设阈值/权重。

每张图、每个模型记录一条：图片相对路径、来源组、候选原始/处理后行区间与时间、候选全局窗口号、最近 T 窗口与距离组、真实窗口标签 0、预测类别、五维 logits 与 softmax 概率（`per_image_prediction_probe.py:109-154`）。合计 **1,000 条**写入 Git 排除的 `07_window_provenance_validation/outputs/per_image_predictions.jsonl`，大小 **913,700 B**，SHA-256 `ba1f5328c123a5b8afa6d11b110e79aefaa7e251cb681602820e35148ec38dcf`；简要可跟踪统计在 `per_image_prediction_summary.json`。写文件前逐模型逐组将五类计数与第 06 轮 JSON 直接比较，不相等即抛错停止（`:114-120`）；实际 **10/10 组完全一致**。

| 真实标签均为 Normal 的来源 | DW 预测 `[0,1,2,3,4]` | ST 预测 `[0,1,2,3,4]` | DW/ST 误报 |
| --- | --- | --- | --- |
| 主正常 `test/0` | `[100,0,0,0,0]` | `[100,0,0,0,0]` | 0/100、0/100 |
| DoS 源 `0_test/0_1` | `[23,34,3,15,25]` | `[5,60,5,14,16]` | 77/100、95/100 |
| Fuzzy 源 `0_test/0_2` | `[17,0,62,4,17]` | `[7,0,87,3,3]` | 83/100、93/100 |
| Gear 源 `0_test/0_3` | `[10,12,13,49,16]` | `[4,10,7,65,14]` | 90/100、96/100 |
| RPM 源 `0_test/0_4` | `[15,3,37,10,35]` | `[9,3,33,12,43]` | 85/100、91/100 |

`per_image_prediction_summary.json:models[].groups[].by_distance_bin` 同时按预设 `1 / 2–5 / 6–20 / >20` 统计每模型预测：四个攻击来源只有 `>20` 档每组 100 张，其他三档均 0；独立正常源为“无 T”，100 张。故上述误报率也是本轮 `>20` 档的观测率，**不能计算近/远档之间的差异**。详见 [NORMAL_CONTEXT_ANALYSIS.md](NORMAL_CONTEXT_ANALYSIS.md)。本结果是已冻结的 500 张历史图上的探索性复核，不是全测试集性能、因果检验或逐像素来源证明。

## Unresolved Questions

- 候选窗口与 PNG 像素的精确一一对应尚需恢复旧 QuantileTransformer 的拟合状态和版本；50 张秩一致性检验只提供必要证据。
- 高误报究竟由来源、会话阶段、长程攻击上下文或预处理差异导致，本轮没有可识别的控制变量实验。
