# 06 跨来源正常窗口小规模诊断

**性质：探索性来源迁移诊断，非正式独立测试或论文准确率复现。** 基准 commit `55f70d5dc00104f51e88aaa3a383bcdf71a866b0`，本地分支 `audit/06-targeted-validation`。`LiPar-main/DataProcessing/img_generator_seq.py:40-63` 按窗口内有无 `T` 将四个攻击源的图分入攻击目录或 `0_i`；第 04 轮只读审计确认现有 `0_test/0_1..0_4` 数量（`04_data_split_audit/DATA_SPLIT_AUDIT.md:41-49`）。本轮**按目录来源标签将五组全视为正常**；历史 PNG 与源行逐像素对应仍未验证。

## 采样在推理前冻结

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\06_targeted_validation\build_sample_manifest.py'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\06_targeted_validation\source_normal_probe.py'
```

第一条命令仅枚举五个目录的文件名，不读取图像内容：将已有数字 `.png` 文件名升序排列，对每组 `N` 个文件取 0 基位置 `floor(i×(N−1)/99)`，`i=0..99`，首尾均入选（`build_sample_manifest.py:22-65`）。无随机种子，也没有按模型预测挑选。清单在第二条命令前写成 `sample_manifest.json`；SHA-256 为 `b8fd203c110bf54040d68975dccf519a2d095802e2f79eaf068cbf4d9424c6fc`，内含全部 500 条相对路径。`source_normal_probe.py:69-93` 要求清单为五组各 100 张、路径互异，并要求 Git commit 与冻结时相同。

| 组及实际目录（前缀 `LiPar-main/DataProcessing/data_sequential_img/`） | 可用数字 PNG | 编号范围 | 选取 |
| --- | ---: | --- | ---: |
| 主正常 `test/0` | 3,662 | 32963–36624 | 100 |
| DoS 源正常 `0_test/0_1` | 9,556 | 86007–95562 | 100 |
| Fuzzy 源正常 `0_test/0_2` | 9,441 | 84971–94411 | 100 |
| Gear 源正常 `0_test/0_3` | 9,447 | 85024–94470 | 100 |
| RPM 源正常 `0_test/0_4` | 9,453 | 85085–94537 | 100 |

以上为 `sample_manifest.json:groups[]` 的实际文件名枚举结果。两个模型用**同一清单**。推理环境 Python 3.11.9、torch 2.7.1+cu128、torchvision 0.22.1+cu128、RTX 5060 Laptop GPU、`cuda:0`（`source_normal_results.json`）。输入为原预测脚本的 `ToTensor` + RGB 通道 `(x−0.5)/0.5`，9×9 图；模型 `eval()`、**未融合**、每批最多 25 张，无训练、无阈值或参数调整（`source_normal_probe.py:92-116`）。`ParDW_100` 权重 SHA `8895eafa7cb916bf4ab59bcf6764892cba5a76cd8a12882483618ef520861b16`，`ParST_100` SHA `d5be4d1f3802156dfee7de051b0363974230ff977d09f46d9f44c59475acd970`，与第 05 轮相同；加载 `weights_only=True, strict=True`（`:17-29,50-67,109-116`；原预测变换 `LiPar-main/new/DW_new/DWpredict_new.py:22-23`、`LiPar-main/new/ST_new/STprediction_new.py:28-29`）。

## 结果：每行真实标签均按 Normal（0）计

五元组为预测类别 `[Normal, DoS, Fuzzy, Gear, RPM]` 的样本数；这就是每来源一行的混淆情况。括号为误报为任一攻击类的比例。全量逐组计数见 `source_normal_results.json:models[].groups[]`，统计代码 `source_normal_probe.py:117-137`。

| 来源 | `ParDW_100` 五类预测计数（误报） | `ParST_100` 五类预测计数（误报） |
| --- | --- | --- |
| 主正常 `test/0` | `[100,0,0,0,0]`（0%） | `[100,0,0,0,0]`（0%） |
| DoS 源 `0_test/0_1` | `[23,34,3,15,25]`（77%） | `[5,60,5,14,16]`（95%） |
| Fuzzy 源 `0_test/0_2` | `[17,0,62,4,17]`（83%） | `[7,0,87,3,3]`（93%） |
| Gear 源 `0_test/0_3` | `[10,12,13,49,16]`（90%） | `[4,10,7,65,14]`（96%） |
| RPM 源 `0_test/0_4` | `[15,3,37,10,35]`（85%） | `[9,3,33,12,43]`（91%） |

正常预测比例为误报的补数：DW 主/DoS/Fuzzy/Gear/RPM = 100%/23%/17%/10%/15%；ST = 100%/5%/7%/4%/9%。按 Wilson 二项式公式计算的**名义**95%区间（`source_normal_probe.py:41-48`；JSON `attack_false_positive_wilson_95`）如下：

| 来源 | DW 误报名义 95% 区间 | ST 误报名义 95% 区间 |
| --- | --- | --- |
| 主正常 | 0–3.7% | 0–3.7% |
| DoS 源 | 67.8–84.2% | 88.8–97.8% |
| Fuzzy 源 | 74.5–89.1% | 86.3–96.6% |
| Gear 源 | 82.6–94.5% | 90.2–98.4% |
| RPM 源 | 76.7–90.7% | 83.8–95.2% |

**解释边界：**这 100 张是确定性等距抽样，同源窗口可能有时间相关性，Wilson 区间只作为在独立伯努利假设下的描述性参考，**不能当成全来源误报率的设计有效置信区间**。结果实际证实两模型在所选主正常与四组来源内正常图上的预测差别很大；这加强了来源迁移风险的调查优先级，但**不能单凭差异证明模型使用了来源指纹**，也不能排除标签/图像历史来源未完全还原、采集环境差异或攻击上下文影响。未运行正式性能评估，未挑选新阈值或替换权重。

## Unresolved Questions

- `0_i` 各张图的原始报文和时间戳映射、窗口邻近攻击事件的距离尚待流式 manifest 验证（`05_provenance_readiness/WINDOW_PROVENANCE_FEASIBILITY.md`）。
- 采集场景、会话和背景正常分布是否可匹配，目前缺元数据；因此不能因主正常组 100/100 就断言模型对正常报文具有跨来源稳健性。
