# ILiPar 轮次索引

## CURRENT PROJECT STATUS

- Latest completed work: Round 21 formal training readiness and bounded real-data engineering validation, `../21_formal_training_readiness/`.
- Formal dataset: 509,835 RGB 9x9 PNGs, `ILiPar-B-C-v1.0`, at `../data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/`; source build archived in `../16_full_build_execution/`.
- Earlier Round 19/20 evidence remains archived. Round 21 added 12 passing CPU tests, cross-process synthetic CUDA resume, frozen Train/Val identity and loaders, 11 bounded official-model real-data gradient checks and 33 batch-size resource checks. Official optimizer steps and Test pixel reads remained zero. Formal full-epoch training remains NOT AUTHORIZED / NOT EXECUTED.
- Next decision: independently approve a specific formal research protocol, budget and authorized training implementation before any official epoch.

## ROUND 20 INDEX ENTRY

| Round and directory | Purpose and main work | Main deliverables | Status and Git | Transition |
| --- | --- | --- | --- | --- |
| 20 Training protocol hardening, `../20_training_protocol_hardening/` | Audit Round 18/19 gaps; propose shared 11-model settings; add guarded synthetic engine, strict CUDA process launcher, metrics and checkpoint resume checks | `ROUND20_EXISTING_PIPELINE_GAP_AUDIT.md`, `ROUND20_FORMAL_TRAINING_PROTOCOL_PROPOSAL.md`, `ROUND20_FINAL_GO_NO_GO.md`, `reports/round20_summary.json` | Source-stage commit `9ba3ffb152b54e9bb6f31f66d70170befc60fb8b` on `audit/20-training-protocol-hardening`; result-stage SHA is the final remote branch tip. Engineering checks passed; formal training unapproved | Independent protocol review and explicit training authorization |
| 21 Formal training readiness, `../21_formal_training_readiness/` | Verify new-process synthetic CUDA resume, frozen Train/Val loaders, 11 real-data official-model gradient chains without optimizer, and 8/16/32 resource feasibility | `ROUND21_CUDA_SYNTHETIC_RESUME_REPORT.md`, `ROUND21_OFFICIAL_MODEL_PREFLIGHT_REPORT.md`, `ROUND21_GPU_RESOURCE_AND_THROUGHPUT_REPORT.md`, `ROUND21_FINAL_GO_NO_GO.md`, `reports/r21_summary.json` | Source-stage commit `7da6add2f5b070f92019c7682e3ba40abed2f11b` on `audit/21-formal-training-readiness`; result-stage SHA is the final remote branch tip. Engineering conditional GO; training unapproved | Final research-protocol decision and separate formal training authorization |

## HISTORICAL PROJECT STATUS (ROUND 16 SNAPSHOT)

- 最新完成阶段：第 16 轮，正式全量数据构建成果归档。
- 正式数据集：509,835 张 9×9×3 PNG；协议 `ILiPar-B-C-v1.0`。构建器验证和单独只读独立复核均通过，见 `../16_full_build_execution/ROUND16_SUMMARY.md`。
- 数据集实际位置：`../data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/`；其中大型 PNG 与 `manifest.jsonl` 保持 Git 排除。
- 第 16 轮小型证据归档：`../16_full_build_execution/`。
- 尚未在新数据集上训练模型；当前工作重点转向数据集复核、模型复现、基线实验与消融实验，均需后续单独授权和记录。

下表按本地实际目录和 Git 历史编制。第 13 轮**实际位于项目根目录** `13_full_build_final_gate/`，并非 `data/13_full_build_final_gate/`；第 14、15 轮实际位于 `data/`。本轮没有移动这些目录。SHA 是该轮归档提交的完整 ID；第 01–04 轮同在历史基准提交中。

| 轮次与名称 | 实际目录 | 目的与核心工作 | 主要交付文件 | 状态、分支与归档 SHA | 衔接 |
| --- | --- | --- | --- | --- | --- |
| 01 历史源码审计 | `01_legacy_audit/` | 清点两棵代码树、模型映射、差异与复现风险 | `LEGACY_INVENTORY.md`、`MODEL_MAPPING.md`、`CODE_DIFF_REPORT.md` | 已归档；`main` 历史基准 `001d82aeaf7bbadb262b3d078f8961ccb443f44d` | → 02 环境方案 |
| 02 复现启动方案 | `02_reproduction_plan/` | 检查环境和原始 DWPar 单批次恢复路径 | `ENVIRONMENT_STATUS.md`、`REPRODUCTION_START_PLAN.md` | 已归档；`main` 历史基准 `001d82aeaf7bbadb262b3d078f8961ccb443f44d` | → 03 冒烟测试 |
| 03 DWPar 冒烟 | `03_dwpar_smoke/` | 验证环境、原始权重严格加载和单批次推理 | `ENVIRONMENT_VALIDATION.md`、`DWPAR_SMOKE_TEST_REPORT.md` | 已归档；`main` 历史基准 `001d82aeaf7bbadb262b3d078f8961ccb443f44d` | → 04 数据划分审计 |
| 04 数据划分审计 | `04_data_split_audit/` | 核查历史图像生成、划分、重复与泄漏风险 | `DATA_SPLIT_AUDIT.md`、`DATA_PROVENANCE_MAP.md` | 已归档；`main` 历史基准 `001d82aeaf7bbadb262b3d078f8961ccb443f44d` | → 05 深度溯源 |
| 05 运行兼容与来源审计 | `05_provenance_readiness/` | 改进模型冒烟、融合检查与来源混淆分析 | `IMPROVED_MODEL_SMOKE_REPORT.md`、`SOURCE_CLASS_CONFOUNDING_AUDIT.md` | 已归档；`audit/05-provenance-readiness` `55f70d5dc00104f51e88aaa3a383bcdf71a866b0` | → 06 定向验证 |
| 06 融合与正常来源定向验证 | `06_targeted_validation/` | 诊断 ST 融合数值和跨来源正常误报 | `FUSION_NUMERICAL_DIAGNOSIS.md`、`SOURCE_NORMAL_STRESS_TEST.md` | 已归档；`audit/06-targeted-validation` `933c5db5faee9d3725a1eb00e235bcbe59dab38f` | → 07 窗口溯源 |
| 07 窗口溯源验证 | `07_window_provenance_validation/` | 流式恢复原始窗口、标签与逐图预测关系 | `PROVENANCE_EXECUTION_REPORT.md`、`SOURCE_LABEL_VALIDATION.md` | 已归档；`audit/07-window-provenance` `499c2fec0fb2b818d488e5a63f7a53275cdf90f` | → 08 共同尾段 |
| 08 共同正常尾段 | `08_shared_tail_investigation/` | 核验四攻击源共享原始尾段和跨来源像素编码 | `SHARED_TAIL_IDENTITY_REPORT.md`、`CROSS_SOURCE_PIXEL_ENCODING_REPORT.md` | 已归档；`audit/08-shared-tail-investigation` `a59c92293898a063b5b6e81beb5164ca2c24ec87` | → 09 协议可行性 |
| 09 新协议可行性 | `09_protocol_feasibility/` | 建立原始流分组、标签规则和划分候选数量 | `SPLIT_FEASIBILITY_MATRIX.md`、`PREPROCESSING_CONTRACT.md` | 已归档；`audit/09-protocol-feasibility` `6f17bfe835514ad7393f96e3083eaa4f1c796eda` | → 10 冻结预检 |
| 10 协议冻结预检 | `10_protocol_freeze_preflight/` | 完整重复范围、标签清洗与时间隔离校准 | `FULL_DUPLICATE_SCOPE_AUDIT.md`、`PROPOSED_FROZEN_PROTOCOL.md` | 已归档；`audit/10-protocol-freeze-preflight` `189357623335e5dd786f7f1e0efbef7c25e8121d` | → 11 构建器试运行 |
| 11 数据构建器试运行 | `11_dataset_builder_pilot/` | 冻结 v1.0 配置、像素往返和小规模试构建 | `frozen_protocol_v1.json`、`DATASET_BUILDER_PILOT_REPORT.md` | 已归档；`data/11-dataset-builder-pilot` `7f8d88d0b693fd4310c50847b97e1186ca0d06c7` | → 12 全量准备 |
| 12 全量构建准备 | `12_full_build_readiness/` | 流式构建、独立验证、吞吐与中断测试 | `FULL_BUILD_IMPLEMENTATION.md`、`INTERRUPTION_RECOVERY_TEST.md` | 已归档；`data/12-full-build-readiness` `50778d4685d51e196b73d746d6d154d4dab00a88` | → 13 最终门槛 |
| 13 全量构建最终门槛 | `13_full_build_final_gate/` | 补齐 DLC 与掩码元数据，完成 1,500 图有界核验 | `MANIFEST_PROTOCOL_COMPLIANCE.md`、`BOUNDED_1500_FINAL_GATE.md` | 已归档；`data/13-full-build-final-gate` `22bddfede10cf833984c40fbaf77ce7008302c5e` | → 14 标签复核 |
| 14 原始标签最终审计 | `data/14_full_build_final_audit/` | 核对短 DLC 显式标签、协议版本与 full 中断策略 | `RAW_LABEL_DLC_CROSS_AUDIT.md`、`FINAL_BUILD_AUTHORIZATION_RECOMMENDATION.md` | 已归档；`data/14-full-build-final-audit` `d329c873cc6526ad76e359fe9edca732bd4af053` | → 15 工程完整性 |
| 15 全量构建完整性门槛 | `data/15_full_build_integrity_gate/` | 补齐完整窗口集合、合成 full 集成测试和运行元数据检查 | `FULL_WINDOW_COVERAGE_VERIFICATION.md`、`ROUND15_FINAL_GO_NO_GO.md` | 已归档；`data/15-full-build-integrity-gate` `d8fdb92d03da80c8abf6599b81f264de43104dc9` | → 正式构建及 16 归档 |
| 16 正式构建成果归档 | `16_full_build_execution/` | 归档 509,835 图正式构建的小型证据并更新项目索引 | `ROUND16_SUMMARY.md`、`SHA256SUMS.txt`、`ROUND16_ARCHIVE_AND_SYNC_REPORT.md` | 已归档；`data/16-full-build-execution-archive` `16ed79579e13a3cedbec08dafb2f03626a930bd6`；同步报告另作后续文档提交 | → 后续数据集复核与模型实验 |
| 17 模型源码与训练链路审计 | `17_model_source_training_audit/` | 映射原始/改进/基线模型，核查权重、标签、时序输入与训练阻断项 | `ROUND17_FINAL_SUMMARY.md`、`ROUND17_MODEL_ARCHITECTURE_AUDIT.md`、`ROUND17_BLOCKERS_AND_GO_NO_GO.md`、小型 JSON/CSV | 已归档；`audit/17-model-source-training-chain` 审计成果提交 `bdf40f4b509df29a1991d2b347957294b865be6b`，父提交 `be53856863ae0f0cdb66219dd069bcce8b0551dd`；本索引 SHA 记录另作后续文档提交 | → 后续独立训练入口和科研方案审核 |
| 18 Independent training pipeline | `18_independent_training_pipeline/` | Bind frozen data/labels, 11-model registry, temporal and device adapters, guarded trainer and bounded preflight | `ROUND18_FINAL_SUMMARY.md`, `ROUND18_PRETRAINING_VALIDATION_REPORT.md`, `reports/preflight_results.json` | Archived; `audit/18-independent-training-pipeline` audit commit `670d2e43408adddad63615ad3c2606fe7c05947b`; index update is a subsequent document commit | -> Separate research settings review and training authorization |
| 19 Bounded gradient-chain validation | `19_training_chain_validation/` | Verify actual dataset files, train/val loaders, guards and one CUDA Adam step in each of 11 models | `ROUND19_FINAL_GO_NO_GO.md`, `ROUND19_TRAINING_CHAIN_VALIDATION.md`, small JSON results | Source-stage commit `4b4f5a8c334689e42110bc83cd798bb56173a857`; result-stage commit is the final tip of `audit/19-training-chain-validation` (see Git remote ref); bounded engineering PASS, formal training not authorized | -> Separate formal experiment protocol review |

第 01–12 轮使用原有根目录文件夹。第 13–15 轮脚本涉及相对路径、导入或配置引用；如未来拟迁移，应逐项审查这些依赖并制定迁移方案，本轮不执行物理迁移。正式数据集和历史 `outputs/` 均保留原位。

第16轮索引行记录的是原归档提交；其后的同步报告文档提交使本轮实际父提交为 `be53856863ae0f0cdb66219dd069bcce8b0551dd`，以 `git rev-parse origin/data/16-full-build-execution-archive` 为准。Git 提交对象无法在自身文件中写入自身 SHA，本轮最终完整 SHA 以远端分支引用和执行汇报为准。
