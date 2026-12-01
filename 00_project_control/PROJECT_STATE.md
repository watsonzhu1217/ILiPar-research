# PROJECT_STATE

更新：2026-11-28。工作区根目录 `ILiPar`。此文件记录现有证据，不代表论文实验已复现。

## 已完成的四轮工作

| 轮次 | 产物 | 状态与关键结论 |
|---|---|---|
| 01 历史源码审计 | `01_legacy_audit/` 中五份报告 | `CODE_DIFF_REPORT.md` 比对两棵代码树：22 个共有 Python 文件相同，10 个不同，17 个仅在 `LiPar-main`；原始/改进实现映射见 `MODEL_MAPPING.md`，文件数勘误见 `CODE_DIFF_REPORT.md` 末尾。 |
| 02 环境与复现启动方案 | `02_reproduction_plan/ENVIRONMENT_STATUS.md`、`REPRODUCTION_START_PLAN.md` | 制定隔离 Python 环境和原始 DWPar 单批次方案；没有在此轮训练。 |
| 03 环境验证与 DWPar 冒烟 | `03_dwpar_smoke/ENVIRONMENT_VALIDATION.md`、`DWPAR_SMOKE_TEST_REPORT.md` | 独立脚本 `dwpar_smoke_test.py` 使用原始 `LiPar-main/DWParNet/par_DWconv2.py:15` 的 `ParDW`，对现有权重严格加载并完成单批次前向；命令、版本和具体输出记录在两份报告。 |
| 04 DATA_SPLIT_AUDIT | `04_data_split_audit/` 中四份报告和 `data_audit_probe.py` | `img_generator_seq.py:40-63` 为 27 条报文一张图、非重叠窗口；`split_trainset.py:33-47`、`split_testset.py:35-53` 按编号尾段划分；`img_generator_seq.py:18-20` 在划分前对整份 CSV 拟合量化变换。930 张抽样未发现重复，不能外推全量。 |

## 工作树与资产

- `LiPar-main/`：改进实现所在树；原始 `DWParNet`、`STParNet` 与 `new/DW_new`、`new/ST_new` 同时存在（`01_legacy_audit/CODE_DIFF_REPORT.md`）。
- `LiPar-main_new/LiPar-main/`：原始快照候选；内容级差异见同一报告，不能仅凭目录名判定最终版本。
- `LiPar-main/OriginalDataset/`、`LiPar-main/DataProcessing/PreprocessedData/`、`LiPar-main/DataProcessing/data_sequential_img/` 和 `**/weight_res_seq/` 保留原处，计划不纳入 Git；审计证据见 `04_data_split_audit/DATA_PROVENANCE_MAP.md`。
- `.python311/` 与 `.venv-ilipar-dw/` 是本机环境，不纳入 Git；环境版本见 `03_dwpar_smoke/ENVIRONMENT_VALIDATION.md`。

## 当前版本管理状态

2026-11-24 已通过 `winget install --id Git.Git -e --source winget` 安装 Git for Windows 2.56.1；程序为 `C:\Program Files\Git\cmd\git.exe`，`git --version` 与 `where.exe git` 在加入该路径的当前 PowerShell 进程中均返回正常。安装前及初始化前均未发现工作区原有 `.git`；仓库仅在根目录初始化，分支为 `main`。提交者姓名 `watson.Zhu`、邮箱 `2364624546@qq.com` 由用户提供，**仅配置在此仓库**，未改全局配置。根目录 `.gitignore` 排除环境、数据、权重和历史投稿资料；`.gitattributes` 禁用换行转换。

首次基准提交：`001d82aeaf7bbadb262b3d078f8961ccb443f44d`，提交说明 `Record historical ILiPar code baseline`；本地注释标签 `historical-baseline-2026-11-24` 解引用到该 SHA（`git rev-list -n 1 historical-baseline-2026-11-24`）。`git ls-tree -r -l` 证实提交 109 个文件、Blob 字节合计 540,737、最大单文件 28,518 字节；无被排除的数据/环境/权重/安装包/压缩包，也没有 remote。完整基准暂存路径及大小保存在本地忽略文件 `GIT_STAGED_FILES.tsv`；详细核验见 `GIT_INITIALIZATION_REPORT.md`。本段和报告属于基准提交之后的文档记录，另作一次文档提交；基准标签不移动。

## 未解决问题与下一步

1. **DATA_SPLIT_AUDIT 后续仍为 P0。** 四个攻击源的图像文件名尚未精确映射到原始全局窗口/时间戳；现有 PNG 未逐张验证来源；跨集全量像素去重未做（`04_data_split_audit/DATA_SPLIT_AUDIT.md` 的 Unresolved Questions）。用户尚未确认大规模扫描、重建数据集或重新训练。
2. 正常原始 CSV 第一行像表头，处理代码却使用 `header=None`；现存处理后 CSV 将它作为一条记录（`LiPar-main/DataProcessing/data_process_normal.py:8`; `04_data_split_audit/DATA_SPLIT_AUDIT.md`）。
3. STPar 与 ISTPar 的区别包含 LSTM→GRU **和**空间模块变化，不能视为严格的单变量对照（`01_legacy_audit/MODEL_MAPPING.md`）。
4. Git 基准已建立。以后每个正式实验应在 `EXPERIMENT_REGISTRY.md` 记录对应 Git commit、数据版本、配置、种子、命令及结果路径；不把数据或权重加入 Git。当前无 remote，不推送。
5. 数据工作下一步建议先做只读窗口级来源与时间清单，再确认是否按 `04_data_split_audit/LEAKAGE_SAFE_SPLIT_PLAN.md` 重建隔离划分。当前不运行训练。

本轮另生成 `00_project_control/source_snapshot_2026-11-24.zip`，56 份源码/README 加 1 份 SHA-256 清单，ZIP 92,735 字节，SHA-256 为 `31e7c5883451327f9fb3e3cc8542d25847faa3fb65472caae43a822329d11b3c`。源码逐字节与 ZIP 条目比对一致；清单见 `SOURCE_SNAPSHOT_MANIFEST.md`。ZIP 本身不纳入 Git。

## 2026-11-28: Round 16 formal build archive

The frozen ILiPar-B-C-v1.0 full build produced 509,835 PNG images at `data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/`. The builder's independent verification and a separate read-only recheck both passed: all 509,835 expected windows matched manifest records, with zero missing, duplicate, extra, replacement or order errors. `COMPLETE.json` exists; `INCOMPLETE` and `failure.json` do not. The source execution report and small verification artifacts are copied byte-for-byte into `16_full_build_execution/`; the PNG files and manifest remain only in the Git-ignored output directory. The unchanged protocol configuration is `11_dataset_builder_pilot/frozen_protocol_v1.json`.

Round 16 adds `00_project_control/ROUND_INDEX.md` as the authoritative directory and commit index. The earlier audit conclusions above remain historical records; statements above about no remote and unperformed data scans describe the 2026-11-24 state and are superseded by later rounds. The archive branch is `data/16-full-build-execution-archive`; its exact commit and remote sync are recorded in `16_full_build_execution/ROUND16_ARCHIVE_AND_SYNC_REPORT.md`. No model training on the new dataset, baseline accuracy run, ablation or paper modification has begun. The next research stage is dataset review followed by separately authorized model reproduction, baseline and ablation experiments.

## 2026-11-28: Round 17 model source and training-chain audit

Round 17 is located at `17_model_source_training_audit/` on `audit/17-model-source-training-chain`, based on Round 16 remote commit `be53856863ae0f0cdb66219dd069bcce8b0551dd`. Its independent source/AST, parameter, strict `weights_only=True` checkpoint, bounded dummy-forward, class mapping and temporal-order checks identify P0 blockers in the historical training scripts: tuple output used as a Tensor loss input, legacy cwd data paths, new alphabetical class indexing, CHW temporal reshape, ST hidden-state device mismatch, and historical width/save mismatches. The detailed evidence and research limits are in `ROUND17_FINAL_SUMMARY.md`, `ROUND17_TRAINING_PIPELINE_AUDIT.md` and `audit_findings.json`. Existing historical training scripts are **NO-GO** for direct formal training on the frozen v1.0 dataset. No model training, new checkpoint, model-source edit or formal-data edit was performed. Next stage is review of an independent, reproducible training-entry design and explicit class/temporal semantics before requesting any training authorization. The directory and Git reference are indexed in `00_project_control/ROUND_INDEX.md`.

## 2026-11-28: Round 18 independent training pipeline

Round 18 is archived at `18_independent_training_pipeline/` on `audit/18-independent-training-pipeline`, audit commit `670d2e43408adddad63615ad3c2606fe7c05947b`. The frozen v1.0 dataset remains 509,835 PNGs. An explicit five-class loader, SHA-guarded 11-model factory, correct/historical temporal modes, CPU/CUDA forward and no-grad loss preflight, synthetic checkpoint test and 15 unit tests passed. Engineering status is CONDITIONAL GO because no gradient epoch was permitted and optional scheduler/resume are not implemented. Formal training is NOT AUTHORIZED / NOT EXECUTED; the configuration template keeps `training_authorized=false`. See `00_project_control/ROUND_INDEX.md` and `18_independent_training_pipeline/ROUND18_FINAL_SUMMARY.md` for the next research decision. Historical conclusions above are preserved.

## 2026-11-28: Round 19 bounded training-chain validation

Round 19 is in `19_training_chain_validation/` on `audit/19-training-chain-validation`. Its source-stage commit is `4b4f5a8c334689e42110bc83cd798bb56173a857`, directly following the Round 18 baseline `545533184bb8df5d3b3610a0e6adc3018dd87d39`; the result-stage commit is the branch tip recorded by Git after this document is archived. All 15 actual split/class directories matched the frozen count of 509,835 PNGs. The real train/val loaders and fixed five-class batches were validated, while test pixels were not read. All 11 registered models completed exactly one CUDA Adam update with finite nonzero gradients, parameter change, val forward and exact temporary checkpoint restore. Twelve synthetic/unit tests passed. Evidence and caveats are in `19_training_chain_validation/ROUND19_FINAL_GO_NO_GO.md` and its small JSON reports; large dataset files, full manifest, historical weights and run outputs stay Git-ignored.

The bounded engineering verdict is `BOUNDED GRADIENT SMOKE TEST PASSED`. This is not formal training authorization: no epoch, accuracy evaluation, model selection or full trainer integration was performed. A cuBLAS deterministic warning and PowerShell stderr-wrapper exit-code ambiguity are recorded in `ROUND19_TRAINING_CHAIN_VALIDATION.md`. Next step is a separately reviewed formal experiment protocol and explicit authorization; historical Round 18 source remains unchanged.

## 2026-11-28: Round 20 training protocol hardening

Round 20 is in `20_training_protocol_hardening/` on `audit/20-training-protocol-hardening`, based on Round 19 commit `8f6f360dd685a1f03aac6a151b769aa92e9d454f`. The separately pushed source-stage commit is `9ba3ffb152b54e9bb6f31f66d70170befc60fb8b`. The result-stage commit is the later branch tip; its full SHA must be read from Git rather than inferred from this document. The proposal remains `PROPOSAL_ONLY` with `training_authorized=false`. Thirty-one CPU tests passed; a tiny synthetic model passed continuous/interrupted checkpoint-resume equivalence; all 11 registered official models passed strict deterministic CUDA synthetic forward/backward exact-repeat probes without an optimizer step. A fixed five-image-per-split Train/Val loader check passed on normal Windows with 0/2/4 workers; Test pixels were not read. See `20_training_protocol_hardening/ROUND20_FINAL_GO_NO_GO.md` and `reports/round20_summary.json`.

The engineering verdict is CONDITIONAL GO for final formal-protocol review. Formal training, any official-model epoch, Test evaluation, full-run convergence and model comparison remain NOT AUTHORIZED / NOT EXECUTED. Candidate hyperparameters and seeds require explicit research approval before activation; Round 20 has not changed the frozen data or historical models. The Round 20 location and its relationship to earlier work are also recorded in `00_project_control/ROUND_INDEX.md`.

## 2026-11-28: Round 21 formal training readiness

Round 21 is in `21_formal_training_readiness/` on `audit/21-formal-training-readiness`, directly based on Round 20 result commit `d4d2a034e5f3c171d3b478e0bdd0f0d3ee9f08d2`. Its independently remote-verified source-stage commit is `7da6add2f5b070f92019c7682e3ba40abed2f11b`; the result-stage SHA is the subsequent branch tip. Round 20 regression tests passed 31/31 and Round 21 new CPU tests passed 12/12. A tiny synthetic model passed exact, new-process CUDA checkpoint resume. Frozen dataset identity, ten fixed Train/Val images, six 0/2/4-worker DataLoader settings, all 11 official models' bounded real-data forward/backward/Val and exact state restoration, and all 33 model×batch 8/16/32 resource checks passed. Evidence is in `21_formal_training_readiness/ROUND21_FINAL_GO_NO_GO.md` and `reports/r21_summary.json`.

The engineering verdict is CONDITIONAL GO for formal protocol review only. The new preflight authorization gate remains fail closed; no official model optimizer step, checkpoint, full epoch or Test pixel read occurred. Formal training parameters and budget remain pending user/ChatGPT approval, and no formal training entry was activated. The frozen dataset, protocol and historical source trees remain unchanged.

## 2026-12-01: Round 25-C2 main engineering integration

The reviewed `release/formal-training-v1` commit `0969a3bcbffb7d62eb2ae654df7032bd87062ac0` was fast-forwarded into `main` from `49140e091ea8d7925ad79663067843584e35fca0`, with no history rewrite or content conflict. The release, research and historical branches remain available. The engineering freeze is identified by annotated tag `formal-training-v1.0` after final main regression and remote verification; obtain its exact commit from Git rather than embedding a self-referential SHA here. The main acceptance record is `00_project_control/ROUND25C2_MAIN_FREEZE_ACCEPTANCE.md`.

The full local dataset remains Git-ignored under `data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/`; future formal checkpoints and logs belong under Git-ignored root `training_runs/`. Historical synthetic outputs stay under `24_formal_training_engine/outputs/`. Engineering integration and version freeze do not authorize the 39 formal tasks: `training_authorized=false`, no separate approval record, no formal training run and no Test PNG access. Round 26 requires a separate startup review and explicit training authorization.
