# Content-level diff report

Comparison: `LiPar-main_new/LiPar-main` (snapshot) against root `LiPar-main`, using SHA-256 for each Python file with the same relative path. This is a content comparison, not timestamp inference.

## Summary

* 22 shared Python files are byte-identical.
* 10 shared Python files changed: `DataProcessing/img_generator_seq.py`, `DataProcessing/split_trainset.py`, `DataProcessing/split_testset.py`, `DWParNet/par_DWconv2.py`, `DWParNet/predict.py`, `DWParNet/train.py`, `ResouceAdaptationModel/algorithm.py`, `STParNet/par_DW_LSTM4.py`, `STParNet/predict_LSTM.py`, `STParNet/train_LSTM.py`.
* 16 Python files exist only in root `LiPar-main`: the complete `new/DW_new` (4 files), `new/ST_new` (6 files), `new/algorithm_new.py`, `test_for_all.py`, `test_model_DW.py`, `test_model_ST.py`, `version.py`, and two shapelet examples. The snapshot has no Python file absent from root.

## Material changes

| Area | Snapshot → root change and evidence |
|---|---|
| Improved implementation added | Entire `LiPar-main/new/DW_new/DWpar_new.py` (14,418 B) and `new/ST_new/STpar_new.py` (16,480 B) are root-only; they introduce `CBRblock`, deploy conversion, widths `_100/_075/_050`, and GRU (`MODEL_MAPPING.md` citations). This is the strongest code-level reason to treat root as later work. |
| Original DW run script | Root `DWParNet/train.py:14--15` changes the displayed experiment to batch 32 / 5 epochs; root `predict.py:59--64` updates metric calls to the newer `torchmetrics` multiclass API and macro AUC. Root `par_DWconv2.py:53--65` adds CUDA-event timing and returns `(logits,timetime)`, unlike the simple snapshot forward. |
| Original ST run script | Root `STParNet/par_DW_LSTM4.py:95--153` adds CUDA timing/device placement and changes the spatial bottleneck to `ConvBN(512,64)` (line 86); corresponding train/predict scripts use 15 epochs and newer metrics at `train_LSTM.py:15--21`, `predict_LSTM.py:67--83`. |
| Data split/image scripts | Root versions point to hard-coded `F:\研究方向\LiPar\LiPar-main\...` paths and differ in size: image generator 2,211 vs 1,907 B, train split 1,661 vs 1,221 B, test split 2,035 vs 1,628 B. Active semantics in root are described in EXPERIMENT_ASSETS.md. |
| Other later work | `ResouceAdaptationModel/algorithm.py` differs (3,124 vs 1,501 B); root-only `new/algorithm_new.py` indicates a later resource-adaptation variant. |

## Important non-diffs

The snapshot's original implementations are preserved exactly in root for `DWParNet/par_DWconv.py`, `par_DWconv3.py`, `par_DWconv4.py`, `STParNet/par_DW_LSTM.py`, `_2.py`, `_3.py`, all baseline model files, both raw-data conversion scripts, and every `MemoryTest/*.py`. Thus the later tree is additive/experimental rather than a clean replacement of old code.

## Audit limitations

There is no `git` executable in the examined environment and no `.git` metadata in the workspace, so no commit-level diff, author, branch, or merge chronology exists. Content hashes establish equality/difference only. The root has some 2025 files but several weight files date to December 2024; timestamps do not determine which exact source produced each weight.

## Unresolved Questions

1. No source file labels a release or final experiment configuration. `DWtrain_new.py` selects `_075` but its commented save name says `_100` (`new/DW_new/DWtrain_new.py:63--74,128`), so names alone are not a reliable provenance chain.
2. `STpar_new_branch.py` postdates much of the code but is not imported by the active `STtrain_new.py`/`STprediction_new.py`; its role remains unresolved.

## 勘误（2026-11-24；保留原审计原文）

上方 Summary 第三条写为“16 Python files exist only in root `LiPar-main`”，该**数量笔误**应为 **17**。原列举的文件及其内容级判断未改变：`new/DW_new` 4 个、`new/ST_new` 6 个、`new/algorithm_new.py` 1 个、`test_for_all.py`/`test_model_DW.py`/`test_model_ST.py` 3 个、`version.py` 1 个、两个 shapelet 示例 2 个，合计 `4+6+1+3+1+2=17`。文件位置为 `LiPar-main/new/DW_new/*.py`、`LiPar-main/new/ST_new/*.py`、`LiPar-main/new/algorithm_new.py` 及 `LiPar-main/` 根部所列脚本；对照树为 `LiPar-main_new/LiPar-main/`。本勘误只修正计数，不推断文件的历史创建顺序或最终地位。
