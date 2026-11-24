# ILiPar / LiPar legacy inventory (read-only audit)

Audit scope: the existing workspace only. No existing file was edited, moved, deleted, executed for training, or used to install a dependency. Paths below are relative to the workspace root unless stated otherwise. Timestamps are filesystem timestamps, not a trustworthy source-control history.

## 1. Relevant top-level tree

```
ILiPar/
  v1/, v2/, v3/, v4/, v5/, v6/, v7(Eng.v1)/, v8(Eng.v2)/, v9(Eng.v3)/,
  v10(submit ITS)/, v11/, v12/, v13/, v14(submit VC)/, v15(submit TVT)/,
  v16(submit ITS 2)/, v17(submit TR PartC)/, v18(submit TDSC)/,
  v19(submit PA)/, v20(submit)/, v21(submit JITS)/, v22 (submit ITS 3)/,
  爱思唯尔/, 参考/                         # manuscript/submission/reviewer material
LiPar-main/
  .idea/, .pytest_cache/
  BaselineModels/{CANet, EfficientNet, MobileNetV3}/
  DataProcessing/{data_process.py, data_process_normal.py, img_generator_seq.py,
                  split_trainset.py, split_testset.py, PreprocessedData/, data_sequential_img/}
  DWParNet/{par_DWconv.py, par_DWconv2.py, par_DWconv3.py, par_DWconv4.py,
            train.py, predict.py, weight_res_seq/}
  STParNet/{par_DW_LSTM.py, par_DW_LSTM2.py, par_DW_LSTM3.py, par_DW_LSTM4.py,
            train_LSTM.py, predict_LSTM.py, weight_res_seq/}
  MemoryTest/, OriginalDataset/, ResouceAdaptationModel/
  new/{DW_new/{DWpar_new.py, DWtrain_new.py, DWpredict_new.py,
               DWprediction_new_class.py, weight_res_seq/},
       ST_new/{STpar_new.py, STpar_new_branch.py, STtrain_new.py,
               STprediction_new.py, STprediction_new_class.py,
               STprediction_reliability.py, weight_res_seq/}, algorithm_new.py}
  README.md, README_new.md, test_for_all.py, test_model_DW.py, test_model_ST.py,
  version.py, 开题用/{15epoch复现.txt,.xlsx,.pptx,.opju}
LiPar-main_new/
  LiPar-main/                               # snapshot tree, no `new/` directory
    BaselineModels/, DataProcessing/, DWParNet/, STParNet/, MemoryTest/,
    OriginalDataset/, ResouceAdaptationModel/, README_new.md
ILiPar.docx; ILiPar.pdf                     # explicitly out of modelling scope
```

The source/data tree above is complete at the meaningful-project-directory level. `ILiPar/` contains many submission versions and reference documents rather than Python project roots; its detailed manuscript assets are intentionally not expanded as if they were source code.

## 2. Version/source assessment

`LiPar-main_new/LiPar-main` is the closest available **original LiPar snapshot**: its files all carry the copied timestamp 2024-09-26 09:06:34, it has only the pre-existing `DWParNet`, `STParNet`, preprocessing and baselines, and its `README_new.md` calls the model “LiPar” and links the original LiPar paper.

Root `LiPar-main` is the later **modified/ILiPar experiment working tree**, with the important qualification that the code never names a class literally `ILiPar`, `IDWPar`, or `ISTPar`. Evidence is its extra `new/DW_new` and `new/ST_new` implementations (including `CBRblock`, `switch_to_deploy`, GRU, and _050/_075 widths), plus newer timestamps: `new/DW_new/DWpar_new.py` 2025-05-24 and `new/ST_new/STpar_new_branch.py` 2025-11-20. Thus “ILiPar” is a defensible project-role mapping, not a literal code identifier.

`ILiPar/` is the manuscript/submission archive. Its `v18`--`v20` filenames explicitly mention “Structural Reparameterization”; it is not an executable model source tree.

## 3. Repository metadata and key assets

No `.git` directory was found under the workspace. No `requirements*.txt`, `environment.yml`, `environment.yaml`, `conda*.yml`, or package lockfile was found. Consequently commit provenance, package versions, and the exact final source revision cannot be reconstructed from version control.

| Asset | Evidence |
|---|---|
| Documentation | `LiPar-main/README.md` (3,362 B, 2023-11-15); `README_new.md` (5,406 B, 2024-09-24); snapshot `README_new.md` (5,406 B, copied 2024-09-26). |
| Raw data archive | `LiPar-main/OriginalDataset/normal.rar`; root `PreprocessedData.rar` (40,933,694 B, 2023-11-15). README.md, Dataset section, says original files are RAR archives. |
| Materialized processed data | `LiPar-main/DataProcessing/PreprocessedData/{DoS,Fuzzy,Gear,normal,RPM}_dataset.csv`, 39--130 MB; see EXPERIMENT_ASSETS.md. |
| Weights | `DWParNet/weight_res_seq/ParDWconv2.pth`; `STParNet/weight_res_seq/ParDWLSTM7_20_.pth` and `_CPU.pth`; six `new/DW_new` weights; three `new/ST_new` weights. |
| Logs/results | `开题用/15epoch复现.txt`; `ILiPar/v7(Eng.v1)/{DWorigin,STorigin}_{050,075,100}_predict.txt`; workbook `ILiPar/v7(Eng.v1)/推理时间.xlsx`. No `.log` file was found. |

## 4. Key executable-file sizes and modification times

| File | Size | Modified |
|---|---:|---|
| `LiPar-main/DWParNet/par_DWconv2.py` | 3,152 B | 2025-03-14 18:46:13 |
| `LiPar-main/STParNet/par_DW_LSTM4.py` | 6,517 B | 2025-03-14 18:59:50 |
| `LiPar-main/new/DW_new/DWpar_new.py` | 14,418 B | 2025-05-24 21:31:39 |
| `LiPar-main/new/ST_new/STpar_new.py` | 16,480 B | 2025-03-14 19:03:28 |
| `LiPar-main/new/ST_new/STpar_new_branch.py` | 28,518 B | 2025-11-20 15:37:53 |
| `LiPar-main/DWParNet/weight_res_seq/ParDWconv2.pth` | 9,752,181 B | 2024-11-04 20:43:14 |
| `LiPar-main/STParNet/weight_res_seq/ParDWLSTM7_20_CPU.pth` | 1,537,943 B | 2024-12-07 19:18:21 |
| `LiPar-main/new/DW_new/weight_res_seq/ParDWnew_100_epoch15_NS.pth` | 9,780,825 B | 2024-12-06 19:37:55 |
| `LiPar-main/new/ST_new/weight_res_seq/ParSTnew_100_epoch15.pth` | 1,552,517 B | 2024-12-09 21:40:53 |

All snapshot Python files were copied at 2024-09-26 09:06:34, so that repeated timestamp is omitted from the table.

## Unresolved Questions

1. There is no Git history, release tag, or manifest identifying one source state as “final.” The newest filesystem timestamp is not proof of experimental use or publication status.
2. Existing weights are identifiable by their filenames and scripts, but not all are consumed by a matching current script (for example `DWtrain_new.py` instantiates `_075` but names a `_100` save path and leaves `torch.save` commented; see lines 63--74 and 128).
3. The RAR raw archives were not unpacked, by instruction; exact raw-file contents and original message order were therefore not independently checked.
