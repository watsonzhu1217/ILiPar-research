# Experiment assets, preprocessing, metrics, and measurement audit

## Data and preprocessing

* Raw-input location is configured, not bundled unpacked: attack preprocessing reads `../Car-Hacking Dataset/Spoofing_the_RPM_gauge_dataset.csv` in `DataProcessing/data_process.py:6--9`; normal reads `../../Car-Hacking Dataset/normal.csv` in `data_process_normal.py:5--8`. `README.md`, “Dataset”, says original source files reside as RAR archives in `OriginalDataset/`.
* `data_process.py:9--40` reads columns `[1,3..11]`, names the final column `Label`, replaces `R` padding in `Data[1]..Data[7]` with `00`, hex-decodes eight bytes, and writes a selected attack CSV. `data_process_normal.py:8--25` extracts normal CAN-ID/data columns and writes `normal_dataset.csv`. It does not create a unified numerical label column.
* `img_generator_seq.py:12--15,32--60` reads one selected processed CSV, writes sequential images; its comments say `1..4` are attack-file-derived classes and `0` normal. The current hard-coded RPM input and attack output are `RPM_dataset.csv` and `.../train/4/` (lines 12,35--36), establishing 4=RPM for that invocation. README.md, Data Processing step 2, says a mixed attack file produces normal-only windows and attack windows.
* Materialized CSVs exist at `DataProcessing/PreprocessedData/{DoS,Fuzzy,Gear,normal,RPM}_dataset.csv`: sizes respectively 97,088,740; 109,901,218; 123,428,032; 39,375,404; 129,987,880 bytes. Timestamps are 2022-10-26/27.

## Exact split counts (Table II check)

The checked-in image tree has exactly these direct file counts:

| Folder/class index | train | val | test |
|---|---:|---:|---:|
| `0` | 25,637 | 7,325 | 3,662 |
| `1` | 28,145 | 8,042 | 4,020 |
| `2` | 33,439 | 9,554 | 4,776 |
| `3` | 49,063 | 14,018 | 7,009 |
| `4` | 53,646 | 15,328 | 7,663 |

These are byte-for-byte the requested Table II numbers in order. `ImageFolder` turns names into index labels; example evidence is `DWParNet/train.py:36--39` printing `class_to_idx`, and the preserved log `开题用/15epoch复现.txt` records `{'0':0,...,'4':4}`.

The semantic mapping 0=Normal, 1=DoS, 2=Fuzzy, 3=Spoofing Gear, 4=Spoofing RPM is supported by the requested Table-II ordering plus direct code evidence for 4=RPM; README.md says the four attack inputs are DoS, Fuzzy, RPM, gear. The source does not contain one explicit `dict` assigning all five numeric folders to names, so that full numeric mapping is not independently encoded in Python.

## How the split works and leakage implications

`split_trainset.py:26--47` lists filenames within each class under train, calculates `Numbers = 3 * sum // 10`, takes the **last** 30% from the unsorted `os.listdir` order, and moves them to val. `split_testset.py:35--53` takes `sum_v // 3` from the tail of each val listing and moves them to test. This produces approximately 70/20/10 but is neither a seeded random split nor an explicit chronological/file/message-sequence split. There is no `random.seed`, `numpy` seed, or `torch.manual_seed` in the data/training scripts; `test_for_all.py:10` alone seeds a standalone fusion demonstration.

Risk: image windows are produced sequentially (`img_generator_seq.py`), and the split operates after images exist, by filenames/listing order. With the usual sequential filenames, adjacent/overlapping windows or messages from one raw recording can cross splits. The code neither records window stride nor groups by source file/message sequence, so leakage cannot be ruled out; exact extent is unresolved without inspecting generated-image provenance and raw RAR contents.

## Metrics and the origin of 99.99%

All active DW/ST prediction scripts use the same pattern. For example `new/ST_new/STprediction_new.py:68--73` and `new/DW_new/DWpredict_new.py:63--68` create:

* multiclass `Accuracy` (default reduction); 
* `Recall`, `Precision`, `F1Score` with `average='none'`: they print five per-class values, not macro/weighted F1;
* `AUROC(task='multiclass', average='macro', num_classes=5)`, updated with raw logits (`test_auc.update(outputs, labels)`); this is macro multiclass AUROC. The code does not specify OvR/OvO, leaving that implementation detail to the installed torchmetrics version (which is not pinned);
* a 5-class confusion matrix.

Per-class variants `DWprediction_new_class.py:64--72` and `STprediction_new_class.py:67--75` add `MulticlassAccuracy(..., average='none')` and `AUROC(..., average='none')`.

The checked-in output file `ILiPar/v7(Eng.v1)/DWorigin_100_predict.txt` prints `torch metrics acc: tensor(0.9999)` and a nearly diagonal confusion matrix; `STorigin_100_predict.txt` likewise prints `tensor(0.9999)`. The code capable of printing that format is `new/DW_new/DWprediction_new_class.py:128--138` / `DWpredict_new.py:113--117` and `new/ST_new/STprediction_new.py:123--127`. This links the reported 99.99% to evaluation scripts, but not to a cryptographically proven weight/source pairing.

## Parameters, “Memory”, and inference time

* Parameter/model-size reporting is from `torchinfo.summary` calls, e.g. `DWprediction_new.py:71` and `STprediction_new.py:77`, with input `(32,3,9,9)`. The saved output log reports `Total params`, `Params size (MB)`, `Forward/backward pass size (MB)`, and `Estimated Total Size (MB)`. Thus any “Memory(MB)” copied from that report is an estimator based on model parameters plus activation/forward-backward size for batch 32, **not** a weight-file byte size or measured runtime RAM. The model scripts contain no API for process RSS, CUDA peak allocation, or ECU RAM.
* The old `MemoryTest/*.py` scripts merely call `torchsummary.summary` on isolated branches/aggregation/LSTM; e.g. `MemoryTest/memoryTest_convAggregation.py:82--85`; they also do not measure runtime memory.
* Prediction timing starts/ends CUDA events around `outputs = net(images)`, synchronizes, appends each batch value, then prints `sum(timelist[5:])/len(timelist[5:])`: `DWpredict_new.py:75--101`; same in `STprediction_new.py:80--111`. Batch size is 32 (`lines 19/20`); five measured batches are discarded, but there is no separately documented warm-up phase or repetition count other than one pass over test DataLoader.
* Device is `cuda if available else cpu` in `DWpredict_new.py:55--56`, but CUDA events are unconditional. The saved v7 logs show `cuda:0`/`cuda`, so the recorded examples are GPU results. Timing covers only the model forward inside the loop, not ImageFolder discovery, PIL decode, transform, DataLoader waiting, or preprocessing; it measures a batch, not per-message latency. Models also return an internal partial timing scalar for different regions (`DWpar_new.py:171--183,236--256,309--325`; `STpar_new.py:178--199,263--282,341--369`), so the printed “time branch” is not consistently the same subgraph across width classes.

## Weights and result assets

| Model family | Checked-in weights | Corresponding result artifacts |
|---|---|---|
| Original DW | `DWParNet/weight_res_seq/ParDWconv2.pth` | `开题用/15epoch复现.txt`; v7 `DWorigin_*_predict.txt` |
| Original ST | `STParNet/weight_res_seq/ParDWLSTM7_20_.pth`, `_CPU.pth` | v7 `STorigin_*_predict.txt` |
| Improved DW widths | `new/DW_new/weight_res_seq/ParDWnew_{050,075,100}_epoch15.pth` and `_NS.pth` counterparts | v7 `DWorigin_{050,075,100}_predict.txt` |
| Improved ST widths | `new/ST_new/weight_res_seq/ParSTnew_{050,075,100}_epoch15.pth` | v7 `STorigin_{050,075,100}_predict.txt` |

## Unresolved Questions

1. No requirements/environment manifest pins torchmetrics, so exact AUROC OvR/OvO semantics cannot be established from the code alone.
2. No result CSV/JSON links an individual log to a checksum of a weight, exact source hash, seed, GPU, or driver.
3. “Memory(MB)” as used in a manuscript cannot be definitively tied to one source invocation; this tree has tools that would print several different summary fields.
