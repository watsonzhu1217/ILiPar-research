# Reproducibility risks and unresolved evidence

This is an evidence-based risk register, not a request to change source files.

| Risk | Concrete evidence | Consequence |
|---|---|---|
| No version provenance | no `.git`, requirements, environment or lockfile found; see LEGACY_INVENTORY.md | Cannot recreate exact code/dependency state or tell which revision produced a weight/result. |
| Hard-coded workstation paths | `DataProcessing/img_generator_seq.py:12,35--36`; `split_trainset.py:12--14`; `split_testset.py:13--15` | Scripts will not run unchanged elsewhere and paths do not document final source data. |
| No recorded random seed | No seed in train/split scripts; `DataLoader(...shuffle=True)` in `new/ST_new/STtrain_new.py:47--49` and analogous DW trainer | Training and data ordering are non-deterministic; one result is not repeatable as specified. |
| Possible split leakage | Sequential image generation then filename/list-order moves: `img_generator_seq.py:57--60`; `split_trainset.py:26--47`; `split_testset.py:35--53` | Correlated/overlapping windows can occur in train/val/test; risk cannot be quantified from retained metadata. |
| Trainer/weight mismatch | `DWtrain_new.py:63` creates `ParDW_075`; lines 73--74 name a `_100` output; line 128 comments out save | Provenance of improved DW weights is inconsistent. |
| Reparameterization equivalence untested | Fusion exists (`DWpar_new.py:73--132`), but no pre/post `allclose` assertion; see MODEL_MAPPING.md | Numerical equivalence is plausible by implementation but unverified in this project. |
| No stored deploy model | Prediction fuses after loading (`DWpredict_new.py:53--55`; `STprediction_new.py:59--60`) and no post-fusion `torch.save` found | Deployed artifact cannot be independently loaded/retested. |
| Timing is not universal latency | CUDA event, batch 32, discard first five values (`STprediction_new.py:80--111`) | It is GPU per-batch forward timing; cannot be quoted as CPU/ECU, end-to-end, or per-frame latency. |
| Metric implementation unpinned | macro AUROC requested, per-class F1 requested (`STprediction_new.py:68--72`) without torchmetrics version | Exact library behavior, especially multiclass AUC reduction details, cannot be reproduced from source alone. |
| ST vs IST causal claim confounded | LSTM original has non-reparameterized spatial blocks; GRU improved uses CBRblocks/fusion (`par_DW_LSTM4.py:64--89`; `STpar_new.py:311--336`) | Existing pair cannot isolate recurrent-unit effect. |

## Priority unresolved questions

1. Which exact source revision, run command, random seed, hardware, and weight checksum produced each manuscript table?
2. Are 9×9 image windows overlapping and/or split across the same source-recording/message sequence?
3. What torch, torchvision, torchmetrics, CUDA, GPU, and OS versions generated the retained logs?
4. Does the final manuscript call `Params size`, `Estimated Total Size`, a `.pth` file size, or another quantity “Memory(MB)”?
5. Which `new/ST_new` file is authoritative: `STpar_new.py` (the one imported by active scripts) or later-timestamped `STpar_new_branch.py`?

## Minimal evidence needed to resolve them (not performed)

* A preserved environment export and source commit/archive checksum.
* A run manifest tying every table/figure to command, data snapshot, seed, and weight SHA-256.
* Window-generation metadata containing source file, message index range, label, and split; then a group/time-aware split audit.
* A recorded pre-/post-fusion max-error test plus a separately saved fused state dict.
