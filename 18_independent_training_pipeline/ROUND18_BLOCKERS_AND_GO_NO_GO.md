# Round 18 blockers and Go/No-Go

## P0 before any formal training

1. **Research settings and training permission are pending.** `configs/training_config_template.json` leaves model, batch size, epochs, learning rate, weight decay, initialization, seed, output paths and Git commit unset; `training_authorized=false`. `pipeline/trainer.py:24-68` and `scripts/run_training.py` reject training without both an approved config and `--execute-training`. An explicit Round 19 or later authorization is required. This is an authorization/research-design blocker, not a failed preflight.
2. **A real gradient/epoch path has not been validated.** Deliberately NOT RUN under this round's prohibition. The candidate loop is in `pipeline/trainer.py:70-144`; `reports/preflight_results.json` and `reports/unit_test_results.json` cover only forward/no-grad and synthetic storage checks. Its actual convergence, runtime and memory are unknown.

No remaining P0 defect was observed in the bounded data/label, model-forward, temporal-order, CPU/CUDA or no-grad CE checks (`reports/preflight_results.json`, `reports/unit_test_results.json`). The statement is limited to those checks.

## P1 scientific interpretation or planned capability

- **Scheduler and training interruption resume are unimplemented.** The candidate explicitly rejects non-null settings (`pipeline/trainer.py:45-48`). Future protocol must either authorize none and accept restart-from-scratch, or separately implement and test stateful resume. A model-only checkpoint is not sufficient to reproduce an interrupted optimizer trajectory (`pipeline/checkpoint.py:39-56`).
- **Temporal order is a distinct experimental variable.** `correct` restores all 243 numbered elements, while historical CHW reshape misplaces 240 (`reports/preflight_results.json:temporal_matrix`; `models/forward_adapters.py:6-16`). Do not mix checkpoints or use historical mode results as correct-order results.
- **Baseline input setting differs from old scripts.** EfficientNet/MobileNet here use native 9×9, whereas old training used 224×224 augmentation and ImageNet normalization (`17_model_source_training_audit/ROUND17_BASELINE_AUDIT.md:11-13`; `pipeline/data_io.py:24-34`). Compare only with the same new protocol or pre-register a separate input study.
- **STPar versus ISTPar is confounded.** The spatial branch changed as well as LSTM/GRU (`17_model_source_training_audit/ROUND17_MODEL_ARCHITECTURE_AUDIT.md:22-26`). A same-spatial-architecture recurrent-cell control is needed to attribute differences to cell type.
- **Historical checkpoints are outside this validation.** The new class mapping and fixed-range PNG distribution differ from legacy data, so this round does not claim historical weight transfer or performance (`ROUND18_DATA_AND_LABEL_CONTRACT.md`; `17_model_source_training_audit/ROUND17_FINAL_SUMMARY.md:9-12`).

## P2 engineering improvements

Future performance/throughput measurements and deterministic-GPU repeat runs remain unperformed (`pipeline/reproducibility.py:13-45`, `ROUND18_PRETRAINING_VALIDATION_REPORT.md`). Macro-AUROC and source/short-DLC stratified metrics are specified as future work, not computed by `pipeline/metrics.py:8-28`.

## Independent decisions

- **Engineering:** `CONDITIONAL GO`. The 11-model, fixed-label, CPU/CUDA, temporal, no-grad CE and synthetic checkpoint path pass (`reports/preflight_results.json`, `reports/unit_test_results.json`), while a true training epoch and optional scheduler/resume are untested/unimplemented.
- **Formal training authorization:** `NOT AUTHORIZED / NOT EXECUTED`. No training flag was used; the supplied config is false (`configs/training_config_template.json`, `scripts/run_preflight.py`). This round generated no formal weights and did not select a model on test images.

Next decision: review/approve one explicit experiment configuration and decide temporal mode, initialization, budget, stopping and whether scheduler/resume are required. Only then separately authorize a bounded gradient/epoch validation before full model comparison. This is a recommendation, not a Round 19 execution (`configs/training_config_template.json`, `pipeline/trainer.py:24-68`).
