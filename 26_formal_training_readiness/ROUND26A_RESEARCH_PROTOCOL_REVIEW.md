# Round 26-A research protocol review

## Evidence boundary

This is a proposal audit, not training approval. Sources: `00_project_control/PAPER_CLAIM_EXPERIMENT_MATRIX.md`, `20_training_protocol_hardening/ROUND20_FORMAL_TRAINING_PROTOCOL_PROPOSAL.md`, `20_training_protocol_hardening/ROUND20_MODEL_COMPARISON_AND_ABLATION_PLAN.md`, `20_training_protocol_hardening/configs/training_protocol_proposal.json`, `22_core_ablation/configs/ablation_registry.json`, and `24_formal_training_engine/engine/common.py::matrix()`. The 39 exact rows are in `ROUND26A_39_TASK_FINAL_MATRIX.md` and machine-readable `reports/round26a_results.json`.

The matrix has 11 registered main models plus `IDWPar_100_SB` (C2) and `ISTPar_100_LSTM` (C4), at seeds 20261128/20261129/20261130: 13 × 3 = 39 unique experiment IDs. `common.py::matrix()` assigns the same data-order seed and proposal SHA to each row. C2 reuses the already-listed `IDWPar_100` treatment for each seed; C4 reuses `ISTPar_100`. `ablation_registry.json::ablations` explicitly sets `treatment_reuses_main_run=true`; there are no extra treatment runs. `24_formal_training_engine/tests/test_stage_a.py::test_c2_c4_pairing_direct_initialization_for_three_seeds` checks direct-versus-paired treatment state SHA equality. Equal seed values across different architectures do not imply identical initial tensors.

## Research claims supported by this design

| Comparison | Valid prospective interpretation | Limit |
| --- | --- | --- |
| DWPar ↔ IDWPar_100; STPar ↔ ISTPar_100 | Net effect of the registered architecture package under common data/optimizer/selection | ST→IST changes both spatial path and recurrent cell; it is not an isolated GRU effect (`ROUND20_MODEL_COMPARISON_AND_ABLATION_PLAN.md:25-28`). |
| IDWPar_100 ↔ IDWPar_100_SB (C2) | Multi-branch versus one-branch training-block control with paired shared initialization | Final deployment-structure, MAC and latency claims need later separate deployment evaluation (`22_core_ablation/configs/ablation_registry.json::ablations.C2`). |
| ISTPar_100 ↔ ISTPar_100_LSTM (C4) | GRU versus LSTM within the same registered spatial/temporal backbone and correct temporal order | Only this C4 pair isolates recurrent-cell choice; original STPar versus ISTPar does not (`ablations.C4`). |
| IDW/IST 100, 075, 050 | Width-package quality/cost trend | Width affects multiple channels and downstream dimensions; do not call it PW-only scaling (`ROUND20_MODEL_COMPARISON_AND_ABLATION_PLAN.md:15-27`). |
| CANet, EfficientNetB0, MobileNetV3Small | Same-data, common-protocol baseline comparison | Architecture-specific inductive bias remains; three seeds quantify initialization variation, not collection-session generalization. |

All rows use frozen `ILiPar-B-C-v1.0` data, RGB 9×9 `[N,3,9,9]`, fixed five-class order and the shared candidate protocol. Train is for gradients; Val is for loss/metrics, early stop and Best selection by macro-F1. `training_protocol_proposal.json::test_pixel_access=false`; Test remains sealed for a later separately authorized final assessment. Training logs can provide Train loss, Val loss/accuracy/macro-F1, per-class precision/recall/F1, 5×5 Val confusion matrix, epochs and checkpoint SHA (`ROUND20_FORMAL_TRAINING_PROTOCOL_PROPOSAL.md:47-51`). Final Test accuracy/F1/AUC, deployment-equivalence, deploy parameter count, MACs, serialized model size and a common-boundary inference latency require separately approved post-training procedures. Training-time batch timings do not establish deployment latency.

## Candidate parameters: evidence, risk and decision

All entries below are **proposal values**, not approved or frozen by this review (`training_protocol_proposal.json::status=PROPOSAL_ONLY`). If one changes, the shared proposal SHA and task identity change; the frozen engineering tag cannot silently be reused as an authorization for a new configuration.

| Candidate | Evidence and rationale | Risk | Review classification |
| --- | --- | --- | --- |
| Batch 16 | Round 21: 11 models at 8/16/32 passed bounded CUDA forward/backward; historical batch 16/32 (`ROUND21_GPU_RESOURCE_AND_THROUGHPUT_REPORT.md:3-11`). Common value controls budget. | Full-loader throughput and Adam memory unmeasured. | Recommend maintain, subject to user budget approval. |
| Adam, LR 1e-4 | Historical script setting and Round 20 proposal (`ROUND20_FORMAL_TRAINING_PROTOCOL_PROPOSAL.md:39`). | Convergence under new split unknown; no model-specific tuning. | Recommend maintain uniformly. |
| Weight decay 0 | Explicit common proposal; preserves simple baseline (`training_protocol_proposal.json::optimizer`). | May overfit correlated windows. | Needs human decision before authorization. |
| Unweighted mean CE | Explicit baseline; class weighting preregistered separately using Train counts only (`ROUND20_FORMAL_TRAINING_PROTOCOL_PROPOSAL.md:41`). | Normal class dominates; macro-F1 may suffer. | Recommend main baseline, with sensitivity deferred. |
| Max 30 epochs | Proposed ceiling, longer than historical 5/15 epochs (`ROUND20_FORMAL_TRAINING_PROTOCOL_PROPOSAL.md:39`). | Very large 39-task runtime. | Needs human time-budget decision. |
| Early stop patience 8; min_delta 1e-4 | Common stopping rule and strict Best improvement (`training_protocol_proposal.json::early_stopping`). | Correlated Val windows may create noisy/optimistic selection. | Recommend keep uniform if approved. |
| Val macro-F1 Best | Fixed five-class equal-weight metric (`ROUND20_MODEL_COMPARISON_AND_ABLATION_PLAN.md:9`). | Val-only selection is not independent Test evidence. | Recommend maintain. |
| No scheduler | Main proposal; ReduceLROnPlateau is separately preregistered (`training_protocol_proposal.json::preregistered_sensitivity_candidates`). | Fixed LR may underperform or stop early. | Recommend maintain for first controlled comparison. |
| FP32 | Avoids precision as a confound (`ROUND20_FORMAL_TRAINING_PROTOCOL_PROPOSAL.md:43`). | More time/VRAM than mixed precision. | Recommend maintain. |
| num_workers=0; pin_memory=false | Stable Windows baseline; Round 21 checked bounded worker variants (`ROUND20_FORMAL_TRAINING_PROTOCOL_PROPOSAL.md:43`). | Slow PNG loading may dominate. | Recommend maintain for first common protocol, subject to runtime budget. |
| Three fixed seeds | Registered in proposal and engine policy; C2/C4 pairing checks exist. | Three seeds do not resolve temporal/source generalization; 39 runs costly. | Needs human confirmation. |

No candidate is an observed scientific optimum. Preserve identical primary settings across 13 models; any sensitivity (Train-only class weighting, scheduler, loader changes) needs a separate preregistered experiment identity and authorization. This review adds no training arm.
