# Round 19 final gate: bounded gradient validation

## Decision

**Engineering verification: BOUNDED GRADIENT SMOKE TEST PASSED, with reproducibility caveats.** All 11 registered models completed one real CUDA forward, backward and Adam update on the same frozen train batch, followed by a val forward and exact temporary checkpoint restore. The 15 actual filesystem counts total 509,835. This is evidence for a **single-batch engineering chain**, not convergence, full-epoch behavior, model quality or an approved scientific training protocol (`reports/dataset_inventory.json`, `reports/gradient_smoke_results.json`, `ROUND19_TRAINING_CHAIN_VALIDATION.md`).

**Formal research training authorization: NO.** The run config explicitly records `training_authorized=false`; no complete epoch was executed. Early stopping was tested as a standalone state component and is not integrated into an authorized full trainer. Scheduler/resume remain unsupported (`configs/gradient_smoke_template.json`, ignored run config under `outputs/configs/`, `r19/config_guard.py`, `ROUND19_EARLY_STOPPING_TEST_REPORT.md`). Separate research settings and training authorization remain necessary.

## Required check matrix

| Check | Status | Evidence and limit |
|---|---|---|
| Round 18 baseline and Round 19 source SHA | PASS | Source commit `4b4f5a8c334689e42110bc83cd798bb56173a857`, parent `545533184bb8df5d3b3610a0e6adc3018dd87d39`; source and model hashes in `reports/model_registry_check.json`; run binding in `reports/gradient_smoke_results.json`. |
| Actual 15-cell PNG counts | PASS | 509,835 entries, exact split/class counts, zero abnormal or zero-byte entries in `reports/dataset_inventory.json`. No all-image decode was claimed. |
| Train and val DataLoader | PASS | Train 308,995 / `RandomSampler`, val 99,466 / `SequentialSampler`; fixed five-class batches decoded as `[5,3,9,9]` float32 (`reports/dataset_inventory.json:loaders,samples`). |
| Test pixel protection | PASS | Test filenames counted, no pixel decode or test forward; `test_pixels_read=false` in inventory and gradient results. |
| Git worktree and config guard | PASS | Real `git_guard()` ran before gradient, matched exact source SHA, clean branch and ignored outputs; negative cases in `reports/unit_test_results.json` (`r19/config_guard.py`, `scripts/gradient_smoke.py`). |
| Early stopping | PASS (unit only) | Six actual unit tests; no full trainer integration or epoch execution (`reports/early_stopping_test_results.json`, `ROUND19_EARLY_STOPPING_TEST_REPORT.md`). |
| Checkpoint identity and no-overwrite | PASS | Thirteen identity-field negative subtests; 11 real temporary checkpoints strictly restored and removed (`reports/checkpoint_guard_results.json`, `r19/checkpoint_guard.py`). |
| Eleven-model CUDA forward/backward/update | PASS (bounded) | 11 unique models, one optimizer step each, finite nonzero gradients and parameter changes. `forward_logits()` rejects nonfinite train/val logits on the actual call path (`18_independent_training_pipeline/models/forward_adapters.py:18-27`; `scripts/gradient_smoke.py:84,132`); losses are finite (`reports/gradient_smoke_results.json:models`). |
| Logits guard negative-test and result-field coverage | CONDITIONAL | The runtime adapter checks every logit, but no dedicated NaN/Inf rejection test or per-model `logits_finite` result field was archived. See `ROUND19_ARCHIVE_SUPPLEMENTAL_REVIEW.md`. |
| Full epoch, validation metric, test accuracy | NOT_RUN | Explicitly outside authorization; `reports/gradient_smoke_results.json:formal_training_executed,test_pixels_read`. |
| Formal scheduler and resume | NOT_IMPLEMENTED | Rejected in `r19/config_guard.py`; no silent fallback. |
| GitHub second-stage result archive | PASS | `git ls-remote origin refs/heads/audit/19-training-chain-validation` and authenticated GitHub comparison both resolved to `2b98a2685533c91fde4f8ed2fa436b0656134943`, the local result commit. This records the verified result archive; the later documentation-only amendment has a separate SHA. |

A second read-only audit parsed the archived JSON, compared the three copied result files byte-for-byte with their ignored originals, checked all 15 counts and all 11 per-model records, and confirmed an empty temporary-checkpoint directory. It passed and is recorded in `reports/independent_result_check.json`. This check did not execute any model update.

## Reproducibility and execution caveats

1. A cuBLAS nondeterminism warning appeared during the first backward. Round 18 `seed_all()` uses `torch.use_deterministic_algorithms(..., warn_only=True)` without `CUBLAS_WORKSPACE_CONFIG` (`18_independent_training_pipeline/pipeline/reproducibility.py:13-26`; `reports/GRADIENT_EXECUTION_LOG.md`). This run proves finite gradients and updates, **not** bitwise repeatability. A future separately authorized run should set and record the cuBLAS workspace before CUDA initialization.
2. The PowerShell `2>&1 | Tee-Object` wrapper reported exit code 1 despite the program's final 11/11 PASS line and complete JSON artifacts. The same wrapper returned 1 for a separate successful synthetic Python command emitting stderr. The original Python child exit code was not captured separately; no model was rerun (`ROUND19_TRAINING_CHAIN_VALIDATION.md`, `reports/environment_results.json`). Future launcher scripts should capture the native exit code independently of stderr rendering.
3. `reports/environment_results.json` records cuDNN/deterministic flags before per-model `seed_all()` runs. During backward, deterministic warn-only mode was active, as the warning proves. The timing of this environment record should be corrected before a future formally authorized run; Round 19 committed source and model steps remain unchanged.
4. Per-model CE is a diagnostic for the fixed batch and does not establish accuracy, macro-F1, comparability, convergence, or stable training. Peak PyTorch allocated GPU memory was 114,623,488 bytes for one model, not full VRAM or a full epoch (`reports/gradient_smoke_results.json`).
5. The actual `forward_logits()` path checks train and val logits elementwise, but the Round 19 tests did not inject NaN/Inf outputs to prove the rejection branch and the archived result schema records only logits shapes. This is a test/evidence coverage gap, not evidence of nonfinite observed logits (`ROUND19_ARCHIVE_SUPPLEMENTAL_REVIEW.md`).

## Next decision boundary

The bounded engineering gate has no unresolved P0 **within its one-step scope**. Before formal training, review a complete experiment protocol (optimizer schedule and stopping integration, reproducibility settings, checkpoint lifecycle and evaluation plan), then grant separate explicit authorization. Keep the frozen data, model source, historical weights and Round 18 tree unchanged. This round stops after archiving its two-stage evidence; it does not start any further experiment.
