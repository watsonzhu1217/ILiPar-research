# Round 19 bounded gradient-chain validation

## Authorization and execution identity

Source commit `4b4f5a8c334689e42110bc83cd798bb56173a857` was pushed and checked remotely before execution. Git was clean; `scripts/prepare_smoke_config.py` generated an ignored run config with `gradient_smoke_authorized=true`, `training_authorized=false`, exact code SHA, dataset/protocol/manifest SHA and fixed sample SHA. Config SHA-256: `b928ac727a64da980fe3acda3e1bd55e824a108f243c2cd6f2f28f96c0664c1e`. Run ID: `r19-gradient-20261128-153557`. Full per-model evidence: `reports/gradient_smoke_results.json` (SHA-256 `c98f2e74d65eda4bac52c1feca301d41dac63d9f73ab0c8c497f40558d9fdd21`).

Actual command, from repository root:

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B 19_training_chain_validation/scripts/gradient_smoke.py --config 19_training_chain_validation/outputs/configs/r19-gradient-20261128-153557.json --execute-gradient-smoke 2>&1 | Tee-Object -LiteralPath '19_training_chain_validation/outputs/r19-gradient-20261128-153557.execution.log'; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

The script rechecked model source SHA/state layout, frozen dataset/manifest identity, exact inventory/sample SHA, real train/val loader batches, clean Git status and an actual CUDA Conv2d operation before creating the run directory (`scripts/gradient_smoke.py:main`). For each model it reset seed, used default model initialization and **correct** temporal order when applicable, then executed one train batch: forward → CE → one backward → gradient checks → one Adam step → parameter/state checks → one no-grad val forward → temporary safe checkpoint/strict restore (`scripts/gradient_smoke.py:smoke_one`). No historical or external weights were loaded.

## Per-model measured results

Counts below are parameter **tensors** with nonzero gradients; all zero-gradient and no-gradient tensor counts were 0 in this batch. `max Δ` is the largest absolute parameter change after exactly one Adam step, not a performance metric. Values are from `reports/gradient_smoke_results.json:models`.

| Model | Train CE | Val CE | Grad norm | Nonzero grad tensors | Steps | Max Δ | Checkpoint | Status |
|---|---:|---:|---:|---:|---:|---:|---|---|
| DWPar | 1.751837 | 1.609951 | 19.465 | 41 | 1 | 0.000100017 | exact, removed | PASS |
| STPar | 1.676408 | 1.611519 | 9.696 | 51 | 1 | 0.000100017 | exact, removed | PASS |
| IDWPar_100 | 1.711789 | 1.608631 | 19.607 | 59 | 1 | 0.000100017 | exact, removed | PASS |
| IDWPar_075 | 1.552632 | 1.608680 | 16.138 | 59 | 1 | 0.000100017 | exact, removed | PASS |
| IDWPar_050 | 1.720145 | 1.608856 | 14.287 | 59 | 1 | 0.000100017 | exact, removed | PASS |
| ISTPar_100 | 1.625559 | 1.607213 | 8.541 | 69 | 1 | 0.000100017 | exact, removed | PASS |
| ISTPar_075 | 1.555295 | 1.608799 | 8.155 | 69 | 1 | 0.000100017 | exact, removed | PASS |
| ISTPar_050 | 1.522380 | 1.608441 | 6.775 | 69 | 1 | 0.000100017 | exact, removed | PASS |
| CANet | 1.622002 | 1.622569 | 0.067 | 10 | 1 | 0.000100002 | exact, removed | PASS |
| EfficientNetB0 | 1.718954 | 1.609438 | 530.533 | 213 | 1 | 0.000100017 | exact, removed | PASS |
| MobileNetV3Small | 1.622834 | 1.609438 | 14.777 | 142 | 1 | 0.000100017 | exact, removed | PASS |

All train/val logits returned through `forward_logits()` were finite `[5,5]`: that Round 18 adapter rejects any nonfinite element before returning (`18_independent_training_pipeline/models/forward_adapters.py:18-27`; `scripts/gradient_smoke.py:84,132`). The archived JSON records logits **shapes**, not a separate finite flag, and no NaN/Inf fault-injection test was run; see `ROUND19_ARCHIVE_SUPPLEMENTAL_REVIEW.md`. Losses were finite scalars, gradients and post-step parameters/Adam states finite, at least one nonzero gradient and parameter change per model, and every saved state matched restored state exactly (`reports/gradient_smoke_results.json:models`). The model loop ran from `2026-11-28T07:36:33.283299Z` to `07:36:35.404369Z`, about **2.12 s** excluding earlier prechecks and filesystem enumeration (`outputs/runs/r19-gradient-20261128-153557/run_meta.json`). Peak PyTorch CUDA allocated memory across models was **114,623,488 bytes (109.31 MiB)**; this is not total GPU VRAM or full-epoch memory (`reports/gradient_smoke_results.json:models`).

## Console warning and exit status

The PowerShell wrapper returned **exit code 1** although the script wrote PASS results and all 11 per-model records, with an empty temporary checkpoint directory. The console emitted a cuBLAS nondeterminism warning during the first backward because Round 18 `seed_all()` enables deterministic algorithms with `warn_only=True` without setting `CUBLAS_WORKSPACE_CONFIG`; see `reports/GRADIENT_EXECUTION_LOG.md` and `18_independent_training_pipeline/pipeline/reproducibility.py:13-26`. A separate benign Python command writing only stderr, passed through the **same PowerShell `2>&1 | Tee-Object; if ($LASTEXITCODE -ne 0) ...` shape**, also returned shell code 1 with a successful child. Thus the shell status is a warning/PowerShell-wrapper artifact supported by a non-model reproduction, but the original child exit code was not separately captured. No model was retried. Future controlled runs should capture native exit code explicitly and set/document the cuBLAS workspace before CUDA initialization; this round does not silently alter the audited source or rerun steps.

This is a one-batch training-engineering diagnostic. The CE values are not accuracy, macro-F1, generalization, convergence or formal model selection. `test_pixels_read=false`; no epoch, historical weight, test inference or formal checkpoint was used (`reports/gradient_smoke_results.json`).
