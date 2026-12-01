# Round 20 checkpoint and resume validation

## Evidence and boundary

- Source commit: `9ba3ffb152b54e9bb6f31f66d70170befc60fb8b` (parent `8f6f360dd685a1f03aac6a151b769aa92e9d454f`). The source commit was pushed and its branch SHA independently read through the authenticated GitHub interface before runtime probes.
- Command: `.venv-ilipar-dw/Scripts/python.exe -B 20_training_protocol_hardening/scripts/run_synthetic_integration.py --source-sha 9ba3ffb152b54e9bb6f31f66d70170befc60fb8b`.
- Archived small evidence: `reports/synthetic_resume_equivalence.json`. Full temporary training artifacts were created by `tempfile.TemporaryDirectory()` and removed on exit; `temporary_directory_cleaned_after_context=true`. Only `SyntheticTinyNet` and in-memory tagged synthetic data entered the training loop (`r20/synthetic_data.py`, `r20/trainer.py:run_synthetic_training`). No official model received an optimizer step; no official PNG or Test pixel was read.

## Observed result

`status=PASS`. Continuous two-epoch execution and one-epoch controlled interruption followed by exact Last-checkpoint resume agreed on model state, Adam state, scheduler state, Python/NumPy/Torch/DataLoader RNG state, second-epoch data order, loss and learning rates. Both completion paths produced `COMPLETE.json` and removed `INCOMPLETE`. A separate injected failure preserved `INCOMPLETE` and `failure.json` without `COMPLETE.json`. Best and Last checkpoints were stored separately. The 11 Boolean checks and their exact values are in `reports/synthetic_resume_equivalence.json`.

`r20/checkpoint.py:save_checkpoint` uses a unique path and atomic publication; `load_checkpoint` checks the expected SHA before `torch.load(weights_only=True)` and validates run identity. `r20/trainer.py:run_synthetic_training` restores the model with `strict=True`, optimizer, scheduler, EarlyStopping and RNG, and resumes only at the next complete epoch from the logged Last checkpoint. `tests/test_checkpoint.py`, `tests/test_reproducibility.py` and `tests/test_trainer.py` cover identity mismatches, corrupted bytes, overwrite refusal, strict restoration and invalid nonfinite states. The final unit run passed 31/31 tests (`reports/unit_test_results.json`).

This demonstrates the guarded synthetic CPU pathway. It does not establish long-run checkpoint compatibility, full-dataset epoch throughput or formal-model convergence. Formal training remains unauthorized.
