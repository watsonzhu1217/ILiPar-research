# Round 25-A — implementation and validation

## Changes

- New `24_formal_training_engine/engine/attempts.py`: immutable start/final records and mutable latest pointer; attempt-bound one-use retry approval.
- Updated `engine/matrix_manager.py`: lock-first restart reconciliation, early-failure registration, native child exit recording, and Train/Val integrity preflight before every matrix start. `status()` can show FAILED even when no run_state exists.
- New `engine/environment.py` and changes to `engine/checkpoints.py`/`engine/worker.py`: strict run_meta/Last environment comparison and seed-neutral matrix fingerprint. Environment drift does not mutate historical run state.
- New `engine/data_integrity.py`: read-only per-PNG Train/Val integrity gate; split-only Test manifest skip.
- Updated `24_formal_training_engine/README.md` to describe the current Stage A/B/C and Round 25-A status. Historical Round 24 reports and Round 18–22 source remain unchanged.

## Actual validation

| Scope | Result | Evidence |
| --- | --- | --- |
| Round 25-A CPU synthetic | 11/11 passed, including early failure ledger, retry one-use binding, live lock, manager-death reconciliation, environment drift, dual best semantics and Test protection | `tests/test_round25a.py`, `reports/unit_regression.log` |
| Round 24-A CPU regression | 28/28 passed without editing historical tests | `reports/unit_regression.log` |
| Round 24-B CUDA/Windows regression | 8/8 groups passed on the final fresh synthetic run | Ignored `24_formal_training_engine/outputs/stage-b-20261130-004516/`, SHA in `reports/round25a_results.json` |
| Round 24-C Windows I/O regression | 4/4 passed | `reports/unit_regression.log` |
| Real Train/Val read-only integrity | 408,461 PNGs verified; ten class counts exact; 101,374 Test lines skipped by split only | `reports/train_val_integrity.json` |

Protected files and their SHA-256 values are recorded in `reports/round25a_results.json`; each matches the specified starting commit. The Round 20 proposal, Round 22 registry, v1.0 protocol, Round 18/19/20/21 source and Round 24 policy were not edited. `training_authorized=false` remains in force.

## Limitations and decision

The task-level failure tests use injected synthetic child exits; they do not reproduce a real authorized formal model import or CUDA failure. The full matrix of 39 jobs was not launched. The environment drift tests use synthetic metadata and a synthetic run; they establish rejection behavior, not cross-driver numerical reproducibility. Existing Stage B/C evidence remains valid but is not a formal training result.

**CONDITIONAL GO for Round 25-B independent integration review only.** The P0 early-failure registration path is now represented by a ledger and synthetic tests; the reviewer should inspect manager-crash timing windows and the one-use retry transition before any formal authorization. No formal training is authorized or started.
