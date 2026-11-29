# Round 24-A: independent formal training engine

Current status (2026-11-30): **Stage A CPU synthetic tests passed; Stage B CUDA/Windows synthetic tests passed; Round 24-C Windows concurrency hardening passed independent review. Round 25-A engineering audit is underway. Formal training is not authorized.** The inherited Round 20 proposal remains `PROPOSAL_ONLY` with `training_authorized=false`; the Round 22 ablation registry remains `SYNTHETIC_PREFLIGHT_ONLY`.

## Layout

- `configs/engine_policy.json`: independent Round 24 engine policy and SHA binding to the unchanged Round 20 proposal.
- `engine/common.py`: 39-task matrix, source checks, Git/authorization gate, disk budget, atomic JSON and cross-platform locks.
- `engine/checkpoints.py`: independent `ILiPar-R24-1` Last/Best format, exclusive atomic publication, SHA-checked safe load and committed epoch chain.
- `engine/worker.py`: future authorized single-task CUDA worker, strict Train/Val path, paired C2/C4 initialization, checkpoint/recovery and epoch heartbeat.
- `engine/matrix_manager.py`: torch-free serial child manager, pause/status/resume/retry-failed and interrupted-task recognition.
- `scripts/run_matrix.py`: plan-only by default; formal execution requires separate approval plus `--confirm-formal-training --execute`.
- `scripts/train_worker.py`: independently repeats the authorization gate **before importing Torch**.
- `scripts/matrix_control.py`: file-based `pause`, `status`, `resume`, `retry-failed`.
- `scripts/start_matrix_background.ps1`: hidden detached Windows manager with separate stdout/stderr and PID.
- `tests/test_stage_a.py`: CPU synthetic tests; no official model optimizer or real data loader.
- `reports/stage_a_results.json`: 28 tests, all 39 initial state SHA values, paired identities and historical SHA checks.

## Safe Stage A commands

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B -m unittest discover -s '24_formal_training_engine/tests' -p 'test_*.py' -v
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '24_formal_training_engine/scripts/run_stage_a.py' --output '24_formal_training_engine/reports/stage_a_results.json'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '24_formal_training_engine/scripts/run_matrix.py'
```

The result path is exclusive: reruns need a new path. `run_matrix.py` without formal flags only prints the 39-task plan and disk estimate. The ignored `outputs/` directory is reserved for future explicitly approved runs and is not part of Stage A evidence.

## Formal execution gate

There is **no approval record in this repository**. A future user-approved record must bind `scope=ROUND24_FORMAL_TRAINING`, `status=APPROVED`, `training_authorized=true`, the unmodified proposal SHA, exact reviewed Git commit/branch and an authorizing person. The entry points additionally require a clean worktree, explicit CLI confirmation, source and frozen-data checks, and a CUDA-only deterministic child environment. The Stage A result does not grant this approval. See `ROUND24_DESIGN_AND_ARCHITECTURE.md` and `ROUND24_CHECKPOINT_AND_RECOVERY_SPEC.md` before any future authorization decision.
