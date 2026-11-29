# Round 24-B: CUDA and Windows synthetic engineering validation

**Decision: NO-GO for formal training readiness.** The final isolated synthetic suite passed 8/8 check groups. An earlier retained Windows run produced `PermissionError: [WinError 5]` while atomically replacing `heartbeat.json` during concurrent observation. The formal worker uses the same writer, so this failure needs a focused fix and independent retest before unattended formal training. No formal training authorization was created or used.

## Baseline and scope

- Baseline branch: `research/22-paper-claim-experiment-matrix`; starting commit: `12814f1aa7a09dde4a58f8f6ed373f88076ee108`.
- Only new Stage B files under `24_formal_training_engine/stage_b/` were written. Stage A engine files, historical models, protocol, registry, and data were not modified.
- Command, from repository root: `& '.\.venv-ilipar-dw\Scripts\python.exe' -B '24_formal_training_engine/stage_b/run_stage_b.py'`.
- Successful retained run: `24_formal_training_engine/outputs/stage-b-20261129-181617/` (Git ignored). UTC start `2026-11-29T10:16:17.588593+00:00`; end `2026-11-29T10:17:36.145224+00:00`. The tracked [stage_b_results.json](stage_b_results.json) is a path-sanitized copy; its `retained_raw_result_sha256` is `1a073c3672610a0bf1ff12e3976499241b0dd11e0af3a545e7c9c11b8506cf7e`.
- Hardware/runtime, from `continuous/runs/SYNTH-CUDA/run_meta.json`: Python 3.11.9, PyTorch 2.7.1+cu128, CUDA 12.8, cuDNN 90701, NVIDIA GeForce RTX 5060 Laptop GPU. `CUBLAS_WORKSPACE_CONFIG=:4096:8`; `PYTHONHASHSEED=20261128`; deterministic algorithms and cuDNN deterministic enabled; cuDNN benchmark and both TF32 controls disabled.
- The sole model is `TinyNet` in `synthetic_cuda_worker.py`; all tensors originate from an in-memory deterministic generator. Its Adam `optimizer.step()` is confined to this tiny synthetic model. No real PNG, formal Train/Val DataLoader, Test data, formal model, or formal training authorization was used.

## Executed checks and retained evidence

| Check group | Actual evidence within retained run | Result |
| --- | --- | --- |
| Continuous CUDA training | `continuous/continuous.result.json`, `continuous/runs/SYNTH-CUDA/{run_meta.json,run_state.json,COMPLETE.json}` and three `epoch-*.json` records | PASS: 3 committed epochs, CUDA device count 1, complete marker present. |
| Checkpoint, RNG and interrupted resume | `interrupted/stop_after_epoch_1.result.json`, `interrupted/resume_after_epoch_1.result.json`, its Last/Best and commit chain; JSON key `cuda_checkpoint_and_resume` | PASS: `weights_only=True` checkpoint load, exact Python/NumPy/CPU/CUDA/DataLoader RNG restore, Adam/Scheduler/EarlyStopping state present; all three epoch records equal the continuous run, including batch order, losses, model/Adam/Scheduler/RNG state digests. |
| Abrupt death during epoch 2 | `killed_mid_epoch/kill_during_epoch_2.stderr.log`, `resume_after_kill.result.json`, three epoch records | PASS: native killed-worker exit 1; only epoch 1 had been committed, stale RUNNING was recognized after the OS lock released, and resumed trajectory equaled continuous. The unfinished epoch was repeated. |
| Corrupt and mismatched checkpoints | `integrity_cases/sha_mismatch/` plus JSON key `checkpoint_integrity.rejections` | PASS: corrupted Last, wrong expected SHA, wrong experiment identity and changed config were each rejected. Corruption was injected into a copied synthetic run. |
| OS process lock | `lock_case/contested.lock` and JSON key `cross_process_lock` | PASS: second process exited 1 with `Already locked`; no duplicate owner was admitted. |
| Python failure and explicit retry | `failure_retry/runs/SYNTH-CUDA/failure.json`, `retry_approval_used-*.json`, three child stderr logs and exit codes | PASS: injected exception after epoch 1 committed, default retry denied, synthetic-only explicit retry approval consumed once, then epochs 2–3 completed with the same trajectory. `matrix_manager.approve_failed_retry()` ran against a mocked synthetic task list; no formal matrix or authorization was used. |
| Pause boundary and resume | `pause_at_transaction_boundary/runs/SYNTH-CUDA/PAUSED.json`, commit/epoch record, final COMPLETE | PASS: pause request arrived during epoch 1 train, took effect only after validation and commit; paused marker references that commit. Resume did not duplicate epoch 1. Formal authorization gate was mocked only when exercising the synthetic file-control `resume_request()` API. |
| Detached Windows manager | `windows_background/initial.launcher.stdout.log`, `resume.launcher.stdout.log`, manager and worker logs, state and commit files; JSON key `windows_background_lifetime` | PASS: first PowerShell launcher exited 0; a new PowerShell process observed manager PID 310564 alive (`310564\|RUNNING\|SYNTH-BG-A`). Pause left task B unstarted. After resume, task A had exactly 3 epoch records, task B exactly 3, and all three worker attempts had native exit 0. Manager reached COMPLETE. |

The detached test exited the original launcher PowerShell process before querying from a separate new PowerShell process. It did not rely on the Codex terminal remaining open. The tested manager is the synthetic-only `synthetic_background_manager.py`, using the Stage A `ProcessLock`, status and recovery primitives. The authorization-gated production `run_matrix()` and actual formal worker were **not** run.

## Retained failure evidence and remaining risk

An earlier synthetic attempt at `24_formal_training_engine/outputs/stage-b-20261129-180852/windows_background/` failed while a tight observer read the heartbeat. `logs/SYNTH-BG-A.stderr.log` records `PermissionError: [WinError 5]` at `engine/common.py:71` (`os.replace(pending, path)`). Stage A `engine/worker.py:89-98` uses the same `replace_json()` for its heartbeat, and `engine/matrix_manager.py:63` reads that file for status. This confirms a concurrent-read failure in the synthetic path and a shared code-level risk in formal use; it does **not** prove a formal training run has failed. The final successful suite reduced observer polling and did not change the shared writer. See [STAGE_B_RISKS.md](STAGE_B_RISKS.md).

Two additional failed development attempts are retained under ignored `outputs/stage-b-20261129-181151/` and `outputs/stage-b-20261129-181408/`. They exposed duplicate filenames in the new synthetic manager's exit/result logs during resume. The Stage B manager now uses unique attempt IDs; the final run confirms both attempts are preserved. The initial lock-release check was also made to wait for actual OS release. These changes touched only new Stage B harness code.

## What is implemented versus validated

The 8 passing groups validate the exact synthetic cases and CUDA environment above. They do not validate 39 real model-seed jobs, actual dataset loading, long unattended runtime, formal authorization, real checkpoint sizes, or model accuracy. The Stage A production background script and `run_matrix()` remain code-reviewed only because their real invocation requires formal authorization. The original Stage A implementation remains intact.

**NO-GO:** do not authorize formal training yet. First address the Windows heartbeat read/write contention in a separately reviewed engineering change and rerun its concurrent-status stress case. Then independently review this Stage B evidence and the production authorization/launcher path. Stage B success alone does not grant formal training authorization.
