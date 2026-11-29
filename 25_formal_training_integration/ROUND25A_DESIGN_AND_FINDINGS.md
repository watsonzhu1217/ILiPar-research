# Round 25-A — design and findings

Baseline: `research/22-paper-claim-experiment-matrix` at `db35dd174ce5039821146d40501d71ca48cfd78e`; the starting worktree was clean. Formal training remains unauthorized (`24_formal_training_engine/configs/engine_policy.json: training_authorized=false`).

## P0 failure registration

Before this change, `scripts/train_worker.py` could fail before importing `engine.worker.record_failure()`, and `record_failure()` returned without writing when `run_state.json` did not exist. `engine/matrix_manager.py::_task_status()` then treated the task as PLANNED, while `retry-failed` required a FAILED run_state. This combination allowed an early failed task to lack an actionable failure identity.

`engine/attempts.py` now keeps a task-level attempt outside `runs/`. The manager publishes a RUNNING attempt before `Popen`, fills its PID and log paths immediately after spawn, and records native exit, completion time and terminal state. A manager restart checks the worker OS lock **for every non-complete task** before launching. If the old worker still holds it, the restart refuses another worker. With the lock free, a verified COMPLETE marker wins; an absent run_state after a started attempt becomes FAILED, not PLANNED. Existing committed RUNNING work becomes INTERRUPTED for safe checkpoint recovery. Explicit retry approval is bound to the failed attempt ID, code commit and proposal SHA, and is renamed to a one-use consumption record before a replacement attempt.

The existing Round 24-A and 24-B synthetic retry fixtures retain a narrowly scoped compatibility path. A formal run carries an experiment identity and must use the attempt ledger. No authorization gate was relaxed.

## Environment identity

`engine/environment.py` compares Python, PyTorch, torchvision, NumPy, CUDA, cuDNN, GPU, driver, OS, workspace setting, deterministic/TF32 controls, precision and DataLoader configuration. `engine/checkpoints.py::verify_committed_state()` checks both run_meta and retained Last environment when an expected environment is supplied. `engine/worker.py::run_task()` supplies the current environment for resume and verified-complete reconciliation. A drift exception leaves the historical run_state/checkpoint untouched; the independent attempt ledger can still record the refused attempt.

The matrix fingerprint excludes only `seed` and `PYTHONHASHSEED`, which legitimately differ across the three planned seeds. Same-run resume still compares both exactly. The fingerprint is saved under the matrix directory and checked for each worker.

## Train/Val integrity and Test boundary

`engine/data_integrity.py::verify_train_val()` validates frozen protocol SHA, manifest byte size/SHA, every Train/Val PNG file SHA, RGB 9×9 decoding, pixel SHA, unique identity, ten class counts and extra/missing/wrong-directory files. It enumerates only Train/Val class folders. For Test manifest lines it extracts only the `split` token, then skips JSON parsing; it never forms a Test path or opens a Test PNG. `run_matrix()` invokes this gate before any worker launch on every start or restart.

The actual read-only scan verified 408,461 Train/Val PNGs and skipped 101,374 Test manifest lines by split only; all ten Train/Val counts matched frozen constants. Evidence: `reports/train_val_integrity.json`. A synthetic fixture includes an intentionally malformed Test line after the split token and still passes, confirming no Test label/path parsing.

## Dual best semantics

The historical policies remain unchanged. EarlyStopping resets patience only for `score > early_best + min_delta`; the Best checkpoint updates for any strict `score > checkpoint_best`. With 0.500 then 0.505 and `min_delta=0.010`, EarlyStopping stays at epoch 1 and increments bad_epochs, while the Best checkpoint advances to epoch 2. `tests/test_round25a.py` records this difference; Stage A checkpoint tests cover restoration of Last/Best state.

## Evidence boundary

New Round 25-A CPU synthetic tests, the previous 28 Stage A tests, eight Stage B CUDA/Windows groups and four Stage C I/O tests passed. The early failure phases and manager death paths were exercised with synthetic attempts and injected child exits; an actual authorized formal worker process was not started. The full Train/Val scan was read-only. No formal optimizer step, Test loader, Test PNG read or training authorization occurred.
