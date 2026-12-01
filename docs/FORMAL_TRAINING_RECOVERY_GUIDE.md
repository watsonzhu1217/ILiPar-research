# Formal training recovery guide — integrated engineering version

No formal matrix exists yet. These are the reviewed state and operator steps for a future separately authorized run; use synthetic test evidence in `25_formal_training_integration/` for engineering validation. The `formal-training-v1.0` tag freezes code only; it does not authorize training.

## Locate and inspect

`training_runs/<matrix_id>/` is the single formal state root. `matrix_control.py status --matrix-id <matrix_id>` reports task, model, seed, epoch/batch progress, attempt state, heartbeat and last committed checkpoint. Synthetic histories remain under `24_formal_training_engine/outputs/`, with the explicit `--synthetic-output-root` read-only status option.

An old manager PID alone does not establish whether a worker is alive. Inspect the status output, heartbeat, latest attempt and OS task lock together. If the manager exits while a worker still holds the lock, the worker can finish its committed epoch; a second manager must not start a second worker. The current engine does not automatically attach a new supervisor to that live worker. Wait for the worker to exit and verify the committed state before relaunch.

## Pause and resume

`pause` creates a file request. The worker commits the current epoch transaction and exits to `PAUSED`; it does not save mid-batch. After the lock is free and the separate authorization still matches the exact code/config identity, `resume` starts a new manager. The next epoch is derived from the last **committed** Last checkpoint; an unfinished epoch may run again. Completed tasks are skipped.

## Failure handling

`FAILED` does not auto-retry. Inspect `failure.json`, attempt ledger, run state and checkpoint SHA before any new approval. The retry approval is one-time and bound to the failed attempt, code SHA and config SHA. Environment drift must report an effective failed status while preserving the historical run state and Last checkpoint. A corrupt checkpoint, SHA mismatch, wrong identity or changed Python/CUDA/GPU environment must be rejected, never silently replaced. Keep all original evidence and do not reset or overwrite a run directory.

The worker launch handshake uses an attempt ID and task OS lock. A stale worker must recheck latest attempt, status, experiment identity and source/config SHA after obtaining the lock, before importing the training worker or Torch. This protects crash windows around process launch and PID publication. Round 25-B's synthetic process tests cover the integration, while real formal training remains untested and unauthorized.

## Storage and Git boundary

Formal Last/Best and epoch records stay under `training_runs/<matrix_id>/runs/<experiment_id>/`; matrix logs, PID, attempts and control files stay under `training_runs/<matrix_id>/`. The whole root is ignored by Git. `24_formal_training_engine/outputs/` retains old synthetic test files. Do not move old files, merge two partial runs, manually mark COMPLETE, or upload checkpoints. There is no offsite backup mechanism in this engineering version.
