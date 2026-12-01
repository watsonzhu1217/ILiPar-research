# Round 26-A operator and user decision checklist

This is a future-start checklist, **not permission to launch**. Frozen identity and current observations: `ROUND26A_STARTUP_READINESS_REPORT.md`; proposed protocol: `20_training_protocol_hardening/configs/training_protocol_proposal.json`.

## Human research decisions still open

- [ ] Approve or reject all **39** tasks (11 main + 2 controls × three seeds), with C2/C4 treatment results reused from the main matrix.
- [ ] Confirm seeds `20261128`, `20261129`, `20261130` and paired initialization/data order.
- [ ] Confirm batch 16, Adam 1e-4, weight decay 0, unweighted CE, 30-epoch maximum, patience 8/min_delta 1e-4, Val macro-F1, no scheduler, FP32, workers 0, pin_memory false.
- [ ] Accept an evidence-limited multi-day-to-multi-week serial runtime and local disk budget; decide whether a separately scoped throughput measurement is needed before approving all tasks.
- [ ] Accept per-epoch local Last/Best checkpoints and **no offsite backup**; define the human response to disk failure/power loss.
- [ ] Decide which preregistered sensitivity studies (Train-only class weights, scheduler, loader variants) remain deferred. Do not silently add arms to the 39-task matrix.
- [ ] Approve Val-only Best selection, per-seed reporting, per-class metrics/confusion matrix and time-block-aware intervals; keep Test pixels and model selection separate.
- [ ] Plan a later, independent Test authorization after all model settings and checkpoints are fixed. No Test DataLoader now.

## Operational checks immediately before any later approved run

- [ ] Confirm current full Git SHA, reviewed branch/tag, clean worktree, protected model/protocol/manifest SHAs and exact proposal SHA. Prepare a separate approval record bound to that final SHA; keep it untracked and Git ignored. The current proposal remains unauthorized.
- [ ] Confirm AC power at runtime, and review Windows sleep, hibernate and lid/thermal policies. Codex/session closure does not stop a separately launched background process; Windows sleep, hibernate, shutdown or power loss **does** stop computation.
- [ ] Recheck GPU availability/VRAM, free space on the actual `training_runs/` volume, and the 6 GiB minimum. Ensure no matrix ID or output directory is reused.
- [ ] Start only through the reviewed background entry after explicit authorization; use `matrix_control.py status` for task/seed/epoch/batch/heartbeat, `pause` for safe epoch-boundary stopping, and `resume` only after verifying locks and committed Last.
- [ ] After a crash, resume from the latest complete committed epoch only; an unfinished epoch may repeat. If Manager exits while Worker remains alive and holds the task lock, **do not** launch a second Worker. Wait and inspect attempt/heartbeat/lock before recovery.
- [ ] FAILED needs a new attempt-bound human retry approval. A corrupt/identity-mismatched checkpoint must be rejected. No automatic offsite backup or infinite retry exists.

Current Round 26-A action: do not create authorization, do not launch the 39 tasks, do not read Test PNGs. Await user and ChatGPT review.
