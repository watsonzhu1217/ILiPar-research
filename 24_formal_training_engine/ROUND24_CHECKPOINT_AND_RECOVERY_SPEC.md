# Round 24-A checkpoint and recovery specification

Round 24 uses `ILiPar-R24-1` in `engine/checkpoints.py`; it does **not** change Round 20 `FORMAT_VERSION`. Every checkpoint is published through a same-directory temporary file, flush/fsync and exclusive hard link. An existing destination is never overwritten. Each immutable file is referenced by relative path, byte count and SHA-256. Loading first checks SHA and identity, then uses `torch.load(..., map_location="cpu", weights_only=True)`; model restoration uses `strict=True`. Metadata is checked before serialization to exclude unsupported custom Python objects from weights-only loading.

## Epoch transaction order

`engine/checkpoints.py:commit_epoch()` accepts only the next sequential completed epoch. The worker calls it after Train, Val, scheduler step and EarlyStopping update. It publishes:

1. Immutable Last checkpoint, containing model, Adam, scheduler, EarlyStopping, Python/NumPy/Torch CPU/all CUDA/DataLoader-generator RNG, completed epoch, best epoch/metric, full identity, full proposal and environment.
2. New immutable Best **only** if Val macro-F1 is strictly greater than the preceding best. Best contains model weights, epoch/metric, full identity/config/environment, and no Adam/RNG state. An older Best stays in place until the new transaction commits.
3. Immutable per-epoch JSON record.
4. Immutable epoch commit JSON with Last/Best/epoch SHA refs, predecessor commit ref, run metadata SHA, full identity and config SHA.
5. Atomic replacement of `run_state.json`; this is the commit point.
6. Only then, pruning of old Last files to the latest two and old Best files to the current Best.

An orphan Last, Best, epoch JSON or commit JSON created before step 5 is **not** an accepted completed epoch. Recovery follows the head commit in `run_state.json`, verifies each retained Last, current Best, all epoch JSON and commit chain SHA/identity/config, and resumes from the next epoch. Old pruned Last payloads are represented by immutable commit SHA records. The `INCOMPLETE` marker remains until `mark_complete()` has verified the committed state and written `COMPLETE.json`; only then is it removed. `reconcile_complete()` handles a crash after a valid completion marker but before the final state/marker cleanup.

For sudden process death, OS locks release and a restarted manager marks an unlocked `RUNNING` task `INTERRUPTED`; the worker verifies the latest committed Last and repeats any unfinished epoch. For a Python exception, `failure.json` is kept and the whole matrix stops. Retrying a FAILED task needs an explicit `retry-failed` approval; no automatic retry or checkpoint substitution occurs. A wrong SHA, identity, proposal or state chain is a hard error. Failed and orphan files are retained for audit.

## Stage A evidence and limits

`tests/test_stage_a.py` used only a tiny CPU `nn.Linear` with synthetic tensors to exercise Adam/scheduler/RNG restoration, strict state loading, cross-process safe load, SHA rejection, interruption at Last and commit publication, two-Last/current-Best retention, and completion marker rules. This **does not** validate CUDA serialization, formal model training, long Windows background operation, actual dataset throughput, or model convergence. These require separate Stage B review/authorization. No formal model optimizer was created or stepped in Stage A.
