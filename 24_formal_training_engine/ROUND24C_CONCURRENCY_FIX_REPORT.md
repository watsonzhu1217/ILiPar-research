# Round 24-C — Windows mutable-state concurrency fix

## Baseline and root cause

Starting branch `research/22-paper-claim-experiment-matrix`, commit `24cf6bcfd28e641ed93d756d35411cf4ae4b60b8`, clean before edits. Round 24-B retained a real `PermissionError: [WinError 5]` in `outputs/stage-b-20261129-180852/windows_background/logs/SYNTH-BG-A.stderr.log`: a reader held `heartbeat.json` while `engine/common.py` called `os.replace()` without retry. The formal worker writes the same file through `engine/worker.py::_heartbeat()`; `engine/matrix_manager.py::status()` reads it. Windows sharing rules can reject replacement during a short reader open. The earlier final Stage B pass reduced observation frequency, leaving the mechanism unresolved.

## Code change

- `engine/common.py::_windows_io()` now retries only Windows `winerror` 5 (access denied), 32 (sharing violation), and 33 (lock violation), at most eight retries after the first attempt. Bounded backoff begins at 2 ms and caps at 50 ms. All other errors and exhausted retries are raised unchanged.
- `read_json()` applies the same transient-error policy to file opening/reading. Invalid JSON remains a hard error. `replace_json()` still writes and fsyncs a same-directory pending file, then atomically publishes it with `os.replace()`. It retries that publish, and its `finally` removes a failed pending file with the same bounded policy. Checkpoint files, SHA checks, epoch commit order, and completion semantics were not changed.
- `io_retry_stats()` exposes per-process read/replace/cleanup retry counters. `engine/matrix_manager.py::status()` includes those counters in formal status output. Existing status fields remain present.
- `stage_b/synthetic_cuda_worker.py` adds a test-only heartbeat burst option and reports retry counters; default behavior remains one write per heartbeat. This does not change a formal model or dataset.

## Mutable-state scope

All JSON state written via `replace_json()` benefits from the same guarded primitive: `heartbeat.json` in the formal worker, `matrix_state.json` and recovered `run_state.json` in the manager, and `run_state.json`/`PAUSED.json` in the checkpoint and worker paths. Their readers use `read_json()`. Immutable epoch records, committed checkpoint payloads and SHA-addressed artifacts retain their prior write-once and verification behavior. `retry_approval.json` is a separate one-time rename and was not changed.

## Verification and limits

The four forced I/O tests passed: a real Windows open-reader/write-replace conflict, injected transient read failures, exhausted-retry failure with pending cleanup, and immediate rejection of a non-transient error. Real conflict produced a retry and final parseable JSON; the test process recorded read retries 2 and replace retries 13 (including deliberate exhaustion). See `stage_b/ROUND24C_IO_TEST.log` and `stage_b/test_round24c_io.py`.

The final qualifying status stress and eight Round 24-B regressions passed; see [stress report](ROUND24C_STRESS_TEST_REPORT.md) and [machine results](stage_b/ROUND24C_RESULTS.json). The final 3,830-query stress recorded one successful writer retry; the forced conflict test separately verifies retry exhaustion and cleanup. The original WinError 5 did not recur in the passing runs. A prior 120-second stress attempt had one status command error whose traceback was truncated by the initial PowerShell harness; its cause is unresolved and is preserved as a review risk. These results do not prove all future conflicts are prevented, nor do they authorize formal training.

No real PNG, formal Train/Val DataLoader, Test data, historical model or weight was opened. No formal authorization was created. Round 18/20/21 implementations, the training proposal and the Round 22 ablation registry remained byte-identical to starting HEAD; their SHA-256 values are in `ROUND24C_RESULTS.json`.

## Decision

**GO for independent Stage C engineering review only.** The final stress, forced-conflict tests and eight-group regression pass the defined synthetic checks. The prior single status-command error lacks a full traceback and remains a stated limitation. This is **not** approval to run the 39 formal training jobs; `engine_policy.json` still has `training_authorized=false`, and no formal authorization record was created.
