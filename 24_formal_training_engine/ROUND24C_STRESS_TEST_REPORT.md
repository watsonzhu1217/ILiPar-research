# Round 24-C — synthetic pressure and regression evidence

## Executed commands

From the repository root in the existing `.venv-ilipar-dw` environment:

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '24_formal_training_engine/stage_b/test_round24c_io.py'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '24_formal_training_engine/stage_b/run_round24c_stress.py'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '24_formal_training_engine/stage_b/run_stage_b.py'
```

The stress runner launched four **separate PowerShell processes**; each invoked the formal `24_formal_training_engine/scripts/matrix_control.py status --matrix-id r24c-20261129-233932` 250 times. The synthetic task used the formal matrix task ID `DWPar-20261128` only so `status()` could show its last checkpoint; its run identity explicitly names `Round24StageBTinyNet` and `SYNTHETIC_ONLY`. It did not instantiate or train DWPar. Child environment set `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `PYTHONHASHSEED=20261128` before Torch import. TinyNet used only deterministic in-memory tensors and CUDA.

## Actual results

| Evidence | Result |
| --- | --- |
| Four forced I/O tests | 4 run, 4 pass, 0 failure, 0 error; real Windows write collision, injected read conflicts, bounded failure and pending cleanup verified. |
| Final qualifying stress run `outputs/r24c-20261129-235255/` | 230.847 seconds overall; four readers each queried without deliberate per-query delay for at least 120 seconds; 3,830 valid formal status queries, 0 query errors, 0 worker write errors, reader native exit codes all 0, worker exit 0. |
| Status fields observed | Current model/seed/epoch/batch/heartbeat and last complete checkpoint each seen in all 3,830 valid queries. |
| Retry counters | Final stress: read 0, replace 1, cleanup 0; forced conflict test: read 2, replace 13, cleanup 0. The latter includes 8 deliberate retries before the hard-failure assertion. |
| Final Round 24-B regression `outputs/stage-b-20261129-234214/` | 8/8 check groups passed: continuous CUDA, checkpoint/RNG, mid-epoch kill and recovery, corrupt checkpoint refusal, cross-process lock, Python failure and explicit retry, pause/resume, detached Windows manager. |

Earlier runs remain visible: `outputs/r24c-20261129-233629/` obtained 1,000 valid replies but zero checkpoint observations because queries ended before the first commit; it was marked failed. `outputs/r24c-20261129-233932/` used a 250 ms per-query pause, so it is **not** accepted as qualifying evidence under this task's no-slowdown rule. `outputs/r24c-20261129-234528/` removed that pause and observed 1,000 valid replies and two successful worker write retries, but its query interval was under two minutes. `outputs/r24c-20261129-234828/` kept four fast readers active for 120 seconds and observed 3,805 valid replies, one status command error and one successful worker retry; its PowerShell harness captured only the first traceback line, so the cause of that single command error is **unresolved**. The final qualifying run retained the 120-second fast-reader requirement, preserved full error capture, and observed zero errors. None of the failed or diagnostic runs was overwritten.

Raw stdout/stderr, reader summaries, worker results and checkpoint files remain in the Git-ignored run directories above. Small copies of the four final reader summaries, worker stdout/stderr, the earlier failed reader summary, and a path-sanitized stress result are in `stage_b/round24c_evidence/`; the latter records the original raw result SHA-256. Review hashes and counts are in `stage_b/ROUND24C_RESULTS.json`. No `outputs/` file is staged for Git.

## Interpretation and residual risk

The passing stress confirms the formal status command survived the observed concurrent workload; the forced test confirms retry behavior under actual Windows replacement contention. The one earlier status command error with incomplete traceback remains an explicit limitation and warrants attention in independent review. These runs cannot establish that every possible antivirus, filesystem filter, remote share or power-loss behavior has been exercised. The production 39-model manager and formal optimizer were not run because formal authorization is absent. All training remains unauthorized pending independent review.
