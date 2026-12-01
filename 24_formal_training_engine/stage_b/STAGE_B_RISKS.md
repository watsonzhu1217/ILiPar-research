# Round 24-B unresolved risks

1. **Windows heartbeat contention — blocker.** The synthetic worker failed with `PermissionError: [WinError 5]` when `engine/common.py:71` replaced `heartbeat.json` during frequent reads. The formal worker writes through the same function at `engine/worker.py:89-98`, while status reads the file at `engine/matrix_manager.py:63`. The final test passed under less frequent observation; no formal-code fix was made. Formal training readiness remains NO-GO until this behavior is addressed and tested under concurrent status polling.
2. **Formal entrypoint not executed.** `engine/matrix_manager.py:102-104` requires a separate authorization record. Stage B used `synthetic_background_manager.py` and mocked that gate only inside a synthetic file-control test. The formal 39-job matrix and its launcher were not tested end to end.
3. **Limited scale.** TinyNet, 20 in-memory training samples, 10 validation samples, 3 epochs, one CUDA GPU and two serial background tasks are not a proxy for full model memory, throughput, multi-day stability or statistical reproducibility across hardware.
4. **Windows process semantics.** The original launcher PowerShell process exited and a new shell queried the manager PID. This verifies independent process lifetime in the observed session; it does not test logoff, restart, sleep or power loss.
5. **RNG comparison scope.** Exact epoch trajectory equality was observed on this one machine and software stack. It does not claim bitwise equivalence after changing PyTorch, driver, GPU or data loader worker count.

All failure artifacts and the passing run remain under `24_formal_training_engine/outputs/`, excluded from Git. No offsite backup was added.
