# Round 20 test and bounded runtime report

| Check | Result | Evidence |
| --- | --- | --- |
| Final CPU unit suite | 31 run, 31 pass, 0 failure/error/skip | `reports/unit_test_results.json`; command `.venv-ilipar-dw/Scripts/python.exe -B 20_training_protocol_hardening/scripts/run_unit_tests.py --output 20_training_protocol_hardening/outputs/unit-test-final-a.json` |
| Static proposal/model identity | PASS; 11 historical source SHA checks; proposal unapproved | ignored `outputs/protocol-audit-final-a.json`; `scripts/run_protocol_audit.py` |
| Synthetic tiny-model continuous/interrupted resume | PASS; 11 equivalence and marker checks | `reports/synthetic_resume_equivalence.json`; `scripts/run_synthetic_integration.py` |
| Strict CUDA 11-model finite and exact-repeat probe | PASS 11/11, two passes/model, zero official-model optimizer steps | `reports/determinism_probe_results.json`; `scripts/run_determinism_probe.py`, `scripts/determinism_worker.py` |
| Fixed Train/Val loader, normal Windows process | PASS; 0/2/4 workers, 6 five-image batches | ignored `outputs/r20-loader-normal-20261128-182024/loader_probe.json`; `scripts/run_loader_probe.py` |

The fixed image list is the SHA-guarded Round 19 Train/Val manifest (`19_training_chain_validation/reports/fixed_sample_manifest.json`); the loader checked the PNG SHA and class order before reading. The 0-worker sandbox attempt passed two five-image batches, then 2-worker process setup failed with `PermissionError: [WinError 5]` at Windows `multiprocessing.connection.Pipe`, before the corresponding batch read (`outputs/r20-loader-20261128-181958/loader_probe.json`). A **new** run ID under normal Windows permissions passed workers 0, 2 and 4 for Train and Val; the first failure artifact was retained. The normal command used `--max-workers 4` and the exact source commit as in the ignored JSON. This is only a small Windows worker compatibility check, not a throughput benchmark. No Test DataLoader was created and no Test pixel was read.

All Round 20 model inputs were synthetic random tensors; they do not represent a formal data epoch. The 31 tests include explicit NaN/Inf logits, loss, gradient and parameter rejection; metric known answers; configuration authorization refusal; checkpoint/RNG safety; scheduler and launcher behavior. The source parser accepted all 21 Round 20 Python files and the tracked JSON files parsed successfully. Frozen protocol, historical model files, full dataset, CSV/TSV and weights were not changed. Formal model training, Test metrics and model-selection comparisons were not run.
