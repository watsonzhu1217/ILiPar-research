# Round 20 deterministic CUDA and process launcher

## Command and environment

Source commit: `9ba3ffb152b54e9bb6f31f66d70170befc60fb8b`. After its remote SHA was verified, the torch-free parent command was:

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B 20_training_protocol_hardening\scripts\run_determinism_probe.py --source-sha 9ba3ffb152b54e9bb6f31f66d70170befc60fb8b --run-id r20-cuda-20261128-181946
```

`r20/launcher.py:launch` created the new ignored run directory, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `PYTHONHASHSEED=20261128` **before** starting `scripts/determinism_worker.py`, and captured separate stdout/stderr plus the native child exit code. In the child, `r20/reproducibility.py:seed_strict` enabled deterministic algorithms with `warn_only=False`, cuDNN deterministic mode, `benchmark=False`, and disabled matmul/cuDNN TF32 before CUDA model work. The recorded environment was Python 3.11.9, PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, CUDA runtime 12.8, driver 573.22, NVIDIA GeForce RTX 5060 Laptop GPU; see `reports/determinism_probe_results.json:environment`.

## Actual observation

All 11 SHA-registered models completed two same-seed synthetic `[2,3,9,9]` CUDA forward/backward passes with finite `[2,5]` logits, finite loss and nonzero finite gradients. Exact input, logits, loss and per-parameter gradient tensors matched between repeats for every model (`reports/determinism_probe_results.json:models`). No optimizer was constructed or stepped. The largest per-model `torch.cuda.max_memory_allocated` was 117,725,696 bytes; the Windows worker peak working set was 1,528,217,600 bytes. These are bounded probe measurements, not full-epoch resource estimates.

The ignored `outputs/r20-cuda-20261128-181946/launch_meta.json` records `status=PASS`, native return code `0`, launcher exit code `0`, elapsed 6.374 seconds, 1,094 stdout bytes and 0 stderr bytes. `tests/test_launcher.py` separately checks nonzero child exits, abrupt crashes, stderr-only success and missing outputs. The native return code is no longer inferred from PowerShell's stderr display. Strict CUDA passing on this finite synthetic input does not prove deterministic full training across all future operations, hardware or software versions.
