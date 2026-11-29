# Round 24-B synthetic validation

Run from the repository root with the existing Python environment:

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '24_formal_training_engine/stage_b/run_stage_b.py'
```

The harness creates a unique, Git-ignored `24_formal_training_engine/outputs/stage-b-*` directory and never opens project images or creates a formal training authorization. `synthetic_cuda_worker.py` performs tiny CUDA optimizer steps only on in-memory tensors. `start_synthetic_background.ps1` launches a synthetic serial manager; it is separate from the formal background launcher. The result exporter prepares a path-sanitized `stage_b_results.json` for review while preserving the raw evidence under `outputs/`.

The current report records an unresolved Windows heartbeat contention. Do not use this harness as authorization to run the formal pipeline.
