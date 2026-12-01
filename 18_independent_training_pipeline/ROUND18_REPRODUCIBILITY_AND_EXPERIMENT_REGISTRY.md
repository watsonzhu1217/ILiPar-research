# Round 18 reproducibility and experiment registry

## Fixed identity

Every future experiment must bind the exact code commit, historical model-source SHA, dataset run ID, protocol version/SHA, manifest SHA, explicit class mapping and input transform (`configs/model_registry.json`; `pipeline/constants.py`; `configs/training_config_template.json`; `pipeline/checkpoint.py:11-30`). The seven historical source files and hashes are listed in `source_sha256_manifest.csv` and verified by `scripts/generate_source_manifest.py`.

`experiment_registry_template.csv` is **header only**; it does not claim a model has trained. The current status is `PIPELINE_VALIDATION_ONLY` (`reports/preflight_results.json`, `ROUND18_FINAL_SUMMARY.md`). Future records should give a unique experiment ID, model variant and temporal mode, seed, optimizer/learning rate/batch/epochs, selection metric, best epoch, checkpoint hash, device, environment and status. Historical and correct temporal order must receive separate IDs (`models/forward_adapters.py:6-16`, `configs/model_registry.json:temporal_modes`).

## Randomness and environment

`pipeline/reproducibility.py:13-33` seeds Python, NumPy, PyTorch CPU/CUDA and a DataLoader generator; `seed_worker()` derives each worker's NumPy/Python seed from PyTorch. It sets cuDNN benchmark false, cuDNN deterministic true and deterministic algorithms in warn-only mode. `environment_record()` logs Python, Torch, torchvision, NumPy, CUDA, GPU, OS, process ID and determinism flags (`pipeline/reproducibility.py:35-45`). A fixed seed and warn-only deterministic setting do **not** prove bitwise reproducibility on all GPU kernels; future runs must record any warnings and repeatability evidence.

## Model selection and checkpoint

Future validation is unshuffled and uses macro-F1 for selection; metrics include confusion matrix and per-class precision, recall and F1 (`pipeline/data_io.py:47-63`; `pipeline/metrics.py:8-28`; `pipeline/trainer.py:117-139`). There is no AUROC calculation in the candidate; no AUROC claim is made.

`save_checkpoint()` validates metadata, writes a temporary file in the target directory and exposes it with `os.link()` only if the final name is absent. `load_checkpoint()` uses `torch.load(weights_only=True)` and `model.load_state_dict(strict=True)` (`pipeline/checkpoint.py:19-57`). These mechanics passed a synthetic temporary-directory roundtrip; formal checkpoint creation did not occur (`tests/test_pipeline.py:test_checkpoint_atomic_strict_roundtrip_in_tempdir`, `reports/unit_test_results.json`). The future trainer stores model/dataset/transform/temporal/seed/config/environment/Git identity and best-val metric (`pipeline/trainer.py:123-138`).

## Fair comparison rule

Use the same v1.0 train/val/test split, class mapping, native 9×9 ToTensor input, selection metric and explicit temporal mode for each registered candidate (`pipeline/constants.py`, `pipeline/data_io.py`, `configs/model_registry.json`). Pre-register research choices still null in `configs/training_config_template.json`, including budget, optimization, initialization and stopping. EfficientNet/MobileNet historical 224×224 preprocessing, other image normalization and historical temporal reshape are separate experiments (`17_model_source_training_audit/ROUND17_BASELINE_AUDIT.md:11-13`; `models/forward_adapters.py:6-16`). STPar versus ISTPar is not a single-factor recurrent-unit comparison (`17_model_source_training_audit/ROUND17_MODEL_ARCHITECTURE_AUDIT.md:22-26`). Adjacent windows are time-correlated; future intervals need time-block resampling, not independent-image binomial assumptions (`09_protocol_feasibility/EVALUATION_PROTOCOL_CANDIDATES.md`).
