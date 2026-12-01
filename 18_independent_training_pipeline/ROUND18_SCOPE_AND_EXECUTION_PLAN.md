# Round 18 scope and execution record

## Baseline and boundary

- Starting commit: `69b203110c773b1e1163a6a7cfd790e48014c618`; branch: `audit/18-independent-training-pipeline`. The Round 17 architecture and training-chain evidence is in `17_model_source_training_audit/ROUND17_FINAL_SUMMARY.md` and `17_model_source_training_audit/model_registry.csv`.
- This round creates only `18_independent_training_pipeline/` and appends the two permitted project-control records. Historical `LiPar-main/`, `LiPar-main_new/`, frozen data, PNG, manifests, weights and protocol are untouched. New source loading is SHA-guarded in `pipeline/model_factory.py:18-30`.
- No epoch, `backward()`, `optimizer.step()`, formal checkpoint or test-image inference was run. The future training loop is present in `pipeline/trainer.py:70-144` but its public entry is guarded at `pipeline/trainer.py:24-68`; the supplied template has `training_authorized=false` and null research fields (`configs/training_config_template.json`). Actual validation counters are in `reports/preflight_results.json`.

## Work completed

1. Bound the official run, protocol, manifest and five-class order in `pipeline/constants.py`; verified the on-disk protocol and streamed manifest hash in `pipeline/data_io.py:66-101` and `scripts/run_preflight.py:152-181`.
2. Built the 11-model SHA-guarded registry from Round 17 evidence (`scripts/generate_registry.py`, `configs/model_registry.json`, `source_sha256_manifest.csv`).
3. Added isolated forward adapters and explicit historical/correct temporal modes (`models/forward_adapters.py`), strict RGB image loading (`pipeline/data_io.py`), loss/metric/evaluation interfaces, safe checkpoint metadata and an inert-by-default future trainer (`pipeline/`).
4. Ran the bounded preflight on ten preselected train/val PNGs and dummy tensors across CPU and CUDA (`scripts/run_preflight.py`, `reports/preflight_results.json`). Test pixels were not read.
5. Ran 15 synthetic/unit tests (`scripts/run_unit_tests.py`, `reports/unit_test_results.json`). A first development run exposed that EfficientNet/MobileNet entries are factory functions; `pipeline/model_factory.py:51-57` now instantiates these directly. The final 15-test run has zero failures, errors or skips.

## Exact validation commands

From the repository root, with the existing environment and without training:

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B 18_independent_training_pipeline/scripts/run_unit_tests.py
& '.\.venv-ilipar-dw\Scripts\python.exe' -B 18_independent_training_pipeline/scripts/run_preflight.py
& '.\.venv-ilipar-dw\Scripts\python.exe' -B 18_independent_training_pipeline/scripts/run_training.py
& '.\.venv-ilipar-dw\Scripts\python.exe' -B 18_independent_training_pipeline/scripts/generate_source_manifest.py
```

The preflight hashes the 910,284,916-byte manifest as a byte stream; it neither parses all manifest records nor enumerates all PNGs (`pipeline/data_io.py:16-21,66-101`). The Round 17 ten-file sample list is SHA-bound in `pipeline/constants.py` and checked by `scripts/run_preflight.py:166-169`.
The default training CLI command above returned `{"mode":"preflight_only","status":"PASS","models":11,"training_executed":false}`; it did not invoke `run_training()` (`scripts/run_training.py`).

## Status

`PIPELINE_VALIDATION_ONLY`. Engineering verdict is **CONDITIONAL GO** pending research configuration and a separately authorized training-stage test. Formal training authorization is **NOT AUTHORIZED / NOT EXECUTED** (`configs/training_config_template.json`, `reports/preflight_results.json`).
