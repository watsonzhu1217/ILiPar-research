# Round 19 scope and staged execution

Baseline: `audit/18-independent-training-pipeline` at `545533184bb8df5d3b3610a0e6adc3018dd87d39`; Round 18 code commit `670d2e43408adddad63615ad3c2606fe7c05947b`. `git fetch origin --prune`, remote `ls-remote`, local branch/HEAD and clean status were checked before creating `audit/19-training-chain-validation` from the exact baseline. Source work is restricted to `19_training_chain_validation/`; older code/data/weights remain unchanged.

## Two-stage boundary

1. Source stage: implement independent guards, early stopping, identity-checkpoint wrapper, filesystem inventory, fixed-sample loader and single-step smoke script; run synthetic/unit tests; commit and push source. The resulting full SHA is the code identity for real gradient smoke. No gradient operation belongs to this stage.
2. Runtime stage: with source SHA pushed and worktree clean, enumerate all 15 filesystem cells, create fixed five-class train/val batches with seed `20261128`, generate an ignored run config with `gradient_smoke_authorized=true` and `training_authorized=false`, then run each registered model at most one Adam step. Results and logs stay in Git-ignored `19_training_chain_validation/outputs/`; only small summaries are archived in a second commit.

The source of truth for dataset identity and model definitions remains `18_independent_training_pipeline/pipeline/constants.py`, `pipeline/data_io.py`, `pipeline/model_factory.py` and `configs/model_registry.json`. Round 19 imports these read-only. All new code is under `19_training_chain_validation/r19/` and `scripts/`.

No complete epoch, multi-batch training, hyperparameter search, historical-weight load, test pixel decode, formal checkpoint, test performance or dataset rewrite is authorized. The committed smoke template is **not** authorized (`configs/gradient_smoke_template.json`); the run-specific authorized config will be generated only after the source commit is pushed, inside ignored outputs (`scripts/prepare_smoke_config.py`).

## Stop conditions

`r19/config_guard.py:git_guard()` requires exact Round 19 branch/SHA, empty porcelain status and ignored outputs. `r19/inventory.py:inventory_all_cells()` checks 15 actual filesystem cells and aborts on count/format/reparse/zero-byte anomalies. `scripts/gradient_smoke.py` aborts before updates on identity, CUDA or sample mismatch; a used run ID cannot be reused. A model-specific failure is logged once without retry; CUDA/OOM/driver failure stops the entire sequence.

## Actual staged execution

The source-stage commit is `4b4f5a8c334689e42110bc83cd798bb56173a857`, directly descended from the required baseline and independently confirmed at `origin/audit/19-training-chain-validation` before any gradient operation. Twelve unit tests and 11 model source/state checks passed (`reports/unit_test_results.json`, `reports/model_registry_check.json`). The second-stage run ID is `r19-gradient-20261128-153557`; its ignored config records the source SHA and keeps `training_authorized=false` (`outputs/configs/r19-gradient-20261128-153557.json`). Actual inventory and gradient findings are in `reports/dataset_inventory.json` and `reports/gradient_smoke_results.json`. No model was retried.
