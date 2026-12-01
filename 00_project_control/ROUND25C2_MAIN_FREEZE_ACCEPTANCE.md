# Round 25-C2 main engineering freeze acceptance

## Integration and identity

- Reviewed Release: `release/formal-training-v1` at `0969a3bcbffb7d62eb2ae654df7032bd87062ac0`.
- Original main: `49140e091ea8d7925ad79663067843584e35fca0`.
- `git merge --ff-only release/formal-training-v1` advanced local main to the reviewed Release commit. Normal `git push origin main` succeeded; GitHub's authenticated ref read confirmed that same SHA before this documentation-only commit.
- The final main commit is the parent commit resolved by annotated tag `formal-training-v1.0`. Its exact full SHA is recorded in the tag annotation and execution handoff, not in this tracked file (which cannot refer to its own Git SHA).
- The Release merge tree audit in `ROUND25C_SHA_MANIFEST.json` found all 262 main-only paths preserved byte-for-byte and all research files retained. The historical main `PROJECT_STATE.md` blob remains retrievable from the original main parent; the selected shared path came from research. No historical submission or model file was removed by the documentation update.

## Frozen input SHA-256

| Identity file | SHA-256 |
| --- | --- |
| `11_dataset_builder_pilot/frozen_protocol_v1.json` | `c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6` |
| `18_independent_training_pipeline/configs/model_registry.json` | `afc9118a5a5d205f9a26021fac15dd20144f60e440113ffa76482e2d185d9104` |
| `20_training_protocol_hardening/configs/training_protocol_proposal.json` | `29228eb23b78367e6a46bdecd8bcd59a7920ad293e6cc72d85d3875c934d7aff` |
| `22_core_ablation/configs/ablation_registry.json` | `24a2df0bfe9e086587f5d50b05c6fcb550bc40d6d2d3fdd832cfa6f01495179e` |
| `24_formal_training_engine/configs/engine_policy.json` | `5a440ef908be20a19d3ad9c0539ae295b9de22e761abf170f79eb549c821803a` |

The fixed data protocol remains `ILiPar-B-C-v1.0`. The prospective matrix has 13 model configurations and 39 distinct model-seed tasks. `test_stage_a.py::test_c2_c4_pairing_direct_initialization_for_three_seeds` checks direct and paired treatment state SHA equality; `test_test_loader_rejected_before_data_access` and Round 25-A's Train/Val fixture guard protect Test. `training_authorized=false` in the candidate identity and engine policy; no separate formal authorization was supplied.

## Main regression evidence

All commands used `.venv-ilipar-dw/Scripts/python.exe -B`. The six `unittest discover` patterns (`test_stage_a.py`, `test_round25a.py`, `test_round25a1.py`, `test_round25b_retry.py`, `test_round24c_io.py`, `test_release_candidate.py`) ran on main and passed **28 + 11 + 21 + 4 + 4 + 9 = 77 tests**, with zero failures/errors. They cover task matrix, C2/C4 identity, Last/Best, recovery, authorization rejection, Test guard, reviewed main branch identity, path validation and ignored output roots.

The real-process synthetic manager/worker command `python -B 25_formal_training_integration/tests/run_round25b.py` passed **9/9 cases**. Its Git-ignored result is `24_formal_training_engine/outputs/round25b-20261201-210445-36e799/round25b_results.json`, SHA-256 `1b6a458cdecc55c4df76c1ba8384316cc8b4d5af80aacdf8b81ff97f12d85318`.

The synthetic CUDA/Windows command `python -B 24_formal_training_engine/stage_b/run_stage_b.py` passed **8/8 groups**, including background lifetime. Its Git-ignored result is `24_formal_training_engine/outputs/stage-b-20261201-235327/stage_b_results.json`, SHA-256 `dac7ec1e9413848483ca6b36a31bb2c3df40f4c078ca7d1f74b4d436ed699fea`.

After this documentation-only commit, the full 77 + 9 + 8 regression must run again on the clean final main commit before tag publication. The execution handoff records those final results. No real Train/Val/Test PNG was opened by these synthetic regressions and no formal model optimizer step or 39-task run was started.

## Storage, risks and authorization

Formal artifacts belong under Git-ignored `training_runs/<matrix_id>/`, with task artifacts in `runs/<experiment_id>/`. Synthetic evidence remains in Git-ignored `24_formal_training_engine/outputs/`; no historical output was moved. The output root was verified by `git check-ignore`.

Remaining risks: synthetic controls do not establish real 39-task duration, model accuracy or long-running recovery; a surviving worker after manager loss is observable but not automatically reattached to a new supervisor. An exact full-commit-bound, separate user authorization and startup review remain required for training. The engineering freeze tag is not training authorization and does not release Test data for model selection.
