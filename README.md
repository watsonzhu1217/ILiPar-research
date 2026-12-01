# ILiPar research repository

This repository preserves historical LiPar/ILiPar source and paper materials, the audited `ILiPar-B-C-v1.0` dataset, and the integrated formal training engine on `main`. The reviewed engineering version is identified by the annotated `formal-training-v1.0` tag after final acceptance. **Freezing the engineering version does not authorize or start formal training.**

## Find the right component

| Purpose | Location |
| --- | --- |
| Project status and round index | [`00_project_control/PROJECT_STATE.md`](00_project_control/PROJECT_STATE.md), [`00_project_control/ROUND_INDEX.md`](00_project_control/ROUND_INDEX.md) |
| Full directory map | [`docs/PROJECT_DIRECTORY_INDEX.md`](docs/PROJECT_DIRECTORY_INDEX.md) |
| Frozen data protocol | [`11_dataset_builder_pilot/frozen_protocol_v1.json`](11_dataset_builder_pilot/frozen_protocol_v1.json) |
| Formal local dataset | `data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/` (Git ignored; 509,835 PNGs and manifest) |
| Eleven-model registry | [`18_independent_training_pipeline/configs/model_registry.json`](18_independent_training_pipeline/configs/model_registry.json) |
| Two C2/C4 controls | [`22_core_ablation/configs/ablation_registry.json`](22_core_ablation/configs/ablation_registry.json) |
| Shared training proposal | [`20_training_protocol_hardening/configs/training_protocol_proposal.json`](20_training_protocol_hardening/configs/training_protocol_proposal.json) |
| Formal training engine | [`24_formal_training_engine/`](24_formal_training_engine/) and [`25_formal_training_integration/`](25_formal_training_integration/) |
| Formal run artifacts | `training_runs/<matrix_id>/`, with task files in `runs/<experiment_id>/` (Git ignored; separate from archived synthetic `24_formal_training_engine/outputs/`) |
| Historical source and submissions | `LiPar-main/`, `LiPar-main_new/`, `ILiPar/` |

Read the [operator guide](docs/FORMAL_TRAINING_OPERATOR_GUIDE.md) and [recovery guide](docs/FORMAL_TRAINING_RECOVERY_GUIDE.md) for status, pause, resume, checkpoint and approval gates. The historical Release [inventory](00_project_control/ROUND25C_RELEASE_INVENTORY.md) and [candidate report](00_project_control/ROUND25C_FREEZE_CANDIDATE_REPORT.md) document integration; the [main acceptance report](00_project_control/ROUND25C2_MAIN_FREEZE_ACCEPTANCE.md) records the freeze checks.

## Current execution boundary

The engine's plan-only command can enumerate the 13 models and 39 model-seed tasks without starting training:

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '24_formal_training_engine/scripts/run_matrix.py'
```

The formal execution gate still requires a clean reviewed full Git commit, exact configuration and source identities, and a separate user authorization record bound to that commit. No such authorization exists in this repository. Do not run `--execute`, create a formal approval record, access Test PNGs, or interpret the synthetic CUDA regressions as model training results.
