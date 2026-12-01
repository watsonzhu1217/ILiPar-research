# Project directory index

Round 25-C1 preserves established paths; no historical directory or asset was moved.

| Area | Path and role |
| --- | --- |
| Project control and decisions | `00_project_control/`; includes `ROUND_INDEX.md`, `PROJECT_STATE.md`, release inventory and SHA manifest |
| Data provenance and protocol | `04_data_split_audit/` through `16_full_build_execution/`; `11_dataset_builder_pilot/frozen_protocol_v1.json` is the immutable protocol identity |
| Formal data build and verification | `data/13_full_build_final_gate/`, `data/14_full_build_final_audit/`, `data/15_full_build_integrity_gate/` |
| Formal dataset, local only | `data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/`; 509,835 PNGs, `manifest.jsonl`, verification and completion markers; Git ignored |
| Original model source | `LiPar-main_new/` and `LiPar-main/`; do not alter historical implementations |
| Eleven-model registry and adapters | `18_independent_training_pipeline/configs/model_registry.json`, `18_independent_training_pipeline/models/forward_adapters.py` |
| C2/C4 control models | `22_core_ablation/configs/ablation_registry.json`, `22_core_ablation/models/` |
| Training protocol proposal | `20_training_protocol_hardening/configs/training_protocol_proposal.json`; still `PROPOSAL_ONLY` |
| Independent training engine | `24_formal_training_engine/engine/`, `configs/`, `scripts/`; Round 25 integration evidence in `25_formal_training_integration/` |
| Synthetic engineering outputs | `24_formal_training_engine/outputs/`; retained locally and Git ignored |
| Formal training outputs | `training_runs/<matrix_id>/runs/<experiment_id>/` for task checkpoints and epochs; matrix metadata, logs, heartbeats, attempts and controls remain under `training_runs/<matrix_id>/`; Git ignored |
| Historical paper and submission files | `ILiPar/`; main-only materials from the historical archive are retained in the Git merge tree |
| Operator documentation | `README.md`, `docs/FORMAL_TRAINING_OPERATOR_GUIDE.md`, `docs/FORMAL_TRAINING_RECOVERY_GUIDE.md` |

The archived round-specific README and reports describe the implementation at their original commit. Use the root README and this index for the integrated main path map. `00_project_control/ROUND25C_SHA_MANIFEST.json` records main/research merge tree identity and protected SHA-256 comparisons; `00_project_control/ROUND25C2_MAIN_FREEZE_ACCEPTANCE.md` records main acceptance.
