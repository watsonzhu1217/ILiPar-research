# Round 25-C1 release candidate inventory

## Verified Git inputs

| Ref | Full commit |
| --- | --- |
| Main, local and remote before integration | `49140e091ea8d7925ad79663067843584e35fca0` |
| Research, local and remote before integration | `54975853663c67f0b0a279b1e7df05afa6b41247` |
| Common ancestor | `15a35b9944cc11ed698324566dcc13b9481a8dac` |
| Local merge commit on `release/formal-training-v1` | `0a52769845e29ec9f98e8200b21739dedfe7c65a` |

The merge has two parents, main then research. `git merge --no-ff --no-edit` reported no content or path conflict. Before integration, the release branch did not exist locally or remotely. The merge tree has 823 tracked files; main had 373 and research 561. The exact pre/post tree and protected-source SHA-256 comparisons are in `ROUND25C_SHA_MANIFEST.json`, reproducible with `python -B 00_project_control/round25c_inventory.py`. It reads the three Git trees as UTF-8 NUL-delimited paths and aborts on a missing or changed protected file.

All 262 main-only paths are retained with their original Git blob IDs, including the historical `ILiPar/` submission archive. All research paths are retained with their original blob IDs. The only shared path whose main blob is superseded is `00_project_control/PROJECT_STATE.md`: the research version is present in the merge tree. Both original versions remain retrievable from the two parent commits. This is a merge result, not deletion of either history.

## Protected research identities

| File | SHA-256, equal to research parent |
| --- | --- |
| `11_dataset_builder_pilot/frozen_protocol_v1.json` | `c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6` |
| `18_independent_training_pipeline/configs/model_registry.json` | `afc9118a5a5d205f9a26021fac15dd20144f60e440113ffa76482e2d185d9104` |
| `20_training_protocol_hardening/configs/training_protocol_proposal.json` | `29228eb23b78367e6a46bdecd8bcd59a7920ad293e6cc72d85d3875c934d7aff` |
| `22_core_ablation/configs/ablation_registry.json` | `24a2df0bfe9e086587f5d50b05c6fcb550bc40d6d2d3fdd832cfa6f01495179e` |
| `24_formal_training_engine/configs/engine_policy.json` | `5a440ef908be20a19d3ad9c0539ae295b9de22e761abf170f79eb549c821803a` |

The historical model and weight files, dataset, manifest and synthetic outputs were not moved or modified. Root `training_runs/` does not yet exist. `git check-ignore -v training_runs/probe` points to `/.gitignore:26:/training_runs/`; synthetic `24_formal_training_engine/outputs/probe` remains ignored by its directory `.gitignore`.

## Candidate-only changes after merge

- Root `.gitignore` gains `/training_runs/`.
- `24_formal_training_engine/engine/common.py` supplies the formal output root, synthetic output constant, reviewed branch/commit gate, external approval binding and output-volume disk check.
- `24_formal_training_engine/scripts/matrix_control.py` and `start_matrix_background.ps1` resolve formal matrices under `training_runs/`; synthetic status/pause explicitly selects the old output root.
- `25_formal_training_integration/tests/` synthetic harness keeps its existing ignored output root.
- `24_formal_training_engine/configs/release_candidate_identity.json` is an unauthorized candidate policy, with no self-referential commit value.
- `24_formal_training_engine/tests/test_release_candidate.py` adds candidate-specific path, identity, authorization and matrix tests.
- `README.md`, `docs/` and `00_project_control/ROUND25C_*` add navigation, operator instructions and audit evidence.

No existing numbered research directory was renamed. The previous `24_formal_training_engine/README.md` and Round 25-B report describe their own historical stage; current candidate paths are described in the new root README and `docs/`.
