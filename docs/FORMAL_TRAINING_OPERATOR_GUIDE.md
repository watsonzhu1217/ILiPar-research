# Formal training operator guide — integrated engineering version

**Status:** the reviewed engine is integrated on `main` for the `formal-training-v1.0` engineering freeze. No formal training authorization record exists, and no 39-task run has begun. The listed execution commands require a future separately approved commit-bound authorization; this document does not grant permission to run them.

## Inputs and identity

- Code identity: exact full Git commit, reviewed branch, clean worktree; an optional release tag in an external approval must resolve to that commit. The tracked `24_formal_training_engine/configs/release_candidate_identity.json` deliberately contains no self-referential commit SHA and remains `training_authorized=false`.
- Experiment identity: 13 models × seeds `20261128`, `20261129`, `20261130` from `24_formal_training_engine/engine/common.py::matrix()`, the model and ablation registries, guarded source SHA-256, shared proposal SHA and frozen data/manifest SHA.
- The separate user approval record must bind the exact reviewed commit, branch, training config SHA and scope. If kept inside the repository, it must be ignored and untracked. Branch renaming does not authorize training. Any code/config change requires renewed review and approval.
- The formal dataset is at `data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/`. Train/Val are the prospective training inputs. Test access remains guarded.

## Safe inspection now

From the repository root:

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '24_formal_training_engine/scripts/run_matrix.py'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '24_formal_training_engine/scripts/matrix_control.py' status --matrix-id <MATRIX_ID>
```

The first command is plan-only. `status` reads `training_runs/<MATRIX_ID>/` and does not start a model. Existing synthetic test outputs are separate at `24_formal_training_engine/outputs/`; for archived synthetic status only, add `--synthetic-output-root` to `status` or `pause`.

## Controls after separate formal authorization

The reviewed future launch path is `24_formal_training_engine/scripts/start_matrix_background.ps1`, with `-MatrixId`, `-Authorization` and `-ConfirmFormalTraining`. It performs authorization preflight before creating `training_runs/<MATRIX_ID>/logs/`, then starts a hidden independent manager process and saves stdout, stderr and PID under that matrix. The manager starts one worker at a time. `24_formal_training_engine/scripts/run_matrix.py --check-authorization` is a preflight, not a grant of authorization.

For a legitimately running matrix, use `matrix_control.py status --matrix-id <MATRIX_ID>`, `pause --matrix-id <MATRIX_ID>`, then `resume --matrix-id <MATRIX_ID> --authorization <APPROVAL_PATH> --confirm-formal-training`. `pause` takes effect after the current epoch's validation and checkpoint transaction. `retry-failed` is separate and requires a fresh attempt-bound approval in the engine; never silently retry a failed attempt. See the recovery guide.

Last/Best checkpoints and epoch metrics belong under `training_runs/<MATRIX_ID>/runs/<experiment_id>/`; matrix controls, locks, heartbeat and logs remain under `training_runs/<MATRIX_ID>/`. `24_formal_training_engine/outputs/` remains for synthetic engineering evidence. Both output roots are ignored by Git. Disk budget checks use the formal output volume through `engine/common.py::disk_budget()`.

## Forbidden without a later approval

Do not create an approval record, run `--execute`, call a formal model optimizer step, read Test images, change the frozen data protocol or historical source, or upload training artifacts to GitHub. Synthetic regression success does not establish formal model performance.
