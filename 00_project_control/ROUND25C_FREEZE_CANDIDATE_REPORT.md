# Round 25-C1 freeze candidate report

## Status and scope

Candidate branch: `release/formal-training-v1`, based on main `49140e091ea8d7925ad79663067843584e35fca0` and merged research `54975853663c67f0b0a279b1e7df05afa6b41247`. Merge commit: `0a52769845e29ec9f98e8200b21739dedfe7c65a`. The candidate adds engineering paths and documentation only. It is **not** a frozen main/tag or formal training authorization.

Main's historical paper/submission assets and all research source/report paths survive the merge. There were no Git merge conflicts. The sole main shared blob not selected by Git was `00_project_control/PROJECT_STATE.md`; the research version is used and both versions are recoverable by their parent commits. `ROUND25C_SHA_MANIFEST.json` records complete path/blob comparisons and protected SHA-256 results.

## Candidate engineering changes

- Formal matrix root is `training_runs/<matrix_id>/`, from `engine/common.py::OUTPUTS` and `engine/matrix_manager.py::matrix_path()`. Worker entry `scripts/train_worker.py` uses the same `matrix_path()`. `scripts/matrix_control.py` defaults to that root; `scripts/start_matrix_background.ps1` uses it for PID/logs. The old synthetic `24_formal_training_engine/outputs/` is retained, with an explicit test-only status/pause selector.
- `/.gitignore` excludes `/training_runs/`; both formal and synthetic output roots are Git ignored. `engine/common.py::disk_budget()` measures free bytes on the existing formal output root, or its repository parent if it has not yet been created. No root formal output directory was created in this round.
- `engine/common.py::reviewed_branches()` reads a candidate-only policy for the research, release and main branch names. `git_identity()` still requires a full SHA and clean worktree for execution. `authorization_gate()` still requires explicit confirmation, unchanged proposal SHA, separate untracked Git-ignored authorization bound to the exact branch and full commit, and optionally a tag resolving to that commit. The tracked candidate policy has `training_authorized=false`; no approval record was created. A branch rename alone does not open the gate.
- No code SHA is embedded in a tracked file that must hash itself. Formal freeze and any future authorization must bind the final commit after submission and review.

## Executed regression evidence

All runs used the existing `.venv-ilipar-dw` environment. Tests were synthetic only: no real PNG, no Test data, no formal model optimizer step or 39-task launch. Test and subprocess artifacts are in ignored `24_formal_training_engine/outputs/`. `ROUND25C_TEST_RESULTS.json` records exact commands and source result hashes.

| Test | Actual result |
| --- | --- |
| Round 24-A CPU synthetic (`test_stage_a.py`) | 28/28 passed |
| Round 25-A CPU synthetic (`test_round25a.py`) | 11/11 passed |
| Round 25-A1 worker/attempt (`test_round25a1.py`) | 21/21 passed |
| Round 25-B retry handoff (`test_round25b_retry.py`) | 4/4 passed |
| Round 24-C Windows I/O (`test_round24c_io.py`) | 4/4 passed |
| New release candidate (`test_release_candidate.py`) | Original 6/6 passed; Round 25-C1.1 compatibility revision 9/9 passed |
| Round 25-B real-process synthetic manager/worker | 9/9 cases passed; exact trajectory comparisons for pause, manager crash, failed retry and mid-epoch kill |
| Round 24-B CUDA/Windows synthetic | 8/8 groups passed, including background process lifetime |

The real-process synthetic manager test uses TinyNet and redirects only the test harness to the ignored old output root. It does not use the formal training root, model or dataset. The Stage B test exercises CUDA, but does not authorize formal training. The release-specific tests cover 13 model identities, 39 tasks, paired initializer identities inherited from earlier Stage A tests, the output roots, CLI status path, background script path and closed authorization gate.

### Round 25-C1.1 compatibility follow-up

The release test now accepts any branch in `engine/common.py::reviewed_branches()` while still requiring a 40-character lowercase hex commit and clean worktree for execution. A synthetic `main` identity passes; an unreviewed branch, short SHA and dirty worktree fail. Both formal and synthetic matrix IDs now pass through `engine/matrix_manager.py::matrix_path()` validation before a status read or pause write. Forty invalid-input subcases across both roots and both actions were rejected before either operation. The output-root tests use unique IDs and a disposable directory to verify both absent and existing `training_runs/` cases without touching user runs. Root README and `docs/` now show the actual task path `training_runs/<matrix_id>/runs/<experiment_id>/`. See `ROUND25C1_FINAL_COMPATIBILITY_REVIEW.md`.

The full follow-up regression was run again: **77/77 unit tests**, **9/9 Round 25-B real-process synthetic cases**, and **8/8 Round 24-B CUDA/Windows synthetic groups** passed. Protected research SHA-256 values remain equal to `ROUND25C_SHA_MANIFEST.json`; the candidate policy remains unauthorized. The new local ignored test result paths and SHA-256 values are in `ROUND25C_TEST_RESULTS.json`.

## Remaining limits and review decision

No official full epoch, Test inference or real formal background matrix has been run. Windows background behavior was tested with synthetic processes; the exact future 39-task resource/time profile is unknown. The engine currently reports a live worker after manager loss but does not automatically reattach a supervisor; operator recovery is documented in `docs/FORMAL_TRAINING_RECOVERY_GUIDE.md`. A separate full-commit-bound authorization and final main/tag review remain mandatory.

**Candidate disposition:** suitable for independent GitHub review and a proposed PR into main. Not authorized for formal training, main merge or final tag in this round.
