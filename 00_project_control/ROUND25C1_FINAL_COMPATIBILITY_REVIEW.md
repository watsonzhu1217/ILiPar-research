# Round 25-C1.1 release compatibility review

## Baseline and allowed scope

- Start: `release/formal-training-v1` at `5cebebc73211e561f3ce5d2c1043dce6224fc04a`; remote ref matched before work. Main remained `49140e091ea8d7925ad79663067843584e35fca0`.
- Scope: release compatibility of one control entry point, one release test file and path documentation. No training engine redesign, model change, protocol change or real image read.
- Final candidate commit and remote verification are reported in the execution handoff; a tracked document cannot contain its own final Git SHA.

## Findings and exact corrections

1. `24_formal_training_engine/tests/test_release_candidate.py::test_git_identity_requires_current_reviewed_branch_and_cleanliness()` had assumed the branch name was always `release/formal-training-v1`. It now asserts membership in `engine/common.py::reviewed_branches()` and still checks the full 40-character lowercase hex SHA. A separate synthetic main identity passes; an unreviewed branch, short SHA and dirty worktree each fail. `authorization_gate()` is unchanged and the missing separate approval record is still rejected.
2. `test_formal_and_synthetic_output_roots_are_separate()` assumed root `training_runs/` did not exist. It now checks the two fixed roots and both Git ignore rules without requiring either directory to be absent. A disposable temporary root exercises absent and existing directory cases, preserving a sentinel in an existing task directory. A distinct UUID-based Matrix ID is used for live read-only status checks; status creates neither a formal nor synthetic experiment directory.
3. `24_formal_training_engine/scripts/matrix_control.py::main()` now calls `matrix_manager.matrix_path(args.matrix_id)` before choosing either output root. This reuses the existing strict `[A-Za-z0-9_-]+` production validator. Forty subcases covering empty IDs, traversal, absolute paths, slash, backslash, spaces, dots and non-ASCII characters across status/pause and formal/synthetic paths are rejected before any read or pause write. No format rule was weakened.
4. `docs/PROJECT_DIRECTORY_INDEX.md` incorrectly showed a task directly below the matrix directory. The task path is `training_runs/<matrix_id>/runs/<experiment_id>/`; root README and both operator/recovery guides now state the same structure. The runtime directory layout was not changed.

## Executed regression

Commands used the existing `.venv-ilipar-dw/Scripts/python.exe` with `-B`. For each unit file:

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B -m unittest discover -s <directory> -p <pattern> -q
```

| Directory and pattern | Actual result |
| --- | --- |
| `24_formal_training_engine/tests`, `test_stage_a.py` | 28/28 PASS |
| `25_formal_training_integration/tests`, `test_round25a.py` | 11/11 PASS |
| `25_formal_training_integration/tests`, `test_round25a1.py` | 21/21 PASS |
| `25_formal_training_integration/tests`, `test_round25b_retry.py` | 4/4 PASS |
| `24_formal_training_engine/stage_b`, `test_round24c_io.py` | 4/4 PASS |
| `24_formal_training_engine/tests`, `test_release_candidate.py` | 9/9 PASS |

**Unit total: 77 passed, 0 failed, 0 errors.** The three new release tests cover synthetic main identity, absent/existing output roots and invalid Matrix IDs. The existing six release tests still pass on the current release branch.

The actual `run_round25b.py` process test passed all **9 cases**, including six retry handoff boundaries. Ignored result: `24_formal_training_engine/outputs/round25b-20261201-201009-ade5f6/round25b_results.json`, SHA-256 `341c59e1623a7a188bfe2c67a096f0480d0f5b8130a363f84c793177bded829c`.

The actual `run_stage_b.py` CUDA/Windows synthetic test passed all **8 groups**, including background process lifetime. Ignored result: `24_formal_training_engine/outputs/stage-b-20261201-201132/stage_b_results.json`, SHA-256 `ac532226b559ba7970a7c01d4c978e976e5ce8a61a0a308d98601f4ca9062390`. Both runs use synthetic TinyNet/data and do not access real Train/Val/Test PNG.

The five protected SHA-256 values in `ROUND25C_SHA_MANIFEST.json` were rechecked and still match the working files. `24_formal_training_engine/configs/release_candidate_identity.json` remains `training_authorized=false`, and no independent formal approval exists. `training_runs/` was not created or cleaned by this work. The prior ignored synthetic results were retained.

## Decision

**Compatibility correction PASS; candidate may proceed to Round 25-C2 independent review.** This does not authorize main merge, Git tag freeze or formal training. The future full training workload and recovery under real data remain unexecuted.
