# Round 26-A startup readiness and decision

## Frozen identity and checks

Authenticated GitHub read returned main `2d36a9ae6f8b1de06ec22e3f3593b0b510575f75`, annotated tag object `4e79c82adaad0cf14fe74c3e42acba57c3fa58eb`, and tag object's target commit exactly equal to main. Local `git rev-parse formal-training-v1.0^{commit}` agreed. The audit branch starts from that freeze commit; main and tag were not modified. `audit_round26a.py` recomputed the five protected SHA-256 values and validated 13 models/39 unique tasks. The raw code/data hashes, counts, environment, power and disk observations are in `reports/round26a_results.json`.

`20_training_protocol_hardening/configs/training_protocol_proposal.json::status=PROPOSAL_ONLY,training_authorized=false`, `24_formal_training_engine/configs/engine_policy.json::training_authorized=false`, and `22_core_ablation/configs/ablation_registry.json::training_authorized=false`. No separate user approval record was supplied. The reviewed full-commit/branch/clean-worktree check and external approval binding are in `24_formal_training_engine/engine/common.py::git_identity(),authorization_gate()`. `scripts/run_matrix.py` is plan-only by default; `scripts/train_worker.py` gates before Torch import. These are source and synthetic-test facts, not real training execution.

Actual entrypoint probe: plain `scripts/run_matrix.py` exited 0 with `PLAN_ONLY`, `training_authorized=false` and exactly 39 tasks. `--check-authorization --matrix-id round26a-probe --confirm-formal-training` exited 1 with `Branch, full commit or clean worktree gate failed`, as expected on this unreviewed, report-generating audit branch. This probe did not reach a model or data loader. Independently, all tracked candidate policies remain `training_authorized=false` and no approval path was provided. The two checks have different scope; a denial on this audit branch alone does not prove how a future approved main run would behave.

`engine/matrix_manager.py::run_matrix(),matrix_path(),status(),request_pause(),resume_request()` and `engine/attempts.py` implement serial task launch, attempt identity, status and retry controls. `engine/checkpoints.py` implements SHA-checked Last/Best epoch transactions. `scripts/start_matrix_background.ps1` launches a hidden independent manager with stdout/stderr/PID under root `training_runs/<matrix_id>/`; `scripts/matrix_control.py` provides status/pause/resume. `training_runs/` is excluded by root `.gitignore`; synthetic outputs remain separate. Prior Round 24/25 synthetic regressions are recorded in `00_project_control/ROUND25C2_MAIN_FREEZE_ACCEPTANCE.md`. This round did not run a real worker, epoch or model optimizer step.

## Gate assessment

| Question | Result |
| --- | --- |
| Engineering freeze identity trustworthy? | **Yes**, remote main and annotated tag object resolve to the exact reviewed commit, and five source/config SHA checks pass. |
| 39-task scientific matrix reasonable? | **Conditionally yes**: shared protocol, paired C2/C4 controls and sealed Test permit the stated comparisons; historical ST-vs-IST and width arms have interpretation limits (`ROUND26A_RESEARCH_PROTOCOL_REVIEW.md`). |
| Hardware and storage enough? | **Likely for single-task memory and local disk**: 8 GiB GPU, batch-16 bounded checks and 152.96 GiB C: free versus 6 GiB gate. Full optimizer/loader peak and long-run thermals remain unmeasured. |
| Runtime budget adequate? | **Undecided**: 179.6/582.3/1829.7 h are assumption scenarios, not observed estimates. No reliable full-epoch hour forecast exists. |
| Unattended launch safe now? | **Not yet approved**: review 30-minute hibernate setting, AC continuity, disk/thermal headroom, consent to local-only checkpoints, exact candidate parameters and authorization identity. |

Decision: **CONDITIONAL GO for the final training-authorization discussion only. NO-GO for executing formal training now.** Human approval is still required for the 39 arms, three seeds, all proposal hyperparameters, time/storage commitment, checkpoint/backup trade-off, deferred sensitivity studies, Val reporting and separate post-training Test authorization. A frozen Git tag or successful synthetic test is not an approval record. Any necessary engine correction needs an independently reviewed revision; no frozen v1.0 source was edited here.
