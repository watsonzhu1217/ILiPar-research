# Round 24-A implementation report

**Verdict: Stage A CPU synthetic implementation passed; formal training remains unauthorized.** Base and direct parent for this additive work: `647c792108b2b23997618b1b97147dc64ca35180` on `research/22-paper-claim-experiment-matrix`. The formal authorization record does not exist. The Round 20 proposal retains `PROPOSAL_ONLY` and `training_authorized=false`; the Round 22 ablation registry retains `SYNTHETIC_PREFLIGHT_ONLY`.

## Implementation

New files live only in `24_formal_training_engine/`. The engine has a torch-free serial manager, separate per-task CUDA worker, SHA/authorization gate, 39-task plan, disk budget, cross-platform process locks, file pause/status/resume, 30-second heartbeat, Windows hidden background launcher, and independent `ILiPar-R24-1` checkpoint transaction chain. Full Last includes all required RNG/optimizer/scheduler/stopping states; Best is weight-only. `weights_only=True` and `strict=True` are explicit. Old Round 18/20/21/22 files were read only. The implementation and crash-window behavior are specified in `ROUND24_DESIGN_AND_ARCHITECTURE.md` and `ROUND24_CHECKPOINT_AND_RECOVERY_SPEC.md`.

## Executed Stage A

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B -m unittest discover -s '24_formal_training_engine/tests' -p 'test_*.py' -v
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '24_formal_training_engine/scripts/run_stage_a.py'
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '24_formal_training_engine/scripts/run_matrix.py'
```

`reports/stage_a_results.json` records **28 tests run, 28 passed, 0 failures, 0 errors, 0 skips**. The tests include an actual fresh-process `weights_only=True` load and tiny CPU Adam/scheduler/RNG restoration. The CPU plan-only path yielded 39 unique model-seed tasks. CPU construction recorded all 39 initial state SHA values; for C2/C4 across all three seeds, direct treatment SHA equaled paired treatment SHA, and control/treatment shared state was exact. The treatment appears once per seed in the 39-task matrix. No synthetic result is a formal training score.

The SHA audit compared 17 tracked historical source/config files with their bytes in base HEAD before and after Stage A; all matched. Six historical weight SHA values matched the Round 22 reviewed evidence. The protected historical set includes Round 18 data/model/adapter/constants, Round 20 trainer/checkpoint/launcher/reproducibility/config/proposal, Round 21 CUDA resume/guards, Round 22 registry/factory/model, the frozen protocol and 11-model registry. `reports/stage_a_results.json` is the machine-readable evidence. Its SHA-256 at report preparation was `fec0f2f7cfef0119bfb3fe5ae81798647e49ded35574ece17226fbdc35fcb6d9`.

`disk_budget()` estimated 3,637,684,452 bytes for 39 tasks including 2× overhead and required at least 6,442,450,944 free bytes; the Stage A read-only disk query saw 164,700,393,472 free bytes on the output volume. This is a capacity estimate only, not a throughput or full-run allocation result.

## Safety outcome and deferred work

The actual formal gate requires a clean reviewed Git commit, exact branch, separately approved authorization record bound to the proposal and commit SHA, and explicit CLI confirmation. With no authorization record, no official optimizer can be reached. Stage A created no real Train/Val loader, read zero real PNG, did not access Test, created no official model optimizer, executed zero official `optimizer.step()` calls, did not run full throughput and did not start Stage B CUDA or formal training. CPU unit tests did step **only** a tiny synthetic `nn.Linear` optimizer to verify checkpoint restoration.

The worker and Windows background launcher are implemented but **not exercised on real data or CUDA**. Stage B must independently test CUDA resume, Windows unattended process behavior, actual disk allocation, and authorized data I/O before approving formal training. These pending checks must not be interpreted as Stage A failures or as authorization to run the 39 experiments.
