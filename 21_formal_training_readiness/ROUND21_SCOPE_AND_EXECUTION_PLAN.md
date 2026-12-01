# Round 21 scope and execution plan

The parent must be Round 20 result commit `d4d2a034e5f3c171d3b478e0bdd0f0d3ee9f08d2`. This branch contains only new `21_formal_training_readiness/` source and later the two project-control document updates. All original models, Round 18–20 code, frozen data and historical outputs remain untouched.

Stage A: fail-closed authorization gate, synthetic CUDA resume tooling, official model and data/resource probe scripts, CPU tests and source review. Commit and push the source; independently verify the Private remote SHA. Stage B may then run cross-process synthetic CUDA resume, bounded real Train/Val loading, 11 official-model forward/backward without optimizer, and bounded 8/16/32 resource probes. Test pixels, formal epochs, official optimizer steps and official checkpoints remain forbidden. Runtime outputs stay under ignored `outputs/`. Archive only small evidence and reports in the second direct-child commit.

Candidate settings remain `PROPOSAL_ONLY` and `training_authorized=false`. Any failed strict CUDA/data/model gate ends the dependent path with the original error recorded. No fallback to CPU, relaxed determinism or rewritten historical assets is allowed.
