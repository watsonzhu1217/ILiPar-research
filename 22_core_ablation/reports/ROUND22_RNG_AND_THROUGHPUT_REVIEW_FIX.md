# Round 22 independent-review corrections: RNG and no-update probe

Date: 2026-11-29. Base commit: `5f4872b419246bd209e182f049ba687de6bd006b`. Branch: `research/22-paper-claim-experiment-matrix`. This report supplements the original Round 22 report; the original `ablation_model_preflight.json` remains unchanged. The corrected run is [`ablation_model_preflight_rng_fix_20261129.json`](ablation_model_preflight_rng_fix_20261129.json).

## CUDA RNG finding and correction

`22_core_ablation/models/ablation_factory.py:build_pair()` and `22_core_ablation/scripts/full_pass_throughput_probe.py:make_candidate_model()` constructed models on CPU inside `torch.random.fork_rng(devices=[])` but called `torch.manual_seed()`. The latter also seeds CUDA generators, whereas the fork restores only CPU RNG. Both sites now call `torch.default_generator.manual_seed(seed)` inside the CPU fork. The nested LSTM initialization uses the same CPU-only method. No historical model file changed.

The previous report's “global torch RNG unchanged” claim was based only on CPU `torch.get_rng_state()` and an independent DataLoader generator. It did **not** establish CUDA RNG preservation. The corrected tests compare `torch.cuda.get_rng_state_all()` before and after C2 and C4 pair construction and the main-model construction path. All available CUDA device states were equal. The preflight also checks this for each of six seed/model pairs. These observations establish preservation for the tested CPU construction paths; they do not imply that all future CUDA execution leaves RNG unchanged.

The CUDA synthetic C4 backward path intentionally enters training mode and passes through dropout. Thus the whole preflight can consume CPU and CUDA RNG even when `build_pair()` does not. `run_synthetic_ablation_preflight.py:run_cuda()` now records this distinction and restores the caller's CPU and all CUDA RNG states in `finally`; its JSON reports consumption before restoration and successful restoration after. In the corrected run, both `cpu_rng_consumed_during_synthetic_preflight` and `cuda_rng_consumed_during_synthetic_preflight` were true; both restoration checks were true. No statement of “global RNG unchanged” is made from CPU-only evidence.

## No-update throughput tool hardening

`22_core_ablation/scripts/full_pass_throughput_probe.py` is still opt-in and was **not** run on real Train/Val data. Its default entry refuses data access. The revised implementation:

- Samples current process RSS at each split start and after every batch, reporting `cpu_rss_sampled_peak_bytes`, current RSS before/after, and the distinct process-lifetime high-water mark. The sampled peak can miss a transient between samples and includes the entire process, so it is not isolated model allocation. Throughput uses whole split wall time; loading, transfer, compute and unattributed time remain separate.
- Adds SHA guards in `configs/ablation_registry.json` for Round 18 `pipeline/data_io.py`, `pipeline/constants.py`, and Round 22 `models/ablation_factory.py`, `models/ablation_models.py`. Registry loading checks all four before any future real traversal. The opt-in result will also record these digests and the probe script digest.
- Records full `git rev-parse HEAD`, Python executable/version, PyTorch, CUDA runtime, cuDNN version and flags, TF32 flags, GPU name and capability.
- Checks actual `ImageFolder.targets` counts for each of the five classes in both Train and Val against `pipeline.constants.EXPECTED_COUNTS` before the image loop. Only `train` and `val` loaders are constructed in the opt-in path; this round did not construct either real loader.
- Explicitly reports no optimizer object, no Adam state, `optimizer_steps=0`, unchanged parameters, and `full_training_epoch_equivalent=false`. BN running buffers may change on the disposable probe model. The result cannot be interpreted as complete Adam training epoch performance.

## Executed checks

Commands, from repository root:

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B -m unittest discover -s '22_core_ablation/tests' -p 'test_ablation_models.py' -v
& '.\.venv-ilipar-dw\Scripts\python.exe' -B '22_core_ablation/scripts/run_synthetic_ablation_preflight.py' --output '22_core_ablation/reports/ablation_model_preflight_rng_fix_20261129.json'
```

The original 21 tests remain and pass. Three tests were added: all-device CUDA RNG preservation for C2/C4 pairs, all-device CUDA RNG preservation for the main-model candidate factory, and synthetic-only class-count/memory-scope checks. Final run: **24 run, 24 passed, 0 failures, 0 errors, 0 skips**. No dataset image, real Train/Val DataLoader, Test data, optimizer, optimizer step, full throughput traversal or formal training was used.

Environment recorded by the corrected JSON: Python 3.11.9, PyTorch 2.7.1+cu128, CUDA runtime 12.8, RTX 5060 Laptop GPU, cuDNN 90701. The preflight disables matmul and cuDNN TF32 during six synthetic CUDA comparisons and restores their original flags afterward. The initial flags were matmul=false, cuDNN=true. A cuDNN LSTM contiguous-weight performance warning occurred; it did not fail a numerical assertion.

| Check | C2 | C4 |
| --- | ---: | ---: |
| Candidate seeds | 20261128, 20261129, 20261130 | 20261128, 20261129, 20261130 |
| Treatment parameters | 2,430,117 | 373,226 |
| Control parameters | 2,427,813 | 376,714 |
| Shared state tensors exactly paired | 80 | 118 |
| CPU RNG unchanged by each pair construction | 3/3 | 3/3 |
| All CUDA RNG states unchanged by each pair construction | 3/3 | 3/3 |

For C2, both deployed models have 2,427,045 parameters. The single-branch control has no 1×1 branch, and six local BN folds pass `rtol=1e-4, atol=1e-5` for each seed. The largest local normalized tolerance error was 0.014327; the largest complete control/deploy normalized tolerance error was 0.002279. C2 treatment/control Conv2d MAC counts remain 10,077,856/10,072,992 per sample, with equal deployed counts. For C4, GRU/LSTM parameter counts remain 10,464/13,952, all shared tensors match exactly, all synthetic logits are finite `[N,5]`, and the LSTM gradient checks pass. Detailed per-seed state SHA, batch cases and fold errors are in the corrected JSON.

The corrected run checked 17 protected file SHA digests before and after. These comprise 11 registry-guarded source/config files and six historical weights; all remained unchanged. The earlier failed whole-preflight RNG assertion was retained as an ignored diagnostic artifact under `22_core_ablation/outputs/` and was superseded by the corrected, exclusive-output JSON. Neither diagnostic run opened real dataset images.

## Scope and decision

The C2/C4 synthetic construction and numerical checks pass after the RNG correction. The future no-update tool's metadata and measurement definitions have been hardened but its real Train/Val traversal remains unexecuted and requires separate review and authorization. No historical source, weight, 11-model main registry or V1.0 frozen protocol was modified.
