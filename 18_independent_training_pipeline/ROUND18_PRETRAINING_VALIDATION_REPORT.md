# Round 18 pre-training validation report

**Scope:** bounded inference and `torch.no_grad()` CE only. The commands below did not call the future training loop (`scripts/run_preflight.py`, `scripts/run_unit_tests.py`, `pipeline/trainer.py:87-144`). Full evidence is in `reports/preflight_results.json` and `reports/unit_test_results.json`.

## Commands and environment

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B 18_independent_training_pipeline/scripts/run_unit_tests.py
& '.\.venv-ilipar-dw\Scripts\python.exe' -B 18_independent_training_pipeline/scripts/run_preflight.py
& '.\.venv-ilipar-dw\Scripts\python.exe' -B 18_independent_training_pipeline/scripts/run_training.py
```

Actual environment (`reports/preflight_results.json:environment`): Python 3.11.9, PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, NumPy 2.4.6, CUDA runtime 12.8, NVIDIA GeForce RTX 5060 Laptop GPU, Windows build 26200. No dependency was installed this round.

## Checks and outcomes

| Check | Input and method | Expected | Actual result and evidence | Status |
|---|---|---|---|---|
| Protocol/dataset identity | Hash protocol, stream SHA-256 over manifest, read existing `COMPLETE`, verification and independent recheck; `pipeline/data_io.py:66-101`, `scripts/run_preflight.py:28-50` | Frozen version and 509,835 complete images | Protocol `c9db29…9c968c6`; manifest `2bbbe75…3a842d` / 910,284,916 bytes; builder and recheck each 509,835; `reports/preflight_results.json:dataset,build_evidence` | PASS |
| Class order | Synthetic `ImageFolder` on train/val/test with five folders; `tests/test_pipeline.py:test_synthetic_loader_all_splits_and_classes` | normal=0,dos=1,fuzzy=2,gear=3,rpm=4 | Exact mapping on three splits; 15 tests passed in `reports/unit_test_results.json` | PASS |
| Real image decode | Five train and five val PNGs from SHA-bound Round 17 list; `pipeline/data_io.py:24-34,103-120` | RGB 9×9 → float32 `[3,9,9]`, finite `[0,1]` | Ten of ten in `reports/preflight_results.json:sample_summary` | PASS |
| Strict image rejection | Synthetic grayscale and wrong-size PNGs; `tests/test_pipeline.py:test_strict_png_loader_rejects_non_rgb_and_wrong_size` | Reject | Both rejected | PASS |
| Temporal ordering | 243 numbered values, PNG roundtrip then two sequence modes; `scripts/run_preflight.py:69-85` | Correct 243/243, historical 240 mismatches | Correct 243/243; historical 3/243 matches, 240 mismatches; `reports/preflight_results.json:temporal_matrix` | PASS |
| Model identity | Instantiate registry entries, compare original/adapted parameter and state shapes; `pipeline/model_factory.py:63-72` | 11 matches | 11/11 match; per-model totals in `reports/preflight_results.json:models` | PASS |
| CPU/CUDA forwards | Per model: batch-2 zero tensor and two preselected train + two val images; no gradients; `scripts/run_preflight.py:53-120` | Finite `[2,5]`, same device | 11/11 models on **both** CPU and CUDA; model, input, labels, logits and CE on same device; `reports/preflight_results.json:models.*.devices` | PASS |
| CE interface | Raw logits and long labels `[0,4]`; `scripts/run_preflight.py:53-68` | Finite scalar, no tuple passed | All dummy/train/val loss values finite; `reports/preflight_results.json:models` | PASS |
| Original historical-order equivalence | Same state_dict and bounded input, `rtol=1e-5`, `atol=1e-6`; `scripts/run_preflight.py:122-149` | 9 adapted historical forwards match | DW/ST, 3 IDW, 3 IST and CANet all `max_abs=0.0`; `reports/preflight_results.json:historical_order_equivalence` | PASS |
| Checkpoint safety | Synthetic DWPar in `TemporaryDirectory`, atomic no-overwrite save, `weights_only=True`, `strict=True`; `tests/test_pipeline.py:test_checkpoint_atomic_strict_roundtrip_in_tempdir` | Exact keys/values, reject incompatible model and overwrite | Passed; synthetic file cleaned with temp directory | PASS |
| Authorization gate | Template flag false, missing research fields; `tests/test_pipeline.py:test_training_authorization_gate` | Cannot train | Rejected as designed; no epoch executed | PASS |
| Default training CLI | Call without `--execute-training`; `scripts/run_training.py` | Preflight only | Printed `mode=preflight_only,status=PASS,models=11,training_executed=false`; no outputs or weights | PASS |
| Test split pixels | Only directory names and frozen metadata; `pipeline/data_io.py:78-86` | No test PNG decoding | `test_pixels_read=false` in `reports/preflight_results.json` | PASS |

The final test runner recorded **15 run, 15 passed, 0 failures, 0 errors, 0 skipped** (`reports/unit_test_results.json`). A development run initially failed two baseline subtests because the factory treated `efficientnet_b0` and `mobilenet_v3_small` as classes; the new-only factory now instantiates those functions directly (`pipeline/model_factory.py:51-57`). The final run above passed; no historical source was changed.

## Limits

The 11-model checks establish a usable bounded forward/loss path, not gradient correctness, convergence, accuracy, latency, historical checkpoint performance or full-dataset loader throughput (`scripts/run_preflight.py`, `reports/preflight_results.json`). The training loop, scheduler, interruption resume, actual best-checkpoint selection and full test evaluation remain **NOT RUN** (`pipeline/trainer.py:70-144`). `reports/preflight_results.json` records zero backward calls, zero optimizer steps, zero formal checkpoints and no test pixels; these counters describe the controlled preflight path.
