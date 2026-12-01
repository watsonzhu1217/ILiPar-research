# Round 21: bounded GPU resource check

`scripts/run_resource_probe.py` loaded one real Train batch of 32 using `make_loader()`, then `r21.resource_probe.measure_one()` constructed a fresh model for each of 11 models × batch 8/16/32. Each setting used one warm-up and two timed FP32 CUDA forward/CE/backward passes, checked finite nonzero gradients and exact state restoration, and recorded allocated/reserved peak memory and free memory. **33/33 settings passed**, with no OOM and no optimizer creation/step. Complete per-model measurements are in `reports/resource_probe_results.json`.

| Batch | Max peak allocated | Max peak reserved | Mean two-pass model time range | Train steps/epoch | 11 models × 3 seeds × 30 epochs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 129,590,272 B | 186,646,528 B | 0.003289–0.046977 s | 38,625 | 38,238,750 steps |
| 16 | 132,439,552 B | 188,743,680 B | 0.003193–0.045669 s | 19,313 | 19,119,870 steps |
| 32 | 141,545,472 B | 195,035,136 B | 0.003306–0.047984 s | 9,657 | 9,560,430 steps |

Batch 16 passed all models with ample free GPU memory in this bounded check, so it remains a technically feasible **candidate**, not an approved training parameter. The measured interval excludes Adam updates, complete DataLoader traversal, full Validation, checkpoint writes, scheduling and longer-run thermal/allocator effects. Multiplying the 19,119,870 planned steps by bounded compute timings gives only a rough arithmetic span of about 17–243 hours; actual training may lie outside it. This is `EXTRAPOLATION_ONLY`, not an epoch speed benchmark or a resource commitment. The 8 and 32 batch alternatives are sensitivity candidates, not automatic replacements.
