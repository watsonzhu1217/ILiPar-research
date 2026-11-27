# Round 18 independent training pipeline design

## Module flow

```mermaid
flowchart LR
  A[Approved config + explicit training flag] --> B[Authorization and frozen identity checks]
  B --> C[FixedClassImageFolder: RGB 9x9, fixed labels]
  B --> D[SHA-guarded model factory]
  C --> E[Train and validation loaders]
  D --> F[Isolated forward adapter]
  E --> G[Future trainer: CE, Adam]
  F --> G
  G --> H[Validation: macro-F1 and per-class metrics]
  H --> I[Atomic best checkpoint and epoch log]
```

All arrows after the authorization gate describe **future code paths**; this round invoked only the bounded preflight in `scripts/run_preflight.py`. The guard is the first operation after loading the config in `pipeline/trainer.py:87-92`. `scripts/run_training.py` defaults to preflight only and requires `--execute-training` for the future training path; the template retains `training_authorized=false`.

## Concrete interfaces

| Component | Implementation | Contract |
|---|---|---|
| Frozen identity | `pipeline/constants.py`; `pipeline/data_io.py:66-101` | Fixed run ID, protocol SHA, manifest SHA and 15 expected cell counts; stream manifest hash before future use. |
| Data loader | `pipeline/data_io.py:24-63` | Strict RGB 9×9 PNG → ToTensor `[3,9,9]` float32 `[0,1]`; explicit `normal,dos,fuzzy,gear,rpm` target order; shuffled train and unshuffled val/test. The custom loader avoids ImageFolder's silent RGB conversion. |
| Registry and factory | `configs/model_registry.json`; `pipeline/model_factory.py:14-73` | Allow-listed 11 historical source definitions; exact source SHA; original constructor args; parameter and state-key/shape comparisons. |
| Forward interface | `models/forward_adapters.py:6-65` | Extract `[N,5]` Tensor logits, reject nonfinite values and invalid shape; no timing tuple enters loss. Historical/correct temporal modes must be explicit. |
| Trainer | `pipeline/trainer.py:24-144` | Double authorization, frozen identity, safe output-directory restriction, seed, CE/Adam, train/val, best validation macro-F1, epoch JSONL, optional early stop. **Never run in Round 18.** |
| Evaluator | `pipeline/evaluator.py:10-34`; `pipeline/metrics.py:8-28` | Accuracy, macro-F1, five-class precision/recall/F1, confusion matrix, mean CE; no test-based model selection. AUROC is not implemented or reported. |
| Checkpoint | `pipeline/checkpoint.py:19-57` | Complete metadata, atomic no-overwrite hard-link finalization, `weights_only=True`, `strict=True`; synthetic temporary-directory check only. |
| Reproducibility | `pipeline/reproducibility.py:13-44` | Python/NumPy/Torch/CUDA seeds, DataLoader worker seed, cuDNN/determinism flags, environment record. GPU determinism is not claimed solely from seed setting. |

The intended final metric is validation macro-F1 because the frozen data are imbalanced (`11_dataset_builder_pilot/frozen_protocol_v1.json:expected_total_counts`; `pipeline/metrics.py:8-28`). Selection logic is in `pipeline/trainer.py:117-139`. Source-stratified false positives and short-DLC analysis require future manifest linkage and are not calculated here; overlapping temporal windows require block-level confidence intervals in subsequent evaluation.

## Current limits

- Scheduler and interrupted-training resume are explicitly rejected if configured (`pipeline/trainer.py:45-48`). Their behavior has not been implemented or tested; no silent acceptance is permitted.
- The training loop and its logging/checkpoint path were statically reviewed but not executed because this round forbids epochs and gradient updates (`pipeline/trainer.py:70-144`, `reports/preflight_results.json`).
- EfficientNet/MobileNet use their original 9×9-capable network definitions with the common native input. Their historical 224×224/ImageNet-normalized training inputs are a separate protocol (`17_model_source_training_audit/ROUND17_BASELINE_AUDIT.md:11-13`).
- No new model architecture, width, class count, hidden size, spatial branch or fusion formula was introduced (`pipeline/model_factory.py`, `models/forward_adapters.py`, `reports/preflight_results.json:models`).
