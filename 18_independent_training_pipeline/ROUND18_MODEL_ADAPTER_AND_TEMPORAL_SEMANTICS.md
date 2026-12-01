# Round 18 model adapters and temporal semantics

## Registry and structural identity

The registry is derived from `17_model_source_training_audit/model_registry.csv` and its source hashes by `scripts/generate_registry.py`; `configs/model_registry.json` specifies the exact class/factory, constructor arguments, model category and SHA. `pipeline/model_factory.py:18-30` refuses source-hash drift. All 11 adapted/original `state_dict` keys and tensor shapes match; the parameter totals below are from actual instantiation (`reports/preflight_results.json:models.*.structure`) and agree with Round 17 inventory.

| Model | Historical class or factory; source | Parameters | Adapter |
|---|---|---:|---|
| DWPar | `ParDW`; `LiPar-main/DWParNet/par_DWconv2.py` | 2,427,813 | spatial |
| STPar | `ParDWLSTM`; `LiPar-main/STParNet/par_DW_LSTM4.py` | 374,410 | temporal |
| IDWPar_100/075/050 | `ParDW_100/_075/_050`; `LiPar-main/new/DW_new/DWpar_new.py` | 2,430,117 / 1,370,045 / 611,669 | spatial |
| ISTPar_100/075/050 | `ParST_100/_075/_050`; `LiPar-main/new/ST_new/STpar_new.py` | 373,226 / 272,514 / 178,586 | temporal |
| CANet | `CANet`; `LiPar-main/BaselineModels/CANet/CANet.py` | 6,125 | temporal |
| EfficientNetB0 | `efficientnet_b0` factory; `LiPar-main/BaselineModels/EfficientNet/EfficientNet.py` | 4,013,953 | original forward |
| MobileNetV3Small | `mobilenet_v3_small` factory; `LiPar-main/BaselineModels/MobileNetV3/model_v3.py` | 1,522,981 | original forward |

Exact source SHA-256 values and byte lengths are in `source_sha256_manifest.csv`. Historical class/function names and parameters are also recorded in `configs/model_registry.json`. No historical source file was edited; all forward changes are isolated in `models/forward_adapters.py`, exposed through `pipeline/model_adapters.py` and applied by `pipeline/model_factory.py:40-61`.

## Forward changes relative to historical code

- DWPar and the IDW width variants: remove CUDA Event timing, retain the same three spatial branches, convolution, pool, dropout and classifier, and return Tensor logits (`models/forward_adapters.py:56-65`; historical `LiPar-main/DWParNet/par_DWconv2.py:48-66`, `LiPar-main/new/DW_new/DWpar_new.py:166-184,236-258,310-328`).
- STPar and IST variants: keep original image for all three spatial branches; use a separate `[N,27,9]` sequence for LSTM/GRU; allocate hidden/cell states on the sequence's device/dtype; keep original two-head mean fusion (`models/forward_adapters.py:45-65`; historical `LiPar-main/STParNet/par_DW_LSTM4.py:94-163`, `LiPar-main/new/ST_new/STpar_new.py:173-199,258-283,342-369`).
- CANet: use the same LSTM/FC modules and `num_layers=1`, with explicit temporal sequence and device-matched hidden/cell state (`models/forward_adapters.py:39-45`; historical `LiPar-main/BaselineModels/CANet/CANet.py:15-43`).
- EfficientNet/MobileNet are reviewed factory functions, instantiated directly rather than subclassed (`pipeline/model_factory.py:51-57`). Their native 9×9 forward passes, but the historical 224×224 input regime is separate (`17_model_source_training_audit/ROUND17_BASELINE_AUDIT.md:11`).

`forward_logits()` accepts original Tensor or `(logits,timetime)` output, rejects malformed/nonfinite logits, and passes the `[N,5]` Tensor directly to CE without softmax (`models/forward_adapters.py:18-28`; `scripts/run_preflight.py:53-66`).

## Temporal modes and checks

- `historical`: CHW direct `reshape(N,27,9)`; `correct`: `permute(0,2,3,1).contiguous().reshape(N,27,9)` (`models/forward_adapters.py:6-16`). The mode is mandatory for STPar, IST variants and CANet (`pipeline/model_factory.py:40-49`). Different modes require distinct experiment IDs and checkpoints (`configs/model_registry.json:temporal_modes`; `pipeline/checkpoint.py:12-17`).
- Numbered 27×9 → RGB PNG → ToTensor → sequence: correct mode recovered **243/243** values, historical mode matched **3/243** and misplaced **240/243** (`scripts/run_preflight.py:69-85`; `reports/preflight_results.json:temporal_matrix`; `tests/test_pipeline.py:test_sequence_png_roundtrip_and_historical_difference`).
- With identical randomly initialized `state_dict`, the historical-order adapter matched the original output exactly (`max_abs=0`) for DWPar, STPar, all three IDW variants, all three IST variants and CANet on bounded input (`scripts/run_preflight.py:122-149`; `reports/preflight_results.json:historical_order_equivalence`). This is a forward-equivalence check, not accuracy or training reproducibility.
- All 11 models passed finite `[2,5]` logits and CE on CPU/CUDA dummy and preselected real train/val images (`reports/preflight_results.json:models`). The hidden-state device follows the input tensor (`models/forward_adapters.py:42-51`).

STPar vs ISTPar changes both recurrent cell and spatial branch, so it is not a single-factor LSTM/GRU experiment (`17_model_source_training_audit/ROUND17_MODEL_ARCHITECTURE_AUDIT.md:22-26`). No ablation was run.
