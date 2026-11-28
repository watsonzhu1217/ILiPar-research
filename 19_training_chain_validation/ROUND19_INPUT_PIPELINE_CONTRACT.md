# Round 19 input pipeline contract

This round tests the existing `ILiPar-B-C-v1.0` data and Round 18 `ToTensor` input, without changing preprocessing. Source: `18_independent_training_pipeline/pipeline/constants.py`, `pipeline/data_io.py:24-63`; frozen protocol `11_dataset_builder_pilot/frozen_protocol_v1.json` SHA `c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6`.

- Run ID `ilipar-bc-v1-full-20261127-223453`; manifest SHA `2bbbe75dc762093cc3810dd0455f30adb98fd9ccedc01317270d11a7ee3a842d`. `inspect_frozen_dataset(hash_manifest=True)` streams the manifest SHA and checks protocol/completion (`18_independent_training_pipeline/pipeline/data_io.py:66-101`).
- Input is strict RGB 9×9 PNG. `load_png()` returns float32 `[3,9,9]` in `[0,1]` using `transforms.ToTensor()`, without extra normalization, resize or augmentation (`18_independent_training_pipeline/pipeline/data_io.py:24-34`). Batched input is `[N,3,9,9]`.
- Label order is fixed `normal=0,dos=1,fuzzy=2,gear=3,rpm=4`, overriding alphabetical ImageFolder order (`18_independent_training_pipeline/pipeline/constants.py:14-16`, `pipeline/data_io.py:36-45`). Train production loader is shuffled and val loader sequential (`pipeline/data_io.py:47-63`). The fixed smoke batch uses a separate `Subset`, leaving production loader settings intact (`r19/inventory.py:verify_loaders_and_sample`).
- `r19/inventory.py:inventory_all_cells()` enumerates every actual file in each split/class directory, checks extensions, regular-file/reparse status and zero bytes, and compares counts with frozen `EXPECTED_COUNTS`. It does **not** decode all images. It selects one train and one val PNG per class using SHA-256 of `20261128:split:class` modulo the sorted filename count; selection is fixed before model output and is not optimized for results. `scripts/run_inventory.py` records paths, file SHA and actual tensor checks in ignored outputs.
- Test is enumerated for path/count/metadata integrity only. No `test` DataLoader iteration or test pixel decoding is performed by `r19/inventory.py` or `scripts/gradient_smoke.py`; result JSON must record `test_pixels_read=false`.

Expected counts from `18_independent_training_pipeline/pipeline/constants.py:17-21` and frozen protocol:

| Split | Normal | DoS | Fuzzy | Gear | RPM | Total |
|---|---:|---:|---:|---:|---:|---:|
| Train | 164301 | 25303 | 32550 | 41765 | 45076 | 308995 |
| Val | 56110 | 7575 | 6929 | 13658 | 15194 | 99466 |
| Test | 58073 | 6870 | 7849 | 13465 | 15117 | 101374 |

These frozen expected counts were independently matched against all 15 actual filesystem cells by `scripts/run_inventory.py` before the gradient run. The measured counts, per-cell enumeration times, file-type checks and reader results are in `reports/dataset_inventory.json`; the full result is described in `ROUND19_DATA_INVENTORY_AUDIT.md`. Count mismatch would have stopped the gradient stage; metadata alone was insufficient.
