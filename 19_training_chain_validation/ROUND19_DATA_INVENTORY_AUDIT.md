# Round 19 real filesystem inventory and loader audit

The independent scanner (`r19/inventory.py:inventory_all_cells`) enumerated all 15 actual split/class directories under `data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/images/`. It inspected every directory entry with `os.scandir`/no-follow stat, checked PNG extension, regular-file/reparse state, zero bytes and unexpected subdirectories, and compared counts with the frozen protocol (`18_independent_training_pipeline/pipeline/constants.py:17-21`). It did not decode all PNGs. The full small result, including each cell's enumeration time, is `reports/dataset_inventory.json` (SHA-256 `65300eeb14ac4369b0cf354ee77d2f907c52266cbfd7317aaa8c84c86845c2ea`).

| Split | Normal | DoS | Fuzzy | Gear | RPM | Total |
|---|---:|---:|---:|---:|---:|---:|
| Train | 164,301 | 25,303 | 32,550 | 41,765 | 45,076 | 308,995 |
| Val | 56,110 | 7,575 | 6,929 | 13,658 | 15,194 | 99,466 |
| Test | 58,073 | 6,870 | 7,849 | 13,465 | 15,117 | 101,374 |
| Total | 278,484 | 39,748 | 47,328 | 68,888 | 75,387 | **509,835** |

All 15 actual counts matched. The scanner found **0** non-PNG/abnormal entries, **0** zero-byte entries and no unexpected class directory; sum of recorded cell enumeration times was **0.697 seconds** (`reports/dataset_inventory.json:cells`). The protocol and 910,284,916-byte manifest were checked by streamed SHA before enumeration via `pipeline.data_io.inspect_frozen_dataset(hash_manifest=True)` (`r19/inventory.py:inventory_all_cells`, `reports/dataset_inventory.json:identity`). These counts are filesystem evidence, separate from the prior build marker.

Train production `ImageFolder` created **308,995** sample paths with `RandomSampler`; val created **99,466** with `SequentialSampler`. Both used the strict `pipeline.data_io.load_png` function and explicit mapping `normal=0,dos=1,fuzzy=2,gear=3,rpm=4`. Fixed five-class `Subset` batches each decoded five real train/val PNGs as `[5,3,9,9]` float32, labels `[0,1,2,3,4]`, finite pixel values in `[0,1]` (`r19/inventory.py:verify_loaders_and_sample`; `reports/dataset_inventory.json:loaders,samples`). The identical batches were used for every model.

The deterministic selection was fixed before model execution with seed `20261128` and per-cell SHA-256 indexing (`r19/inventory.py:inventory_all_cells`). Ten exact relative paths, file SHA-256 and tensor ranges are in `reports/fixed_sample_manifest.json`, byte-identical to the ignored output copy; SHA-256 `e15ac922a91f267b49c377e85fddbd5b40c22b6c7dd08767d7d5656c36b128cb`. The test split was enumerated only; `test_pixels_read=false` in inventory and gradient results. No test DataLoader was iterated.
