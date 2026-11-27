# Round 18 formal data and label contract

## Frozen identity

- Run ID: `ilipar-bc-v1-full-20261127-223453`; directory: `data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/`; images under its `images/{train,val,test}/{normal,dos,fuzzy,gear,rpm}/`. These are constants in `pipeline/constants.py:5-16` and checked as directory metadata in `pipeline/data_io.py:66-89`.
- Frozen protocol: `11_dataset_builder_pilot/frozen_protocol_v1.json`, version `ILiPar-B-C-v1.0`, SHA-256 `c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6`. The hash and protocol version passed `pipeline/data_io.py:72-77` in `reports/preflight_results.json:dataset`.
- Formal manifest: 910,284,916 bytes, SHA-256 `2bbbe75dc762093cc3810dd0455f30adb98fd9ccedc01317270d11a7ee3a842d`; checked with chunked hashing, not loaded into memory (`pipeline/data_io.py:16-21,90-98`; `reports/preflight_results.json:dataset`). `COMPLETE.json` reports `mode=full`, 509,835 images and the same manifest SHA; `verification.json` and `independent_recheck.json` each report 509,835 verified images (`scripts/run_preflight.py:28-50`; `reports/preflight_results.json:build_evidence`). This round did not rerun the full image-level verifier.

## Frozen cell counts

Source: `11_dataset_builder_pilot/frozen_protocol_v1.json:expected_total_counts`, checked against `pipeline/constants.py:17-21` and recorded in `reports/preflight_results.json:dataset.expected_counts`.

| Split | Normal | DoS | Fuzzy | Gear | RPM | Total |
|---|---:|---:|---:|---:|---:|---:|
| Train | 164,301 | 25,303 | 32,550 | 41,765 | 45,076 | 308,995 |
| Val | 56,110 | 7,575 | 6,929 | 13,658 | 15,194 | 99,466 |
| Test | 58,073 | 6,870 | 7,849 | 13,465 | 15,117 | 101,374 |
| Total | 278,484 | 39,748 | 47,328 | 68,888 | 75,387 | 509,835 |

## Input and output meaning

`CLASS_TO_INDEX` is explicitly `normal=0,dos=1,fuzzy=2,gear=3,rpm=4` (`pipeline/constants.py:14-16`), and `FixedClassImageFolder.find_classes()` overrides alphabetical ImageFolder order (`pipeline/data_io.py:36-45`). The synthetic test checks all three splits and five classes (`tests/test_pipeline.py:test_synthetic_loader_all_splits_and_classes`). Historical digit-label semantics and new directory order differ; the historical weights are not evaluated here (`17_model_source_training_audit/ROUND17_FINAL_SUMMARY.md:10`).

`load_png()` rejects anything other than RGB 9×9 and returns only ToTensor float32 `[3,9,9]`, finite and in `[0,1]` (`pipeline/data_io.py:24-34`). The future `make_loader()` uses this strict loader (`pipeline/data_io.py:47-63`), while preflight reads ten fixed train/val files from the SHA-bound Round 17 sample list (`pipeline/data_io.py:103-120`; `scripts/run_preflight.py:166-171`). All ten real samples passed those checks; their paths, labels, ranges and shapes are recorded in `reports/preflight_results.json:sample_summary`.

`test` was checked only for its directory names and frozen counts; no test PNG pixel was read in Round 18 (`pipeline/data_io.py:78-86`; `reports/preflight_results.json:test_pixels_read=false`). No augmentation, QuantileTransformer refit or ImageNet normalization occurs (`pipeline/data_io.py:24-34,58`; `configs/preflight_config.json:transform`).
