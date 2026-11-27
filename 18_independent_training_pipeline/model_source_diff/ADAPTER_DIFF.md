# Forward adapter differences from reviewed historical sources

This is a source-to-adapter map, not an edit to historical files. `pipeline/model_factory.py:18-30` hashes each original source against `configs/model_registry.json`; `source_sha256_manifest.csv` gives all seven exact hashes. `pipeline/model_factory.py:63-72` and `reports/preflight_results.json:models` show identical original/adapted state keys, shapes and parameters for all 11 registry entries.

| Historical implementation | Independent location | Change and rationale | Evidence |
|---|---|---|---|
| `LiPar-main/DWParNet/par_DWconv2.py:48-66` `ParDW.forward` | `models/forward_adapters.py:56-65` | Remove internal CUDA Event timing and tuple return; use same spatial layers, return logits. | `reports/preflight_results.json:historical_order_equivalence.DWPar` max abs 0.0. |
| `LiPar-main/new/DW_new/DWpar_new.py:166-184,236-258,310-328` three `ParDW_*` forwards | `models/forward_adapters.py:56-65` | Same as above, without changing width/CBR structure or weights. | Three IDW entries each have original/adapted state parity and max abs 0.0 in preflight JSON. |
| `LiPar-main/STParNet/par_DW_LSTM4.py:94-163` `ParDWLSTM.forward` | `models/forward_adapters.py:45-65` | Preserve spatial image input/fusion; make temporal order selectable; create h0/c0 with `seq.new_zeros`; remove internal timing. | `reports/preflight_results.json:temporal_matrix,historical_order_equivalence.STPar`. |
| `LiPar-main/new/ST_new/STpar_new.py:173-199,258-283,342-369` three `ParST_*` forwards | `models/forward_adapters.py:45-65` | Preserve spatial/GRU/fusion; select temporal order; device-match h0; remove timing. | Three IST entries in preflight JSON, each state parity and max abs 0.0 historical mode. |
| `LiPar-main/BaselineModels/CANet/CANet.py:31-43` | `models/forward_adapters.py:39-45` | Preserve LSTM and FC modules; select temporal order; device-match h0/c0. | CANet original/adapted state parity and max abs 0.0 historical mode. |
| `LiPar-main/BaselineModels/EfficientNet/EfficientNet.py`, `LiPar-main/BaselineModels/MobileNetV3/model_v3.py` | `pipeline/model_factory.py:51-57` | Original factory and forward retained; standard native 9×9 inputs in this protocol. | Both CPU/CUDA `[2,5]` forward+loss checks in preflight JSON. |

The adapter is a subclass of the reviewed historical class only where a forward override is needed (`models/forward_adapters.py:30-65`). It uses original modules and parameter names, which keeps `state_dict` layout stable. The source itself is read as code with an exact SHA guard, so later source changes require a registry review rather than silently altering the experiment (`pipeline/model_factory.py:18-30`).

The `correct` temporal mode intentionally changes input ordering relative to historical mode; therefore its predictions are **not** claimed equivalent. The historical-mode equality check proves only bounded forward equivalence with identical current random weights and inputs (`scripts/run_preflight.py:122-149`); no old weight or accuracy comparison was made.
