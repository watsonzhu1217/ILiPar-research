# Round 26-A: 39-task final matrix

Derived by `audit_round26a.py` from `engine/common.py::matrix()`, the frozen registries and proposal. These are prospective tasks, not completed experiments.

| Experiment ID | Model | Seed | Purpose | Comparison / treatment reuse | Val selector | Paper use |
| --- | --- | ---: | --- | --- | --- | --- |
| `DWPar-20261128` | `DWPar` | 20261128 | original spatial baseline | main model / shared protocol | val macro-F1 | spatial original-vs-improved |
| `DWPar-20261129` | `DWPar` | 20261129 | original spatial baseline | main model / shared protocol | val macro-F1 | spatial original-vs-improved |
| `DWPar-20261130` | `DWPar` | 20261130 | original spatial baseline | main model / shared protocol | val macro-F1 | spatial original-vs-improved |
| `STPar-20261128` | `STPar` | 20261128 | original spatial-temporal baseline | main model / shared protocol | val macro-F1 | combined ST-vs-IST package |
| `STPar-20261129` | `STPar` | 20261129 | original spatial-temporal baseline | main model / shared protocol | val macro-F1 | combined ST-vs-IST package |
| `STPar-20261130` | `STPar` | 20261130 | original spatial-temporal baseline | main model / shared protocol | val macro-F1 | combined ST-vs-IST package |
| `IDWPar_100-20261128` | `IDWPar_100` | 20261128 | improved spatial treatment for C2 | main model / shared protocol | val macro-F1 | multi-branch package and C2 |
| `IDWPar_100-20261129` | `IDWPar_100` | 20261129 | improved spatial treatment for C2 | main model / shared protocol | val macro-F1 | multi-branch package and C2 |
| `IDWPar_100-20261130` | `IDWPar_100` | 20261130 | improved spatial treatment for C2 | main model / shared protocol | val macro-F1 | multi-branch package and C2 |
| `IDWPar_075-20261128` | `IDWPar_075` | 20261128 | 75% registered spatial width | main model / shared protocol | val macro-F1 | width-package comparison |
| `IDWPar_075-20261129` | `IDWPar_075` | 20261129 | 75% registered spatial width | main model / shared protocol | val macro-F1 | width-package comparison |
| `IDWPar_075-20261130` | `IDWPar_075` | 20261130 | 75% registered spatial width | main model / shared protocol | val macro-F1 | width-package comparison |
| `IDWPar_050-20261128` | `IDWPar_050` | 20261128 | 50% registered spatial width | main model / shared protocol | val macro-F1 | width-package comparison |
| `IDWPar_050-20261129` | `IDWPar_050` | 20261129 | 50% registered spatial width | main model / shared protocol | val macro-F1 | width-package comparison |
| `IDWPar_050-20261130` | `IDWPar_050` | 20261130 | 50% registered spatial width | main model / shared protocol | val macro-F1 | width-package comparison |
| `ISTPar_100-20261128` | `ISTPar_100` | 20261128 | improved temporal treatment for C4 | main model / shared protocol | val macro-F1 | combined package and C4 |
| `ISTPar_100-20261129` | `ISTPar_100` | 20261129 | improved temporal treatment for C4 | main model / shared protocol | val macro-F1 | combined package and C4 |
| `ISTPar_100-20261130` | `ISTPar_100` | 20261130 | improved temporal treatment for C4 | main model / shared protocol | val macro-F1 | combined package and C4 |
| `ISTPar_075-20261128` | `ISTPar_075` | 20261128 | 75% registered temporal width | main model / shared protocol | val macro-F1 | width-package comparison |
| `ISTPar_075-20261129` | `ISTPar_075` | 20261129 | 75% registered temporal width | main model / shared protocol | val macro-F1 | width-package comparison |
| `ISTPar_075-20261130` | `ISTPar_075` | 20261130 | 75% registered temporal width | main model / shared protocol | val macro-F1 | width-package comparison |
| `ISTPar_050-20261128` | `ISTPar_050` | 20261128 | 50% registered temporal width | main model / shared protocol | val macro-F1 | width-package comparison |
| `ISTPar_050-20261129` | `ISTPar_050` | 20261129 | 50% registered temporal width | main model / shared protocol | val macro-F1 | width-package comparison |
| `ISTPar_050-20261130` | `ISTPar_050` | 20261130 | 50% registered temporal width | main model / shared protocol | val macro-F1 | width-package comparison |
| `CANet-20261128` | `CANet` | 20261128 | external comparison baseline | main model / shared protocol | val macro-F1 | same-data model comparison |
| `CANet-20261129` | `CANet` | 20261129 | external comparison baseline | main model / shared protocol | val macro-F1 | same-data model comparison |
| `CANet-20261130` | `CANet` | 20261130 | external comparison baseline | main model / shared protocol | val macro-F1 | same-data model comparison |
| `EfficientNetB0-20261128` | `EfficientNetB0` | 20261128 | external comparison baseline | main model / shared protocol | val macro-F1 | same-data model comparison |
| `EfficientNetB0-20261129` | `EfficientNetB0` | 20261129 | external comparison baseline | main model / shared protocol | val macro-F1 | same-data model comparison |
| `EfficientNetB0-20261130` | `EfficientNetB0` | 20261130 | external comparison baseline | main model / shared protocol | val macro-F1 | same-data model comparison |
| `MobileNetV3Small-20261128` | `MobileNetV3Small` | 20261128 | external comparison baseline | main model / shared protocol | val macro-F1 | same-data model comparison |
| `MobileNetV3Small-20261129` | `MobileNetV3Small` | 20261129 | external comparison baseline | main model / shared protocol | val macro-F1 | same-data model comparison |
| `MobileNetV3Small-20261130` | `MobileNetV3Small` | 20261130 | external comparison baseline | main model / shared protocol | val macro-F1 | same-data model comparison |
| `IDWPar_100_SB-20261128` | `IDWPar_100_SB` | 20261128 | C2 single-branch control | IDWPar_100 | val macro-F1 | C2 multi-vs-single branch |
| `IDWPar_100_SB-20261129` | `IDWPar_100_SB` | 20261129 | C2 single-branch control | IDWPar_100 | val macro-F1 | C2 multi-vs-single branch |
| `IDWPar_100_SB-20261130` | `IDWPar_100_SB` | 20261130 | C2 single-branch control | IDWPar_100 | val macro-F1 | C2 multi-vs-single branch |
| `ISTPar_100_LSTM-20261128` | `ISTPar_100_LSTM` | 20261128 | C4 same-backbone LSTM control | ISTPar_100 | val macro-F1 | C4 GRU-vs-LSTM |
| `ISTPar_100_LSTM-20261129` | `ISTPar_100_LSTM` | 20261129 | C4 same-backbone LSTM control | ISTPar_100 | val macro-F1 | C4 GRU-vs-LSTM |
| `ISTPar_100_LSTM-20261130` | `ISTPar_100_LSTM` | 20261130 | C4 same-backbone LSTM control | ISTPar_100 | val macro-F1 | C4 GRU-vs-LSTM |

C2 reuses each seed's `IDWPar_100` main treatment run; C4 reuses each seed's `ISTPar_100` main treatment run. No treatment is trained twice. All 39 rows share the proposal SHA, frozen dataset/manifest identity, 30-epoch maximum and Val macro-F1 selector. Test remains sealed.
