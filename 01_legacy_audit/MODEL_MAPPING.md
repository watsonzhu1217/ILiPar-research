# Model mapping and source-level architecture

The paper-style labels below are mapped to code by role. The source does **not** define literal classes `DWPar`, `IDWPar`, `STPar`, or `ISTPar`; the actual classes are `ParDW`, `ParDWLSTM`, `ParDW_100/_075/_050`, and `ParST_100/_075/_050`.

| Requested name / code mapping | Implementation and I/O | Training / test / weights / result evidence |
|---|---|---|
| DWPar = original spatial model | `LiPar-main/DWParNet/par_DWconv2.py:15`, `ParDW`. Input image is `[N,3,9,9]` (prediction script line 68 comment); three branches emit 64, 256, 192 channels; concatenate 512, `ConvBN(512,512)`, adaptive pool, dropout .5, `Linear(512,5)` (lines 19--44). Output logits `[N,5]`. | Train `DWParNet/train.py:10,61`; test `predict.py:13,49--52`; exact weight `weight_res_seq/ParDWconv2.pth` (9,752,181 B); 15-epoch training log `开题用/15epoch复现.txt`. |
| IDWPar = improved spatial full-width model | `new/DW_new/DWpar_new.py:278`, `ParDW_100`. Input `[N,3,9,9]`; three 64/256/192-channel branches, each depthwise stage is `CBRblock`; concat 512, `ConvBN(512,512)`, pool, dropout, `Linear(512,5)` (lines 279--325). Output `[N,5]` plus a timing scalar. | Nominal trainer `DWtrain_new.py:10,63` (but instantiates `_075`, and its save is commented); test `DWprediction_new_class.py:14,51--56`; weights `_100_epoch15(. _NS).pth`; logged full-width result `ILiPar/v7(Eng.v1)/DWorigin_100_predict.txt`. |
| STPar = original spatio-temporal model | `STParNet/par_DW_LSTM4.py:52`, `ParDWLSTM`: reshape `[N,3,9,9]` to `[N,27,9]` (line 99); `LSTM(9,32,2)`, `Linear(32,5)`; same 64/256/192 spatial branches, concat 512, `ConvBN(512,64)`, pool/dropout, `Linear(64,5)`, then `(temporal+spatial)/2` (lines 60--89, 116--153). Output `[N,5]` plus timing scalar. | Train `train_LSTM.py:11,58`; test `predict_LSTM.py:16,54--59`; weights `ParDWLSTM7_20_.pth` and `_CPU.pth`; logged result `STorigin_100_predict.txt`. |
| ISTPar = improved spatio-temporal full-width model | `new/ST_new/STpar_new.py:304`, `ParST_100`: same input reshape `[N,27,9]`; `GRU(9,32,2)`, `Linear(32,5)`; three CBRblock spatial branches 64/256/192, concat 512, **`ConvBN(512,64)`**, pool/dropout, `Linear(64,5)`, equal logit average (lines 308--360 and 362--369). | Nominal trainer `STtrain_new.py:11,62` (instantiates `_075`); test `STprediction_new.py:14,55--60`; `ParSTnew_100_epoch15.pth`; logged output `STorigin_100_predict.txt`. |
| IDWPar_075 | `ParDW_075`, `DWpar_new.py:134--202`: image input and output 5 logits as above, branches 48/192/144; concat/final ConvBN/FC are 384/384/384 (lines 137--183). | Trainer imports it and selects it (`DWtrain_new.py:10,63`); test selects it (`DWpredict_new.py:13,50--55`); `_075_epoch15(. _NS).pth` exists; `DWorigin_075_predict.txt` exists. |
| IDWPar_050 | `ParDW_050`, `DWpar_new.py:203--274`: branches 32/128/96; concat/final ConvBN/FC = 256/256/256; 5 logits. | Trainer imports it but does not select it; no checked-in test script instantiates it; both `_050_epoch15(. _NS).pth` exist; `DWorigin_050_predict.txt` exists. |
| ISTPar_075 | `ParST_075`, `STpar_new.py:135--217`: GRU input 9, caller parameters hidden=32/layers=2, 48/192/144 spatial branches; concat 384 then `ConvBN(384,64)`, spatial FC 64→5, equal averaging. | Trainer imports/selects it (`STtrain_new.py:11,62`); checked test scripts import it but select `_100` / `_050`; `_075_epoch15.pth` exists; `STorigin_075_predict.txt` exists. |
| ISTPar_050 | `ParST_050`, `STpar_new.py:219--300`: GRU input 9, 32/128/96 branches; concat 256 then `ConvBN(256,64)`, spatial FC 64→5; equal averaging. | Trainer imports it, but selects `_075`; `STprediction_reliability.py:14,90--95` selects `_050`; `_050_epoch15.pth` exists; `STorigin_050_predict.txt` exists. |

`input_size=9`, `hidden_size=32`, `num_layers=2`, `num_classes=5`, and batch size 32 are explicit in original ST scripts (`STParNet/train_LSTM.py:15--21`) and the improved test scripts set the same values immediately below `main()` (`STprediction_new.py:20--27`; model class itself accepts them as constructor arguments).

## Structural reparameterization: code mapping

```
Training CBRblock (deploy=False)
  rbr_dense = 3×3 grouped Conv(no bias) + BatchNorm
  rbr_1x1  = 1×1 grouped Conv(no bias) + BatchNorm
  rbr_identity = BatchNorm only, iff in_channels == out_channels AND stride == 1
  output = ReLU6(dense(x) + 1x1(x) + identity(x))
                |
                v  CBRblock.get_equivalent_kernel_bias()
  fold each Conv+BN: W' = W * gamma/sqrt(var+eps),
                     b' = beta - mean*gamma/sqrt(var+eps)
  pad 1×1 kernel to 3×3; turn identity BN into centred 3×3 identity kernel;
  sum three kernels and biases
                |
                v  CBRblock.switch_to_deploy()
Inference CBRblock
  rbr_reparam = one biased 3×3 grouped Conv; output = ReLU6(rbr_reparam(x))
  rbr_dense/rbr_1x1/rbr_identity deleted
```

This is implemented identically in `new/DW_new/DWpar_new.py:31--132` and `new/ST_new/STpar_new.py:32--133`.

* The 3×3 and 1×1 branches are real runtime modules: construction is lines 50--53 and their sums are executed at line 71/72. The identity is real only in eligible blocks, constructed at lines 48--49 / 49--50. All project CBRblock call sites use stride 2, 4 or 8 (`DWpar_new.py:140,145,147,152,154,156`), hence their identity branch is `None`; this is exactly the requested `stride != 1` condition, not an assumption.
* BN folding covers the 3×3 and 1×1 Conv+BN pairs and, when present, the identity BN. `_fuse_bn_tensor` reads `running_mean`, `running_var`, affine `weight`/`bias`, and `eps` at lines 85--111 / 86--112.
* Fusion is actually called for improved prediction: after `load_state_dict`, `DWpredict_new.py:53--55`, `DWprediction_new_class.py:54--56`, `STprediction_new.py:59--60`, `STprediction_new_class.py:58--59`, and `STprediction_reliability.py:94--95` call `net.switch_to_deploy()`.
* No code performs `torch.save` after a `switch_to_deploy`; no identified `.pth` filename says deploy. Thus fusion is in-memory for evaluation, not an independently persisted deploy model.
* No code compares a pre-fusion output to a fused output (no `allclose`, error metric, or paired assertion). `test_for_all.py:143--184` demonstrates switching and rough elapsed time, but does not test equality.

## Width scaling: what actually changes

It is **not PW-only scaling**. Every explicit spatial width is scaled exactly: full `[64,128,256,32,96,192,512]`; .75 `[48,96,192,24,72,144,384]`; .50 `[32,64,128,16,48,96,256]`. Compare `DWpar_new.py:137--162`, `203--231`, `279--304`. This includes the first 1×1 pointwise Conv, the depthwise channel count/groups, intermediate pointwise Conv, concatenated channel count, final ConvBN, and DW classifier input.

For ISTPar the branch widths use those same vectors (`STpar_new.py:144--169`, `228--253`, `311--336`), but its final spatial projection is fixed at 64 for all widths: `ConvBN(384,64)` / `ConvBN(256,64)` / `ConvBN(512,64)` and `Linear(64,5)`. GRU input, hidden size and layer count are constructor arguments and no width class changes them (`self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)` at lines 141,225,308). Therefore no code supports a claim that hidden size or GRU input width scales with .75/.50.

## STPar versus ISTPar: not a strict LSTM-vs-GRU control

They share raw input `[N,3,9,9]`, reshaping `[N,27,9]`, the caller values 9/32/2/5, three spatial branches with 64/256/192 outputs, adaptive pooling, dropout .5, two 5-logit heads, and equal averaging. Evidence: original `par_DW_LSTM4.py:60--89,99--153`; improved `STpar_new.py:308--369`.

They differ in more than recurrent cell: `nn.LSTM` becomes `nn.GRU`, **and** every original spatial depthwise `ConvBNReLU` (a single Conv+BN+ReLU6) is replaced with 3×3+1×1 CBRblock branches (`par_DW_LSTM4.py:64--83` vs `STpar_new.py:311--330`), which prediction then fuses. They also use distinct code paths/scripts and separately trained weights. Hence this is **not** a strict LSTM-vs-GRU control-variable experiment. The missing control is a same-spatial-architecture, same preprocessing/split/seed/training recipe comparison that switches only `nn.LSTM` ↔ `nn.GRU` (ideally repeated across documented seeds).

## Unresolved Questions

1. The requested paper labels are not literal identifiers in code; the role mapping above is traceable but cannot prove a manuscript's nomenclature without examining the manuscript text.
2. `STpar_new.py` and the older `STpar_new_branch.py` both define overlapping `ParST_*` experiments. The active train/test imports select `STpar_new.py`, not `STpar_new_branch.py`; no provenance explains the latter file's final status.
