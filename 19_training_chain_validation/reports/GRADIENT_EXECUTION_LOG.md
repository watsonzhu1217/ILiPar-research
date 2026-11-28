# Round 19 gradient execution console transcript

Console transcript excerpt decoded from the PowerShell Tee-Object log; the local user path is redacted and the full original remains in ignored outputs. Shell wrapper exit code was 1 after a cuBLAS warning despite completed PASS artifacts. A separate benign stderr probe reproduced this wrapper behavior. No model was retried.

```text
START DWPar 2026-11-28T07:36:33.291996+00:00
python.exe : <workspace>\.venv-ilipar-dw\Lib\site-packages\torch\autograd\graph.py:824: UserWa
rning: Deterministic behavior was enabled with either `torch.use_deterministic_algorithms(True)` or `at::Context::setDe
terministicAlgorithms(true)`, but this operation is not deterministic because it uses CuBLAS and you have CUDA >= 10.2.
 To enable deterministic behavior in this case, you must set an environment variable before running your PyTorch applic
ation: CUBLAS_WORKSPACE_CONFIG=:4096:8 or CUBLAS_WORKSPACE_CONFIG=:16:8. For more information, go to https://docs.nvidi
a.com/cuda/cublas/index.html#results-reproducibility (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\p
ytorch\aten\src\ATen\Context.cpp:233.)
所在位置 行:2 字符: 1
+ & '.\.venv-ilipar-dw\Scripts\python.exe' -B 19_training_chain_validat ...
+ ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : NotSpecified: (<workspace>\...ntext.cpp:233.):String) [], RemoteException
    + FullyQualifiedErrorId : NativeCommandError

  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
{"model_name": "DWPar", "status": "PASS", "optimizer_step_calls": 1, "max_parameter_abs_change": 0.00010001659393310547, "error": null}
START STPar 2026-11-28T07:36:33.674540+00:00
{"model_name": "STPar", "status": "PASS", "optimizer_step_calls": 1, "max_parameter_abs_change": 0.00010001659393310547, "error": null}
START IDWPar_100 2026-11-28T07:36:33.804621+00:00
{"model_name": "IDWPar_100", "status": "PASS", "optimizer_step_calls": 1, "max_parameter_abs_change": 0.00010001659393310547, "error": null}
START IDWPar_075 2026-11-28T07:36:33.938247+00:00
{"model_name": "IDWPar_075", "status": "PASS", "optimizer_step_calls": 1, "max_parameter_abs_change": 0.00010001659393310547, "error": null}
START IDWPar_050 2026-11-28T07:36:34.056717+00:00
{"model_name": "IDWPar_050", "status": "PASS", "optimizer_step_calls": 1, "max_parameter_abs_change": 0.00010001659393310547, "error": null}
START ISTPar_100 2026-11-28T07:36:34.168708+00:00
{"model_name": "ISTPar_100", "status": "PASS", "optimizer_step_calls": 1, "max_parameter_abs_change": 0.00010001659393310547, "error": null}
START ISTPar_075 2026-11-28T07:36:34.291988+00:00
{"model_name": "ISTPar_075", "status": "PASS", "optimizer_step_calls": 1, "max_parameter_abs_change": 0.00010001659393310547, "error": null}
START ISTPar_050 2026-11-28T07:36:34.404249+00:00
{"model_name": "ISTPar_050", "status": "PASS", "optimizer_step_calls": 1, "max_parameter_abs_change": 0.00010001659393310547, "error": null}
START CANet 2026-11-28T07:36:34.512100+00:00
{"model_name": "CANet", "status": "PASS", "optimizer_step_calls": 1, "max_parameter_abs_change": 0.00010000169277191162, "error": null}
START EfficientNetB0 2026-11-28T07:36:34.539819+00:00
{"model_name": "EfficientNetB0", "status": "PASS", "optimizer_step_calls": 1, "max_parameter_abs_change": 0.00010001659393310547, "error": null}
START MobileNetV3Small 2026-11-28T07:36:35.073430+00:00
{"model_name": "MobileNetV3Small", "status": "PASS", "optimizer_step_calls": 1, "max_parameter_abs_change": 0.00010001659393310547, "error": null}
{"status": "PASS", "models_attempted": 11, "models_passed": 11, "run_id": "r19-gradient-20261128-153557"}

```
