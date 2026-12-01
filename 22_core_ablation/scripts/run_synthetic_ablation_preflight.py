"""CPU unit tests and CUDA synthetic-only C2/C4 preflight; no dataset access."""

import argparse
import copy
import io
import hashlib
import json
import platform
import sys
import unittest
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
ROUND = Path(__file__).resolve().parents[1]
for path in (str(ROUND / "models"), str(ROOT / "18_independent_training_pipeline")):
    if path not in sys.path:
        sys.path.insert(0, path)
from ablation_factory import CBR_PATHS, _get, build_pair, load_registry, sha256  # noqa: E402
from models.forward_adapters import forward_logits  # noqa: E402


DEFAULT_OUTPUT = ROUND / "reports/ablation_model_preflight.json"
WEIGHTS = (
    "LiPar-main/new/DW_new/weight_res_seq/ParDWnew_100_epoch15_NS.pth",
    "LiPar-main/new/DW_new/weight_res_seq/ParDWnew_075_epoch15_NS.pth",
    "LiPar-main/new/DW_new/weight_res_seq/ParDWnew_050_epoch15_NS.pth",
    "LiPar-main/new/ST_new/weight_res_seq/ParSTnew_100_epoch15.pth",
    "LiPar-main/new/ST_new/weight_res_seq/ParSTnew_075_epoch15.pth",
    "LiPar-main/new/ST_new/weight_res_seq/ParSTnew_050_epoch15.pth",
)
RTOL = 1e-4
ATOL = 1e-5


def guards():
    cfg = load_registry()
    paths = list(cfg["guarded_files"]) + list(WEIGHTS)
    return {rel: sha256(ROOT / rel) for rel in paths}


def unit_suite():
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROUND / "tests"), pattern="test_ablation_models.py")
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    return {"run": result.testsRun, "passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
            "failures": len(result.failures), "errors": len(result.errors), "skipped": len(result.skipped),
            "log": stream.getvalue()}


def synthetic(seed, batch):
    generator = torch.Generator(device="cpu").manual_seed(seed + batch)
    return torch.rand((batch, 3, 9, 9), generator=generator).cuda()


def count_conv_macs(model):
    total = 0
    handles = []

    def hook(module, _inputs, output):
        nonlocal total
        total += (output.shape[1] * output.shape[2] * output.shape[3]
                  * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1])

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            forward_logits(model, torch.zeros((1, 3, 9, 9), device="cuda"))
    finally:
        for handle in handles:
            handle.remove()
    return int(total)


def local_c2_fold(control, seed):
    result = []
    for index, path in enumerate(CBR_PATHS):
        block = copy.deepcopy(_get(control, path)).cuda().eval()
        channels = block.rbr_dense.conv.in_channels
        generator = torch.Generator(device="cpu").manual_seed(seed + index)
        x = torch.randn((2, channels, 9, 9), generator=generator).cuda()
        with torch.no_grad():
            before = block(x).detach().clone()
            block.switch_to_deploy()
            after = block(x).detach().clone()
        diff = (before - after).abs()
        result.append({"path": path, "allclose": bool(torch.allclose(before, after, rtol=RTOL, atol=ATOL)),
                       "max_abs": float(diff.max().item()),
                       "max_normalized_tolerance": float((diff / (ATOL + RTOL * before.abs())).max().item()),
                       "deploy_branch_present": hasattr(block, "rbr_reparam"),
                       "train_branch_removed": not hasattr(block, "rbr_dense")})
    return result


def run_cuda(cfg):
    rows = []
    cpu_initial = torch.get_rng_state().clone()
    cuda_initial = [state.clone() for state in torch.cuda.get_rng_state_all()]
    cpu_before_restore = None
    cuda_before_restore = None
    initial_flags = {"matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                     "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32)}
    try:
        # Round 22 already documented default-CUDA full-model sensitivity.
        # Fix both TF32 flags off for this new-control BN-folding preflight.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for seed in cfg["candidate_seed_set"]:
            for kind in ("C2", "C4"):
                rng_before = torch.get_rng_state().clone()
                cuda_before = [state.clone() for state in torch.cuda.get_rng_state_all()]
                pair = build_pair(kind, seed)
                cpu_rng_unchanged = bool(torch.equal(rng_before, torch.get_rng_state()))
                cuda_after = torch.cuda.get_rng_state_all()
                cuda_rng_unchanged = len(cuda_before) == len(cuda_after) and all(
                    torch.equal(a, b) for a, b in zip(cuda_before, cuda_after))
                treatment = pair["treatment"].cuda().eval()
                control = pair["control"].cuda().eval()
                row = {"kind": kind, "seed": seed, "data_order_seed": pair["data_order_seed"],
                       "treatment_model_id": pair["treatment_model_id"],
                       "control_model_id": pair["control_model_id"],
                       "treatment_state_sha256": pair["treatment_state_sha256"],
                       "control_state_sha256": pair["control_state_sha256"],
                       "shared": pair["shared"], "training_config_sha256": pair["training_config_sha256"],
                       "cpu_rng_unchanged_by_pairing": cpu_rng_unchanged,
                       "cuda_rng_unchanged_by_pairing": cuda_rng_unchanged,
                       "cuda_rng_state_sha256_before": [hashlib.sha256(s.numpy().tobytes()).hexdigest() for s in cuda_before],
                       "cuda_rng_state_sha256_after": [hashlib.sha256(s.numpy().tobytes()).hexdigest() for s in cuda_after],
                       "treatment_parameters": sum(p.numel() for p in treatment.parameters()),
                       "control_parameters": sum(p.numel() for p in control.parameters()),
                       "forward_cases": []}
                if kind == "C2":
                    row["local_bn_folding"] = local_c2_fold(control, seed)
                    deployed = copy.deepcopy(control)
                    deployed.switch_to_deploy()
                    treatment_deployed = copy.deepcopy(treatment)
                    treatment_deployed.switch_to_deploy()
                    row["deployed_parameters"] = sum(p.numel() for p in deployed.parameters())
                    row["treatment_deployed_parameters"] = sum(p.numel() for p in treatment_deployed.parameters())
                    row["treatment_conv2d_macs"] = count_conv_macs(treatment)
                    row["control_conv2d_macs"] = count_conv_macs(control)
                    row["control_deploy_conv2d_macs"] = count_conv_macs(deployed)
                    row["treatment_deploy_conv2d_macs"] = count_conv_macs(treatment_deployed)
                    row["single_branch_module_count"] = sum(m.__class__.__name__ == "SingleBranchCBR" for m in control.modules())
                    row["one_by_one_parameters_absent"] = not any("rbr_1x1" in k for k in control.state_dict())
                else:
                    row["gru_parameters"] = sum(p.numel() for p in treatment.gru.parameters())
                    row["lstm_parameters"] = sum(p.numel() for p in control.lstm.parameters())
                    row["gru_affine_macs_per_sample_estimate"] = recurrent_affine_macs(gates=3)
                    row["lstm_affine_macs_per_sample_estimate"] = recurrent_affine_macs(gates=4)
                    row["gru_absent_in_control"] = not hasattr(control, "gru")
                    row["lstm_present_in_control"] = hasattr(control, "lstm")
                for batch in (1, 2, 16):
                    x = synthetic(seed, batch)
                    with torch.no_grad():
                        a = forward_logits(treatment, x)
                        b = forward_logits(control, x)
                    case = {"batch_size": batch, "treatment_shape": list(a.shape), "control_shape": list(b.shape),
                            "treatment_finite": bool(torch.isfinite(a).all()),
                            "control_finite": bool(torch.isfinite(b).all())}
                    if kind == "C2":
                        with torch.no_grad():
                            c = forward_logits(deployed, x)
                        diff = (b - c).abs()
                        case["control_deploy_allclose"] = bool(torch.allclose(b, c, rtol=RTOL, atol=ATOL))
                        case["control_deploy_max_abs"] = float(diff.max().item())
                        case["control_deploy_max_normalized_tolerance"] = float((diff / (ATOL + RTOL * b.abs())).max().item())
                    else:
                        gradient_model = copy.deepcopy(control).train()
                        gradient_model.zero_grad(set_to_none=True)
                        logits = forward_logits(gradient_model, x)
                        labels = torch.arange(batch, device="cuda") % 5
                        nn.CrossEntropyLoss()(logits, labels).backward()
                        grads = [p.grad for p in gradient_model.lstm.parameters()]
                        case["lstm_gradients_finite"] = all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
                        case["lstm_gradient_nonzero"] = any(g is not None and g.abs().sum().item() > 0 for g in grads)
                        del gradient_model
                    row["forward_cases"].append(case)
                rows.append(row)
    finally:
        # Synthetic train-mode dropout may consume CUDA RNG. Preserve that fact
        # in the report, then restore the caller's CPU and every CUDA generator.
        cpu_before_restore = torch.get_rng_state().clone()
        cuda_before_restore = [state.clone() for state in torch.cuda.get_rng_state_all()]
        torch.set_rng_state(cpu_initial)
        torch.cuda.set_rng_state_all(cuda_initial)
        torch.backends.cuda.matmul.allow_tf32 = initial_flags["matmul_allow_tf32"]
        torch.backends.cudnn.allow_tf32 = initial_flags["cudnn_allow_tf32"]
    cuda_final = torch.cuda.get_rng_state_all()
    return {"rows": rows, "initial_tf32_flags": initial_flags,
            "cpu_rng_consumed_during_synthetic_preflight": not bool(torch.equal(cpu_initial, cpu_before_restore)),
            "cuda_rng_consumed_during_synthetic_preflight": not (len(cuda_initial) == len(cuda_before_restore) and all(
                torch.equal(a, b) for a, b in zip(cuda_initial, cuda_before_restore))),
            "cpu_rng_restored_after_preflight": bool(torch.equal(cpu_initial, torch.get_rng_state())),
            "cuda_rng_restored_after_preflight": len(cuda_initial) == len(cuda_final) and all(
                torch.equal(a, b) for a, b in zip(cuda_initial, cuda_final)),
            "preflight_tf32_flags": {"matmul_allow_tf32": False, "cudnn_allow_tf32": False},
            "flags_restored": (bool(torch.backends.cuda.matmul.allow_tf32) == initial_flags["matmul_allow_tf32"]
                               and bool(torch.backends.cudnn.allow_tf32) == initial_flags["cudnn_allow_tf32"]),
            "gpu": torch.cuda.get_device_name(0), "cudnn_version": torch.backends.cudnn.version()}


def recurrent_affine_macs(gates):
    # Two layers, sequence length 27: layer inputs 9 and 32, hidden size 32.
    return 27 * gates * ((9 * 32 + 32 * 32) + (32 * 32 + 32 * 32))


def expected_structure(row, cfg):
    expected = cfg["ablations"][row["kind"]]
    if (row["treatment_parameters"] != expected["treatment_parameter_count_expected"]
            or row["control_parameters"] != expected["control_parameter_count_expected"]):
        return False
    if row["kind"] == "C2":
        return (row["deployed_parameters"] == expected["both_deploy_parameter_count_expected"]
                and row["treatment_deployed_parameters"] == expected["both_deploy_parameter_count_expected"]
                and row["single_branch_module_count"] == 6 and row["one_by_one_parameters_absent"]
                and row["control_conv2d_macs"] == row["control_deploy_conv2d_macs"]
                and row["treatment_deploy_conv2d_macs"] == row["control_deploy_conv2d_macs"]
                and row["treatment_conv2d_macs"] - row["control_conv2d_macs"] == 4864)
    return (row["gru_parameters"] == expected["gru_parameter_count_expected"]
            and row["lstm_parameters"] == expected["lstm_parameter_count_expected"]
            and row["gru_affine_macs_per_sample_estimate"] == 272160
            and row["lstm_affine_macs_per_sample_estimate"] == 362880
            and row["gru_absent_in_control"] and row["lstm_present_in_control"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="A new exclusive result path; existing results are never overwritten")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Refusing to overwrite existing result: {output}")
    before = guards()
    cfg = load_registry()
    unit = unit_suite()
    result = {"scope": "synthetic-only C2/C4 preflight", "python": platform.python_version(),
              "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
              "ablation_registry_sha256": sha256(ROUND / "configs/ablation_registry.json"),
              "protected_sha256_before": before, "cpu_unit_tests": unit,
              "cuda_available": torch.cuda.is_available(), "cuda_synthetic": None,
              "real_dataset_images_read": 0, "optimizer_steps": 0,
              "real_train_val_full_pass_executed": False, "official_training_executed": False}
    if unit["failures"] == 0 and unit["errors"] == 0 and torch.cuda.is_available():
        result["cuda_synthetic"] = run_cuda(cfg)
    result["protected_sha256_after"] = guards()
    result["protected_files_unchanged"] = before == result["protected_sha256_after"]
    rows = result["cuda_synthetic"]["rows"] if result["cuda_synthetic"] else []
    result["cuda_control_checks_passed"] = bool(rows) and all(
        expected_structure(row, cfg) and row["shared"]["exact"]
        and row["cpu_rng_unchanged_by_pairing"] and row["cuda_rng_unchanged_by_pairing"]
        and all(case["treatment_finite"] and case["control_finite"] and case["control_shape"] == [case["batch_size"], 5] for case in row["forward_cases"])
        and (all(x["allclose"] for x in row["local_bn_folding"]) and all(x["control_deploy_allclose"] for x in row["forward_cases"])
             if row["kind"] == "C2" else all(x["lstm_gradients_finite"] and x["lstm_gradient_nonzero"] for x in row["forward_cases"]))
        for row in rows) and result["cuda_synthetic"]["cuda_rng_restored_after_preflight"]
    result["cuda_control_checks_passed"] = result["cuda_control_checks_passed"] and result["cuda_synthetic"]["cpu_rng_restored_after_preflight"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({"output": str(output), "cpu_tests": unit["run"], "cpu_failures": unit["failures"],
                      "cpu_errors": unit["errors"], "cuda_rows": len(rows),
                      "cuda_control_checks_passed": result["cuda_control_checks_passed"],
                      "protected_files_unchanged": result["protected_files_unchanged"]}, ensure_ascii=False))
    return 0 if unit["failures"] == unit["errors"] == 0 and result["cuda_control_checks_passed"] and result["protected_files_unchanged"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
