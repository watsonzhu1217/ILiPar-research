"""Bounded ParST_100 fusion diagnosis on the round-05 random and five real inputs.

Run from workspace root:
  & '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\06_targeted_validation\fusion_numerical_probe.py'
Reads one historical checkpoint and five PNGs; never edits model, weight, or data.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import subprocess

from PIL import Image
import torch
import torch.nn.functional as functional
import torchvision
from torchvision import transforms


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "LiPar-main" / "new" / "ST_new" / "STpar_new.py"
WEIGHT = ROOT / "LiPar-main" / "new" / "ST_new" / "weight_res_seq" / "ParSTnew_100_epoch15.pth"
EXPECTED_SHA256 = "d5be4d1f3802156dfee7de051b0363974230ff977d09f46d9f44c59475acd970"
OUTPUT = Path(__file__).with_name("fusion_numerical_results.json")
RTOL = 1e-4
ATOL = 1e-5
SEED = 20261125
DEVICE = torch.device("cuda:0")
IMAGES = (
    "0/32963.png", "1/36188.png", "2/42994.png", "3/63082.png", "4/68975.png",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def compare(a: torch.Tensor, b: torch.Tensor) -> dict:
    delta = (a - b).abs()
    relative = delta / a.abs().clamp_min(1e-8)
    return {
        "max_abs": float(delta.max().item()),
        "max_relative_floor_1e-8": float(relative.max().item()),
        "max_error_over_tolerance": float((delta / (ATOL + RTOL * a.abs())).max().item()),
        "allclose": bool(torch.allclose(a, b, rtol=RTOL, atol=ATOL)),
    }


def settings() -> dict:
    return {
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_enabled": bool(torch.backends.cudnn.enabled),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_version": torch.backends.cudnn.version(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
    }


def load_real() -> torch.Tensor:
    data = ROOT / "LiPar-main" / "DataProcessing" / "data_sequential_img" / "test"
    transform = transforms.Compose((transforms.ToTensor(),
                                    transforms.Normalize((0.5, 0.5, 0.5),
                                                         (0.5, 0.5, 0.5))))
    items = []
    for relative in IMAGES:
        with Image.open(data / relative) as image:
            if image.size != (9, 9):
                raise ValueError(f"Unexpected image size: {relative}")
            items.append(transform(image.convert("RGB")))
    return torch.stack(items).to(DEVICE)


def load_model(module):
    model = module.ParST_100(input_size=9, hidden_size=32, num_layers=2,
                              num_classes=5, init_weights=False)
    state = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    incompat = model.load_state_dict(state, strict=True)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise AssertionError(incompat)
    return model.to(DEVICE).eval()


def branch3_blocks(model) -> dict:
    return {"conv2": model.branch3.conv2,
            "conv4": model.branch3.conv4,
            "conv6": model.branch3.conv6}


def capture(model, x):
    records = {}
    handles = []
    for name, block in branch3_blocks(model).items():
        def hook(_module, inputs, output, name=name):
            records[name] = {"input": inputs[0].detach().clone(),
                             "output": output.detach().clone()}
        handles.append(block.register_forward_hook(hook))
    try:
        logits, _ = model(x)
        logits = logits.detach().clone()
    finally:
        for handle in handles:
            handle.remove()
    if set(records) != {"conv2", "conv4", "conv6"}:
        raise RuntimeError("Not all branch3 CBRblocks were observed")
    return logits, records


def fold_conv_bn_double(sequence):
    conv, bn = sequence.conv, sequence.bn
    factor = bn.weight / (bn.running_var + bn.eps).sqrt()
    kernel = conv.weight * factor.reshape(-1, 1, 1, 1)
    bias = bn.bias - bn.running_mean * factor
    return kernel, bias


def manual_equivalent_double(block):
    dense, bias_dense = fold_conv_bn_double(block.rbr_dense)
    point, bias_point = fold_conv_bn_double(block.rbr_1x1)
    point = functional.pad(point, (1, 1, 1, 1))
    if block.rbr_identity is None:
        identity = torch.zeros_like(dense)
        bias_identity = torch.zeros_like(bias_dense)
    else:
        bn = block.rbr_identity
        identity = torch.zeros_like(dense)
        input_dim = block.in_channels // block.groups
        for output_channel in range(identity.shape[0]):
            identity[output_channel, output_channel % input_dim, 1, 1] = 1
        factor = bn.weight / (bn.running_var + bn.eps).sqrt()
        identity = identity * factor.reshape(-1, 1, 1, 1)
        bias_identity = bn.bias - bn.running_mean * factor
    return dense + point + identity, bias_dense + bias_point + bias_identity


def independent_fp64(block, fixed_input):
    cpu_block = copy.deepcopy(block).cpu().double().eval()
    x = fixed_input.cpu().double()
    kernel, bias = manual_equivalent_double(cpu_block)
    conv = cpu_block.rbr_dense.conv
    direct = functional.relu6(functional.conv2d(
        x, kernel, bias, stride=conv.stride, padding=conv.padding,
        dilation=conv.dilation, groups=conv.groups))
    original = cpu_block(x)
    return compare(original, direct), kernel, bias


def case_probe(module, case_name: str, x: torch.Tensor) -> dict:
    model = load_model(module)
    before_logits, before = capture(model, x)
    equivalents = {}
    per_block = {}
    for name, block in branch3_blocks(model).items():
        kernel, bias = block.get_equivalent_kernel_bias()
        equivalents[name] = (kernel.detach().clone(), bias.detach().clone())
        conv = block.rbr_dense.conv
        direct = functional.relu6(functional.conv2d(
            before[name]["input"], kernel, bias, stride=conv.stride,
            padding=conv.padding, dilation=conv.dilation, groups=conv.groups))
        fp64_result, kernel64, bias64 = independent_fp64(block, before[name]["input"])
        per_block[name] = {
            "input_shape": list(before[name]["input"].shape),
            "output_shape": list(before[name]["output"].shape),
            "stride": list(conv.stride), "groups": conv.groups,
            "identity_branch": block.rbr_identity is not None,
            "equivalent_kernel_shape": list(kernel.shape),
            "equivalent_bias_shape": list(bias.shape),
            "kernel_finite": bool(torch.isfinite(kernel).all().item()),
            "bias_finite": bool(torch.isfinite(bias).all().item()),
            "kernel_abs_max": float(kernel.abs().max().item()),
            "bias_abs_max": float(bias.abs().max().item()),
            "float32_formula_vs_independent_fp64_kernel": compare(kernel.cpu().double(), kernel64),
            "float32_formula_vs_independent_fp64_bias": compare(bias.cpu().double(), bias64),
            "same_input_direct_fused_vs_original": compare(before[name]["output"], direct),
            "cpu_fp64_original_vs_manual_fused": fp64_result,
        }
    model.switch_to_deploy()
    after_logits, after = capture(model, x)
    for name, block in branch3_blocks(model).items():
        kernel, bias = equivalents[name]
        per_block[name]["deployed_kernel_exactly_matches_computed"] = bool(
            torch.equal(block.rbr_reparam.weight, kernel))
        per_block[name]["deployed_bias_exactly_matches_computed"] = bool(
            torch.equal(block.rbr_reparam.bias, bias))
        per_block[name]["incoming_difference"] = compare(before[name]["input"], after[name]["input"])
        per_block[name]["outgoing_difference"] = compare(before[name]["output"], after[name]["output"])
        per_block[name]["same_prefusion_input_deployed_vs_original"] = compare(
            before[name]["output"], block(before[name]["input"]))
    predictions_before = before_logits.argmax(1).cpu().tolist()
    predictions_after = after_logits.argmax(1).cpu().tolist()
    return {
        "case": case_name, "input_shape": list(x.shape),
        "logits_difference": compare(before_logits, after_logits),
        "predicted_classes_before": predictions_before,
        "predicted_classes_after": predictions_after,
        "prediction_changed_count": sum(a != b for a, b in zip(predictions_before, predictions_after)),
        "branch3": per_block,
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("Original model requires CUDA events")
    weight_hash = digest(WEIGHT)
    if weight_hash != EXPECTED_SHA256:
        raise RuntimeError("ParST_100 checkpoint differs from round 05")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random_input = torch.randn(2, 3, 9, 9, device=DEVICE)
    real_input = load_real()
    spec = importlib.util.spec_from_file_location("audit06_st", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    original_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    original_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    report = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\06_targeted_validation\fusion_numerical_probe.py'",
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "device": str(DEVICE),
        "source": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "weight": str(WEIGHT.relative_to(ROOT)).replace("\\", "/"),
        "weight_sha256": weight_hash, "weights_only": True, "strict": True,
        "seed": SEED, "tolerance": {"rtol": RTOL, "atol": ATOL},
        "real_images": ["LiPar-main/DataProcessing/data_sequential_img/test/" + path
                        for path in IMAGES],
        "settings_initial": settings(), "modes": [],
    }
    try:
        with torch.no_grad():
            for mode in ("cuda_default", "tf32_disabled"):
                torch.backends.cuda.matmul.allow_tf32 = original_matmul_tf32 if mode == "cuda_default" else False
                torch.backends.cudnn.allow_tf32 = original_cudnn_tf32 if mode == "cuda_default" else False
                mode_row = {"mode": mode, "settings": settings(), "cases": []}
                report["modes"].append(mode_row)
                mode_row["cases"].append(case_probe(module, "round05_random", random_input))
                mode_row["cases"].append(case_probe(module, "round05_five_real", real_input))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_matmul_tf32
        torch.backends.cudnn.allow_tf32 = original_cudnn_tf32
    report["settings_restored"] = settings()
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"output": str(OUTPUT.relative_to(ROOT)),
                      "modes": [{"mode": m["mode"], "cases": [
                          {"case": c["case"], "max_abs": c["logits_difference"]["max_abs"],
                           "normalized": c["logits_difference"]["max_error_over_tolerance"],
                           "allclose": c["logits_difference"]["allclose"],
                           "changed": c["prediction_changed_count"]}
                          for c in m["cases"]]} for m in report["modes"]]}, indent=2))


if __name__ == "__main__":
    main()
