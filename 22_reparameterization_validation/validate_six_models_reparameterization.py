"""Synthetic-only audit of six historical reparameterized ILiPar checkpoints.

This script never opens dataset images, CSV, manifests, or protocol test data.
The output path is exclusive-create: select another --output for a new run.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
REGISTRY = ROOT / "18_independent_training_pipeline/configs/model_registry.json"
ADAPTER = ROOT / "18_independent_training_pipeline/models/forward_adapters.py"
SMOKE = ROOT / "05_provenance_readiness/smoke_results.json"
DEFAULT_OUTPUT = HERE / "results/reparameterization_validation_20261129.json"
MODELS = ("IDWPar_100", "IDWPar_075", "IDWPar_050", "ISTPar_100", "ISTPar_075", "ISTPar_050")
SEEDS = (20261125, 20261126, 20261127)
BATCHES = (1, 2, 16)
DISTRIBUTIONS = ("uniform_0_1", "uniform_neg1_pos1", "normal_0_1")
RTOL = 1e-4
ATOL = 1e-5
REL_FLOOR = 1e-8


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def settings():
    return {
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_enabled": bool(torch.backends.cudnn.enabled),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_version": torch.backends.cudnn.version(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def synthetic(distribution, seed, batch, device):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    shape = (batch, 3, 9, 9)
    if distribution == "normal_0_1":
        x = torch.randn(shape, generator=gen, dtype=torch.float32)
    else:
        x = torch.rand(shape, generator=gen, dtype=torch.float32)
        if distribution == "uniform_neg1_pos1":
            x = x * 2 - 1
    return x.to(device)


def compare(a, b):
    if a.shape != b.shape:
        raise ValueError(f"tensor shape mismatch: {tuple(a.shape)} != {tuple(b.shape)}")
    aa = a.detach().float()
    bb = b.detach().float()
    diff = (aa - bb).abs()
    return {
        "allclose": bool(torch.allclose(aa, bb, rtol=RTOL, atol=ATOL)),
        "max_abs": float(diff.max().item()),
        "max_relative_floor_1e_8": float((diff / aa.abs().clamp_min(REL_FLOOR)).max().item()),
        "max_normalized_tolerance": float((diff / (ATOL + RTOL * aa.abs())).max().item()),
    }


def cbrs(model, cbr_type):
    return {name: module for name, module in model.named_modules() if isinstance(module, cbr_type)}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def captures(model, cbr_type, x, forward_logits):
    block = {}
    stages = {}
    order = []
    handles = []

    def block_pre(name):
        def hook(_module, args):
            block.setdefault(name, {})["input"] = args[0].detach().clone()
        return hook

    def output_hook(name, is_block):
        def hook(_module, _args, out):
            if is_block:
                block.setdefault(name, {})["output"] = out.detach().clone()
            if isinstance(out, torch.Tensor):
                stages[name] = out.detach().clone()
                order.append(name)
        return hook

    for name, module in model.named_modules():
        is_block = isinstance(module, cbr_type)
        if is_block:
            handles.append(module.register_forward_pre_hook(block_pre(name)))
        if is_block or isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.Linear)):
            handles.append(module.register_forward_hook(output_hook(name, is_block)))
    try:
        with torch.inference_mode():
            logits = forward_logits(model, x).detach().clone()
    finally:
        for handle in handles:
            handle.remove()
    return logits, block, stages, order


def macs_for_model(model, x, forward_logits, cbr_type):
    totals = {"conv2d_macs": 0, "linear_macs": 0, "cbr_branch_macs": 0}
    layers = {}
    handles = []

    def hook(name, module):
        def calculate(_module, _args, out):
            if isinstance(module, nn.Conv2d):
                per_sample = (out.shape[1] * out.shape[2] * out.shape[3]
                              * (module.in_channels // module.groups)
                              * module.kernel_size[0] * module.kernel_size[1])
                key = "conv2d_macs"
            else:
                per_sample = (out.numel() // x.shape[0]) * module.in_features
                key = "linear_macs"
            totals[key] += int(per_sample)
            if ".rbr_dense.conv" in name or ".rbr_1x1.conv" in name or ".rbr_reparam" in name:
                totals["cbr_branch_macs"] += int(per_sample)
            layers[name] = int(per_sample)
        return calculate

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            handles.append(module.register_forward_hook(hook(name, module)))
    try:
        with torch.inference_mode():
            forward_logits(model, x)
    finally:
        for handle in handles:
            handle.remove()
    return {**totals, "conv2d_plus_linear_macs": totals["conv2d_macs"] + totals["linear_macs"],
            "layer_macs": layers, "batch_size_for_count": 1,
            "definition": "one multiplication and accumulation counts as one MAC; BN, activation, pooling, GRU and memory operations excluded"}


def topology_before(model, cbr_type):
    blocks = cbrs(model, cbr_type)
    return {
        "count": len(blocks),
        "blocks": {name: {"stride": list(m.rbr_dense.conv.stride),
                          "groups": m.rbr_dense.conv.groups,
                          "dense_present": hasattr(m, "rbr_dense"),
                          "one_by_one_present": hasattr(m, "rbr_1x1"),
                          "identity_bn_present": m.rbr_identity is not None,
                          "bn_eval": bool(not m.rbr_dense.bn.training and not m.rbr_1x1.bn.training
                                          and (m.rbr_identity is None or not m.rbr_identity.training))}
                   for name, m in blocks.items()},
    }


def topology_after(model, cbr_type):
    blocks = cbrs(model, cbr_type)
    return {
        "count": len(blocks),
        "blocks": {name: {"deploy_flag": bool(m.deploy),
                          "reparam_present": hasattr(m, "rbr_reparam"),
                          "dense_removed": not hasattr(m, "rbr_dense"),
                          "one_by_one_removed": not hasattr(m, "rbr_1x1"),
                          "identity_removed": not hasattr(m, "rbr_identity"),
                          "weight_finite": bool(torch.isfinite(m.rbr_reparam.weight).all()),
                          "bias_finite": bool(torch.isfinite(m.rbr_reparam.bias).all())}
                   for name, m in blocks.items()},
    }


def one_case(original, deployed, cbr_type, forward_logits, x, distribution, seed, batch):
    logits_a, blocks_a, stages_a, order = captures(original, cbr_type, x, forward_logits)
    logits_b, blocks_b, stages_b, _ = captures(deployed, cbr_type, x, forward_logits)
    block_results = {}
    for name, module in cbrs(deployed, cbr_type).items():
        with torch.inference_mode():
            local_b = module(blocks_a[name]["input"]).detach().clone()
        block_results[name] = {
            "same_prefusion_input": compare(blocks_a[name]["output"], local_b),
            "full_run_propagated": compare(blocks_a[name]["output"], blocks_b[name]["output"]),
            "block_input_propagated": compare(blocks_a[name]["input"], blocks_b[name]["input"]),
        }
    common = [name for name in order if name in stages_b]
    first_over = None
    highest = []
    for name in common:
        c = compare(stages_a[name], stages_b[name])
        if first_over is None and not c["allclose"]:
            first_over = {"name": name, **c}
        highest.append({"name": name, "max_normalized_tolerance": c["max_normalized_tolerance"]})
    highest.sort(key=lambda row: row["max_normalized_tolerance"], reverse=True)
    return {
        "distribution": distribution, "seed": seed, "batch_size": batch,
        "input_shape": list(x.shape), "logits_shape": list(logits_a.shape),
        "logits": compare(logits_a, logits_b),
        "prediction_changed": int((logits_a.argmax(1) != logits_b.argmax(1)).sum().item()),
        "cbr": block_results,
        "first_common_stage_over_tolerance": first_over,
        "five_largest_common_stage_errors": highest[:5],
        "common_stages_compared": len(common),
    }


def identity_case(cbr_type, mode):
    generator = torch.Generator(device="cpu").manual_seed(20261125)
    x = torch.randn((2, 4, 7, 7), generator=generator).cuda()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261125)
        original = cbr_type(4, 4, stride=1, groups=1).cuda().eval()
    assert original.rbr_identity is not None
    deployed = copy.deepcopy(original)
    with torch.inference_mode():
        a = original(x).detach().clone()
        kernel, bias = original.get_equivalent_kernel_bias()
        deployed.switch_to_deploy()
        b = deployed(x).detach().clone()
    return {"mode": mode, "identity_present_before": True,
            "identity_removed_after": not hasattr(deployed, "rbr_identity"),
            "kernel_finite": bool(torch.isfinite(kernel).all()),
            "bias_finite": bool(torch.isfinite(bias).all()), "comparison": compare(a, b),
            "scope": "generic stride=1 groups=1 CBR only; not used by the six main models"}


def roundtrip(deployed, adapted_cls, args, forward_logits, x):
    with tempfile.TemporaryDirectory(prefix="ilipar_reparam_state_") as temp:
        file = Path(temp) / "deploy_state_dict.pt"
        torch.save(deployed.state_dict(), file)
        file_sha = sha256(file)
        file_bytes = file.stat().st_size
        new_model = adapted_cls(*args).cuda().eval()
        new_model.switch_to_deploy()
        result = new_model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=True)
        with torch.inference_mode():
            a = forward_logits(deployed, x)
            b = forward_logits(new_model, x)
        return {"serialized_bytes": file_bytes, "serialized_sha256": file_sha,
                "strict_load_missing_keys": list(result.missing_keys),
                "strict_load_unexpected_keys": list(result.unexpected_keys),
                "comparison": compare(a, b), "temp_file_removed_after_check": True}


def audit_model(key, entry, weight_info, dw_module, st_module, adapter, mode):
    source = ROOT / entry["source"]
    weight = ROOT / weight_info["weight"]
    source_sha = sha256(source)
    weight_sha = sha256(weight)
    if source_sha != entry["source_sha256"]:
        raise ValueError(f"source SHA mismatch for {key}: {source_sha}")
    if weight_sha != weight_info["weight_sha256"]:
        raise ValueError(f"checkpoint SHA mismatch for {key}: {weight_sha}")
    base_module = dw_module if key.startswith("IDW") else st_module
    base_cls = getattr(base_module, entry["class_or_factory"])
    cbr_type = base_module.CBRblock
    kind = "spatial" if key.startswith("IDW") else "temporal"
    adapted_cls = adapter.adapt_class(base_cls, kind, "correct" if kind == "temporal" else None)
    args = entry["constructor_positional_args"]
    original = adapted_cls(*args)
    checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
    load_result = original.load_state_dict(checkpoint, strict=True)
    original = original.cuda().eval()
    if count_parameters(original) != entry["parameters"] or count_parameters(original) != weight_info["params_before"]:
        raise ValueError(f"training parameter count mismatch for {key}")
    if any(m.training for m in original.modules() if isinstance(m, nn.BatchNorm2d)):
        raise ValueError(f"BN not in eval state for {key}")
    before = topology_before(original, cbr_type)
    if before["count"] != 6 or not all(item["bn_eval"] for item in before["blocks"].values()):
        raise ValueError(f"unexpected CBR topology or BN mode for {key}")
    kernels = {}
    for name, module in cbrs(original, cbr_type).items():
        with torch.inference_mode():
            kernel, bias = module.get_equivalent_kernel_bias()
        kernels[name] = {"kernel": kernel.detach().clone(), "bias": bias.detach().clone()}
    deployed = copy.deepcopy(original)
    deployed.switch_to_deploy()
    after = topology_after(deployed, cbr_type)
    if after["count"] != 6 or not all(all(b.values()) for b in after["blocks"].values()):
        raise ValueError(f"deploy topology failure for {key}")
    kernel_comparison = {}
    for name, module in cbrs(deployed, cbr_type).items():
        pair = kernels[name]
        kernel_comparison[name] = {
            "computed_kernel_finite": bool(torch.isfinite(pair["kernel"]).all()),
            "computed_bias_finite": bool(torch.isfinite(pair["bias"]).all()),
            "deployed_kernel_exact": bool(torch.equal(pair["kernel"], module.rbr_reparam.weight)),
            "deployed_bias_exact": bool(torch.equal(pair["bias"], module.rbr_reparam.bias)),
        }
    zero = torch.zeros((1, 3, 9, 9), dtype=torch.float32, device="cuda")
    mac_before = macs_for_model(original, zero, adapter.forward_logits, cbr_type)
    mac_after = macs_for_model(deployed, zero, adapter.forward_logits, cbr_type)
    stable = synthetic("uniform_0_1", SEEDS[0], 2, "cuda")
    state_before = {k: v.detach().clone() for k, v in deployed.state_dict().items()}
    with torch.inference_mode():
        stable_logits_before = adapter.forward_logits(deployed, stable).detach().clone()
        deployed.switch_to_deploy()
        stable_logits_after = adapter.forward_logits(deployed, stable).detach().clone()
    idempotent = (list(state_before) == list(deployed.state_dict()) and
                  all(torch.equal(v, deployed.state_dict()[k]) for k, v in state_before.items()))
    serialization = roundtrip(deployed, adapted_cls, args, adapter.forward_logits, stable)
    cases = []
    for distribution in DISTRIBUTIONS:
        for seed in SEEDS:
            for batch in BATCHES:
                x = synthetic(distribution, seed, batch, "cuda")
                cases.append(one_case(original, deployed, cbr_type, adapter.forward_logits,
                                      x, distribution, seed, batch))
    return {
        "model": key, "class": entry["class_or_factory"], "adapter": kind,
        "temporal_order_mode": "correct" if kind == "temporal" else None,
        "source": entry["source"], "source_sha256": source_sha,
        "weight": weight_info["weight"], "weight_sha256": weight_sha,
        "checkpoint_type": type(checkpoint).__name__, "checkpoint_keys": len(checkpoint),
        "strict_load_missing_keys": list(load_result.missing_keys),
        "strict_load_unexpected_keys": list(load_result.unexpected_keys),
        "params_before": count_parameters(original), "params_after": count_parameters(deployed),
        "registry_params_before": entry["parameters"], "historical_params_after": weight_info["params_after"],
        "topology_before": before, "topology_after": after,
        "equivalent_kernel_bias": kernel_comparison,
        "idempotent_state_dict_exact": idempotent,
        "idempotent_logits": compare(stable_logits_before, stable_logits_after),
        "deploy_checkpoint_roundtrip": serialization,
        "macs_before": mac_before, "macs_after": mac_after,
        "cases": cases,
        "logits_passed_cases": sum(c["logits"]["allclose"] for c in cases),
        "local_cbr_passed_cases": sum(all(b["same_prefusion_input"]["allclose"] for b in c["cbr"].values()) for c in cases),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Exclusive new JSON path; existing files are never overwritten")
    ns = parser.parse_args()
    output = ns.output.resolve()
    if output.exists():
        parser.error(f"Refusing to overwrite existing result: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the registered audit design")
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    historical = json.loads(SMOKE.read_text(encoding="utf-8"))
    by_class = {m["class"]: m for m in historical["models"]}
    dw = import_file("round22_historical_dw", ROOT / registry["models"]["IDWPar_100"]["source"])
    st = import_file("round22_historical_st", ROOT / registry["models"]["ISTPar_100"]["source"])
    adapter = import_file("round18_official_forward_adapters", ADAPTER)
    original_settings = settings()
    result = {
        "git_head_at_start": git_head(), "command": [sys.executable, str(Path(__file__).resolve()), "--output", str(output)],
        "python": platform.python_version(), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "device": "cuda:0", "dtype": "float32", "input_shape": "[N,3,9,9]",
        "adapter_source": str(ADAPTER.relative_to(ROOT)).replace("\\", "/"),
        "adapter_sha256": sha256(ADAPTER),
        "registry_source": str(REGISTRY.relative_to(ROOT)).replace("\\", "/"),
        "registry_sha256": sha256(REGISTRY),
        "historical_smoke_source": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "historical_smoke_sha256": sha256(SMOKE),
        "seeds": list(SEEDS), "batch_sizes": list(BATCHES), "distributions": list(DISTRIBUTIONS),
        "tolerance": {"rtol": RTOL, "atol": ATOL, "relative_denominator_floor": REL_FLOOR},
        "settings_original": original_settings, "modes": [], "errors": [],
    }
    started = time.perf_counter()
    try:
        for mode in ("cuda_default", "tf32_disabled"):
            if mode == "tf32_disabled":
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            mode_result = {"mode": mode, "settings": settings(), "models": [],
                           "generic_identity_cbr": identity_case(dw.CBRblock, mode)}
            for key in MODELS:
                entry = registry["models"][key]
                weight_info = by_class[entry["class_or_factory"]]
                t0 = time.perf_counter()
                try:
                    model_result = audit_model(key, entry, weight_info, dw, st, adapter, mode)
                    model_result["elapsed_seconds"] = time.perf_counter() - t0
                    mode_result["models"].append(model_result)
                    print(f"{mode} {key}: logits {model_result['logits_passed_cases']}/27; "
                          f"local CBR {model_result['local_cbr_passed_cases']}/27", flush=True)
                except Exception as exc:
                    record = {"mode": mode, "model": key, "error": repr(exc), "traceback": traceback.format_exc()}
                    result["errors"].append(record)
                    print(f"{mode} {key}: ERROR {exc!r}", flush=True)
            result["modes"].append(mode_result)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_settings["cuda_matmul_allow_tf32"]
        torch.backends.cudnn.allow_tf32 = original_settings["cudnn_allow_tf32"]
        torch.backends.cudnn.deterministic = original_settings["cudnn_deterministic"]
        torch.backends.cudnn.benchmark = original_settings["cudnn_benchmark"]
    result["settings_restored"] = settings() == original_settings
    result["elapsed_seconds"] = time.perf_counter() - started
    result["git_head_at_end"] = git_head()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Wrote {output}; errors={len(result['errors'])}; elapsed={result['elapsed_seconds']:.1f}s", flush=True)
    return 0 if not result["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
