"""Inspect ConvBN bridge layers between branch3 CBRblocks; no model edits."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import torch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).with_name("fusion_bridge_results.json")
FUSION_SCRIPT = Path(__file__).with_name("fusion_numerical_probe.py")


def load_probe():
    spec = importlib.util.spec_from_file_location("audit06_fusion_probe", FUSION_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bridge_layers(model):
    branch = model.branch3
    return {
        "conv3_conv": branch.conv3[0], "conv3_bn": branch.conv3[1],
        "conv5_conv": branch.conv5[0], "conv5_bn": branch.conv5[1],
    }


def capture(model, x):
    observed = {}
    handles = []
    for name, layer in bridge_layers(model).items():
        def hook(_module, inputs, output, name=name):
            observed[name] = {"input": inputs[0].detach().clone(),
                              "output": output.detach().clone()}
        handles.append(layer.register_forward_hook(hook))
    try:
        logits, _ = model(x)
    finally:
        for handle in handles:
            handle.remove()
    if set(observed) != set(bridge_layers(model)):
        raise RuntimeError("Bridge hook did not fire")
    return logits.detach().clone(), observed


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    probe = load_probe()
    if probe.digest(probe.WEIGHT) != probe.EXPECTED_SHA256:
        raise RuntimeError("Checkpoint hash mismatch")
    torch.manual_seed(probe.SEED)
    torch.cuda.manual_seed_all(probe.SEED)
    inputs = (("round05_random", torch.randn(2, 3, 9, 9, device=probe.DEVICE)),
              ("round05_five_real", probe.load_real()))
    spec = importlib.util.spec_from_file_location("audit06_bridge_model", probe.SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    original_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    original_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    report = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\06_targeted_validation\fusion_bridge_probe.py'",
        "weight_sha256": probe.EXPECTED_SHA256,
        "tolerance": {"rtol": probe.RTOL, "atol": probe.ATOL}, "modes": [],
    }
    try:
        with torch.no_grad():
            for mode in ("cuda_default", "tf32_disabled"):
                torch.backends.cuda.matmul.allow_tf32 = original_matmul_tf32 if mode == "cuda_default" else False
                torch.backends.cudnn.allow_tf32 = original_cudnn_tf32 if mode == "cuda_default" else False
                mode_row = {"mode": mode, "settings": probe.settings(), "cases": []}
                report["modes"].append(mode_row)
                for case_name, x in inputs:
                    model = probe.load_model(module)
                    before_logits, before = capture(model, x)
                    model.switch_to_deploy()
                    after_logits, after = capture(model, x)
                    layers = {}
                    for name, layer in bridge_layers(model).items():
                        layers[name] = {
                            "input_difference": probe.compare(before[name]["input"], after[name]["input"]),
                            "output_difference": probe.compare(before[name]["output"], after[name]["output"]),
                            "same_prefusion_input_difference": probe.compare(
                                before[name]["output"], layer(before[name]["input"])),
                        }
                    mode_row["cases"].append({"case": case_name,
                                              "logits_difference": probe.compare(before_logits, after_logits),
                                              "layers": layers})
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_matmul_tf32
        torch.backends.cudnn.allow_tf32 = original_cudnn_tf32
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"output": str(OUTPUT.relative_to(ROOT)),
                      "modes": [{"mode": m["mode"], "cases": [
                          {"case": c["case"],
                           "bridge_max_abs": {name: item["output_difference"]["max_abs"]
                                              for name, item in c["layers"].items()}}
                          for c in m["cases"]]} for m in report["modes"]]}, indent=2))


if __name__ == "__main__":
    main()
