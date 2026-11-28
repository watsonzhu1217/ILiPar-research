"""At most two synthetic forward/backward passes per registered CUDA model.

No real PNG, real training epoch, optimizer construction, optimizer step or
historical checkpoint load occurs in this child process.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "18_independent_training_pipeline"))

import torch  # noqa: E402 - only the launcher child imports torch
from pipeline.model_adapters import forward_logits  # noqa: E402
from pipeline.model_factory import build_model, registry  # noqa: E402
from r20.reproducibility import record_environment, seed_strict  # noqa: E402

SEED = 20261128
DEVICE = "cuda:0"


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tensor_hash(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def _peak_working_set_bytes():
    """Windows process peak RSS without installing psutil; None elsewhere."""
    if sys.platform != "win32":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    get_current = ctypes.windll.kernel32.GetCurrentProcess
    get_current.restype = ctypes.c_void_p
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong)
    get_memory.restype = ctypes.c_int
    if not get_memory(get_current(), ctypes.byref(counters), counters.cb):
        return None
    return int(counters.PeakWorkingSetSize)


def _one_attempt(name, spec):
    seed_strict(SEED, device=DEVICE)
    torch.cuda.reset_peak_memory_stats(0)
    start = time.perf_counter()
    mode = "correct" if spec["temporal_modes"] else None
    model = build_model(name, temporal_order_mode=mode).to(DEVICE)
    model.train()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != spec["parameters"]:
        raise ValueError(f"Registry parameter count mismatch for {name}")
    images = torch.randn(2, 3, 9, 9, device=DEVICE)
    labels = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)
    model.zero_grad(set_to_none=True)
    logits = forward_logits(model, images)
    if logits.shape != (2, 5) or not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("Invalid synthetic logits")
    loss = torch.nn.functional.cross_entropy(logits, labels)
    if loss.ndim != 0 or not bool(torch.isfinite(loss)):
        raise FloatingPointError("Invalid synthetic loss")
    loss.backward()
    gradients = {}
    nonzero = 0
    for key, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach()
        if not bool(torch.isfinite(grad).all()):
            raise FloatingPointError(f"Nonfinite gradient: {name}:{key}")
        if bool(torch.any(grad != 0)):
            nonzero += 1
        gradients[key] = grad.cpu().clone()
    if not gradients or not nonzero:
        raise FloatingPointError(f"No nonzero synthetic gradient for {name}")
    torch.cuda.synchronize()
    result = {"model_name": name, "source": spec["source"],
              "model_source_sha256": spec["source_sha256"],
              "temporal_order_mode": mode, "parameters": parameter_count,
              "input_shape": list(images.shape), "labels": labels.cpu().tolist(),
              "logits_shape": list(logits.shape), "logits_finite": True,
              "loss": float(loss.detach()), "loss_finite": True,
              "gradient_finite": True, "nonzero_gradient_tensors": nonzero,
              "gradient_tensor_count": len(gradients),
              "synthetic_input_sha256": _tensor_hash(images),
              "logits_sha256": _tensor_hash(logits),
              "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
              "cpu_peak_working_set_bytes": _peak_working_set_bytes(),
              "elapsed_seconds": time.perf_counter() - start,
              "optimizer_constructed": False, "optimizer_step_calls": 0,
              "official_png_pixels_read": False}
    snapshot = {"input": images.detach().cpu().clone(),
                "logits": logits.detach().cpu().clone(),
                "loss": loss.detach().cpu().clone(),
                "gradients": gradients}
    del model, images, labels, logits, loss
    torch.cuda.empty_cache()
    return result, snapshot


def _compare_snapshots(first, second):
    return (torch.equal(first["input"], second["input"])
            and torch.equal(first["logits"], second["logits"])
            and torch.equal(first["loss"], second["loss"])
            and list(first["gradients"]) == list(second["gradients"])
            and all(torch.equal(first["gradients"][key], second["gradients"][key])
                    for key in first["gradients"]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists() or not output.parent.is_dir():
        raise FileExistsError("Probe output must be new within an existing launcher run")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                   text=True).strip()
    if head != args.source_sha:
        raise RuntimeError("CUDA worker code commit differs from launcher source SHA")
    report = {"status": "INCOMPLETE", "source_commit": args.source_sha,
              "seed": SEED, "device": DEVICE, "input_shape": [2, 3, 9, 9],
              "class_labels": [0, 1], "repeats_per_model": 2,
              "official_png_pixels_read": False, "optimizer_steps": 0,
              "started_utc": _utc(), "models": []}
    try:
        seed_strict(SEED, device=DEVICE)
        torch.cuda.init()
        if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
            raise RuntimeError("Strict deterministic mode was not activated")
        if torch.backends.cudnn.benchmark or not torch.backends.cudnn.deterministic:
            raise RuntimeError("cuDNN strict settings are missing")
        report["environment"] = record_environment(
            SEED, {"num_workers": 0, "pin_memory": False,
                   "data_source": "synthetic_cuda_tensors"}, "fp32")
        free, total = torch.cuda.mem_get_info(0)
        report["gpu_free_before_bytes"] = int(free)
        report["gpu_total_bytes"] = int(total)
        for name, spec in registry().items():
            try:
                first, first_snapshot = _one_attempt(name, spec)
                second, second_snapshot = _one_attempt(name, spec)
                exact = _compare_snapshots(first_snapshot, second_snapshot)
                item = {"model_name": name, "status": "PASS" if exact else "FAIL",
                        "same_environment_exact_repeat": exact,
                        "attempts": [first, second],
                        "optimizer_step_calls": 0,
                        "reason": None if exact else "Synthetic input/logits/loss/gradients differ"}
                report["models"].append(item)
                print(json.dumps({"model_name": name, "status": item["status"],
                                  "exact_repeat": exact, "optimizer_steps": 0}), flush=True)
                if not exact:
                    break
            except Exception as error:
                report["models"].append({"model_name": name, "status": "FAIL",
                                         "error": str(error), "traceback": traceback.format_exc(),
                                         "optimizer_step_calls": 0})
                print(json.dumps({"model_name": name, "status": "FAIL",
                                  "error": str(error)}), flush=True)
                break
        report["status"] = "PASS" if len(report["models"]) == 11 and all(
            model["status"] == "PASS" for model in report["models"]) else "FAIL"
    except Exception as error:
        report["status"] = "FAIL"
        report["fatal_error"] = str(error)
        report["traceback"] = traceback.format_exc()
    report["finished_utc"] = _utc()
    report["cpu_peak_working_set_bytes"] = _peak_working_set_bytes()
    report["optimizer_steps"] = 0
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "models_attempted": len(report["models"]),
                      "models_passed": sum(model["status"] == "PASS" for model in report["models"]),
                      "optimizer_steps": 0}), flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
