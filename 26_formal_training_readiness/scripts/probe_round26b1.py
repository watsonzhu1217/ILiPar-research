"""Strict/default CUDA synthetic parity probe; no PNG, formal optimizer or Run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "26_formal_training_readiness/reports/round26b1_results.json"
BASE = ROOT / "26_formal_training_readiness/reports/round26b_model_timings.json"
SEED = 20261128


def snapshot_runs():
    """Read metadata only; do not hash or open user checkpoints."""
    root = ROOT / "training_runs"
    if not root.exists():
        return {"exists": False, "entries": 0, "metadata_sha256": None}
    h, count = hashlib.sha256(), 0
    for path in sorted(root.rglob("*")):
        st = path.stat()
        row = [str(path.relative_to(root)), path.is_dir(), st.st_size, st.st_mtime_ns]
        h.update(json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n")
        count += 1
    return {"exists": True, "entries": count, "metadata_sha256": h.hexdigest()}


def _time_cuda(call):
    import torch
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = call()
    torch.cuda.synchronize()
    return time.perf_counter() - start, out


def _child(mode):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8" or os.environ.get("PYTHONHASHSEED") != str(SEED):
        raise RuntimeError("Child CUDA environment was not set before Torch import")
    import torch
    sys.path[:0] = [str(ROOT / p) for p in ("18_independent_training_pipeline", "20_training_protocol_hardening", "22_core_ablation/models", "24_formal_training_engine")]
    from engine.common import MODELS, matrix
    from engine.worker import _make_model, _heartbeat
    from models.forward_adapters import forward_logits
    from r20.metrics import FiveClassAccumulator
    from r20.reproducibility import capture_rng, seed_strict

    if mode == "strict":
        generator = seed_strict(SEED, device="cuda:0")
    else:
        torch.manual_seed(SEED)
        generator = torch.Generator().manual_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    flags = {"CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
             "PYTHONHASHSEED": os.environ["PYTHONHASHSEED"],
             "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
             "cudnn_deterministic": torch.backends.cudnn.deterministic,
             "cudnn_benchmark": torch.backends.cudnn.benchmark,
             "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
             "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
             "default_dtype": str(torch.get_default_dtype()),
             "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
             "cudnn_version": torch.backends.cudnn.version(),
             "gpu": torch.cuda.get_device_name(0)}
    if mode == "strict" and (not flags["deterministic_algorithms"] or not flags["cudnn_deterministic"]
                             or flags["cudnn_benchmark"] or flags["matmul_allow_tf32"]
                             or flags["cudnn_allow_tf32"] or flags["default_dtype"] != "torch.float32"):
        raise AssertionError("Strict Worker determinism flags drift")

    tasks = {t["model"]: t for t in matrix() if t["seed"] == SEED}
    rows = {}
    g = torch.Generator().manual_seed(760026)
    image_cpu = torch.rand((16, 3, 9, 9), generator=g, dtype=torch.float32)
    label_cpu = torch.randint(0, 5, (16,), generator=g, dtype=torch.long)
    images, labels = image_cpu.to("cuda:0"), label_cpu.to("cuda:0")
    criterion = torch.nn.CrossEntropyLoss()
    with tempfile.TemporaryDirectory(prefix="round26b1-", dir=ROOT / "24_formal_training_engine/outputs") as scratch:
        scratch = Path(scratch)
        fake_task = {"experiment_id": "round26b1-synthetic", "model": "synthetic", "seed": SEED}
        _heartbeat._last = time.monotonic()
        skip_seconds, _ = _time_cuda(lambda: _heartbeat(scratch, fake_task, 1, 1, "train", None, 30))
        forced_seconds, _ = _time_cuda(lambda: _heartbeat(scratch, fake_task, 1, 1, "train", None, 30, force=True))
        if not (scratch / "heartbeat.json").exists():
            raise AssertionError("Synthetic heartbeat write missing")
        rng_seconds, captured = _time_cuda(lambda: capture_rng(generator))
        if not captured["torch_cuda"]:
            raise AssertionError("CUDA RNG not captured")
        checkpoint_meta_seconds, _ = _time_cuda(lambda: hashlib.sha256(json.dumps(
            {"synthetic": True, "epoch": 1, "model": "probe", "last_sha256": "0" * 64},
            sort_keys=True).encode()).hexdigest())

        for name in MODELS:
            model, initial_sha, pair = _make_model(tasks[name])
            before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.to("cuda:0")
            independent = [torch.nn.Parameter(torch.zeros_like(p.detach())) for p in model.parameters()]
            real_ptrs = {p.data_ptr() for p in model.parameters()}
            if any(p.data_ptr() in real_ptrs for p in independent):
                raise AssertionError("Synthetic parameter shares formal model storage")
            sample = {"initial_state_sha256": initial_sha, "pairing": pair,
                      "parameter_count": sum(p.numel() for p in model.parameters()),
                      "storage_independent": True, "train": [], "val": [],
                      "formal_optimizer_constructed": False, "formal_optimizer_steps": 0}
            try:
                model.train()
                for repeat in range(15):  # 3 warmup + 12 measured
                    model.zero_grad(set_to_none=True)
                    forward, pair_out = _time_cuda(lambda: (
                        (lambda logits: (logits, criterion(logits, labels)))(forward_logits(model, images))))
                    logits, loss = pair_out
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("Nonfinite synthetic Train loss")
                    backward, _ = _time_cuda(loss.backward)
                    grad, bad_grad = _time_cuda(lambda: any(
                        p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
                    if bad_grad:
                        raise FloatingPointError("Nonfinite synthetic gradient")
                    param, bad_param = _time_cuda(lambda: any(
                        not bool(torch.isfinite(p).all()) for p in independent))
                    if bad_param:
                        raise FloatingPointError("Nonfinite independent synthetic parameter")
                    loss_float, scalar = _time_cuda(lambda: float(loss.detach()) * len(labels))
                    if repeat >= 3:
                        sample["train"].append({"forward_loss_seconds": forward,
                                                "backward_seconds": backward,
                                                "gradient_check_seconds": grad,
                                                "synthetic_parameter_check_seconds": param,
                                                "loss_float_seconds": loss_float})
                    del logits, loss
                model.eval()
                accumulator = FiveClassAccumulator()
                for repeat in range(9):  # 1 warmup + 8 measured
                    with torch.no_grad():
                        val_forward, pair_out = _time_cuda(lambda: (
                            (lambda logits: (logits, criterion(logits, labels)))(forward_logits(model, images))))
                        logits, loss = pair_out
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError("Nonfinite synthetic Val loss")
                        metrics, _ = _time_cuda(lambda: accumulator.update(logits, labels))
                        loss_float, scalar = _time_cuda(lambda: float(loss.detach()) * len(labels))
                    if repeat >= 1:
                        sample["val"].append({"forward_loss_seconds": val_forward,
                                              "metric_update_seconds": metrics,
                                              "loss_float_seconds": loss_float})
                    del logits, loss
                _, _ = _time_cuda(lambda: accumulator.compute())
                model.load_state_dict(before, strict=True)
                sample["state_restored_exact"] = all(
                    torch.equal(before[k], v.detach().cpu()) for k, v in model.state_dict().items())
                if not sample["state_restored_exact"]:
                    raise AssertionError("Synthetic model state restore mismatch")
                sample["status"] = "PASS"
            finally:
                del model, independent
                torch.cuda.empty_cache()
            rows[name] = sample
    return {"mode": mode, "flags": flags, "models": rows,
            "one_time": {"rng_capture_seconds": rng_seconds,
                         "checkpoint_metadata_digest_seconds": checkpoint_meta_seconds,
                         "heartbeat_skip_seconds": skip_seconds,
                         "heartbeat_forced_write_seconds": forced_seconds},
            "synthetic_input": {"images_shape": list(images.shape), "dtype": str(images.dtype),
                                "labels_shape": list(labels.shape)},
            "actual_png_reads": {"train": 0, "val": 0, "test": 0},
            "formal_optimizer_steps": 0, "formal_run_created": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child-mode", choices=["strict", "default"])
    args = parser.parse_args()
    if args.child_mode:
        print(json.dumps(_child(args.child_mode), ensure_ascii=False))
        return
    if REPORT.exists():
        raise FileExistsError(REPORT)
    if not BASE.is_file():
        raise FileNotFoundError(BASE)
    before = snapshot_runs()
    results = {}
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--child-mode"]
    for mode in ("default", "strict"):
        env = os.environ.copy()
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        env["PYTHONHASHSEED"] = str(SEED)
        run = subprocess.run(command + [mode], cwd=ROOT, env=env, capture_output=True, text=True,
                             timeout=600)
        if run.returncode:
            raise RuntimeError(f"{mode} child exit={run.returncode}: {run.stderr}")
        results[mode] = json.loads(run.stdout)
    after = snapshot_runs()
    if before != after:
        raise RuntimeError("training_runs metadata changed during synthetic probe")
    record = {"started_from_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "utc": datetime.now(timezone.utc).isoformat(),
              "commands": {mode: command + [mode] for mode in results},
              "environment_set_before_torch_import": {"CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                                                     "PYTHONHASHSEED": str(SEED)},
              "training_runs_before": before, "training_runs_after": after,
              "baseline_round26b_raw_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),
              "children": results}
    REPORT.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"models_default": len(results["default"]["models"]),
                      "models_strict": len(results["strict"]["models"]),
                      "training_runs_unchanged": before == after,
                      "report": str(REPORT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
