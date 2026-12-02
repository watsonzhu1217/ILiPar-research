"""Round 26-B bounded Train/Val benchmark. No formal optimizer or training run."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUND = ROOT / "26_formal_training_readiness"
sys.path[:0] = [str(ROOT / p) for p in ("18_independent_training_pipeline", "22_core_ablation/models", "24_formal_training_engine")]

import torch
from torch.utils.data import DataLoader
from pipeline.constants import DATASET_REL, CLASS_ORDER, EXPECTED_COUNTS
from pipeline.data_io import FixedClassImageFolder, load_png
from pipeline.model_factory import registry
from models.forward_adapters import forward_logits
from engine.common import MODELS, matrix
from engine.worker import _make_model
from ablation_factory import state_sha


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def percentile(values, p):
    v = sorted(values)
    if not v:
        return None
    pos = (len(v) - 1) * p / 100
    lo = math.floor(pos)
    return v[lo] + (v[math.ceil(pos)] - v[lo]) * (pos - lo)


def stats(values):
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "p90": percentile(values, 90), "p95": percentile(values, 95),
            "std": statistics.stdev(values) if len(values) > 1 else None,
            "first": values[0] if values else None}


def process_rss():
    if os.name != "nt":
        return None
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return {"working_set_bytes": int(counters.WorkingSetSize), "peak_working_set_bytes": int(counters.PeakWorkingSetSize)}


def monitor():
    stamp = datetime.now(timezone.utc).isoformat()
    fields = "timestamp,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks.sm"
    try:
        p = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        gpu = {"fields": fields.split(","), "raw": p.stdout.strip(), "returncode": p.returncode,
               "stderr": p.stderr.strip()}
    except Exception as e:
        gpu = {"available": False, "error": repr(e)}
    power = None
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("ac", ctypes.c_ubyte), ("battery", ctypes.c_ubyte), ("percent", ctypes.c_ubyte),
                        ("flag", ctypes.c_ubyte), ("battery_life", ctypes.c_ulong), ("full_life", ctypes.c_ulong)]
        s = Status()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
            power = {"ac_line_status": int(s.ac), "battery_percent": int(s.percent)}
    return {"utc": stamp, "gpu": gpu, "process_memory": process_rss(), "power": power,
            "disk_free_bytes": shutil.disk_usage(ROOT).free}


def safe_split(split):
    if split not in ("train", "val"):
        raise PermissionError("Round 26-B may only decode Train/Val PNG")
    return split


def verify_identity():
    if subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip() != "audit/26-formal-training-readiness":
        raise RuntimeError("Wrong audit branch")
    proposal_path = ROOT / "20_training_protocol_hardening/configs/training_protocol_proposal.json"
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    if proposal["training_authorized"] is not False or proposal["status"] != "PROPOSAL_ONLY":
        raise PermissionError("Formal training authorization unexpectedly changed")
    guarded = json.loads((ROOT / "00_project_control/ROUND25C_SHA_MANIFEST.json").read_text(encoding="utf-8"))["protected"]
    hashes = {name: sha(ROOT / name) for name in guarded}
    if any(hashes[name] != row["research_sha256"] for name, row in guarded.items()):
        raise ValueError("Protected file SHA mismatch")
    if not (ROOT / DATASET_REL / "COMPLETE.json").is_file():
        raise FileNotFoundError("Frozen dataset COMPLETE marker missing")
    tasks = matrix()
    if len(tasks) != 39 or {t["model"] for t in tasks} != set(MODELS):
        raise ValueError("Formal task matrix drift")
    return {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "tag": "formal-training-v1.0", "protected_sha256": hashes,
            "proposal_sha256": sha(proposal_path), "proposal": proposal,
            "dataset_root": DATASET_REL, "dataset_manifest_sha256": proposal["manifest_sha256"]}


def datasets_with_counter(counter):
    result = {}
    timing = {}
    for split in ("train", "val"):
        safe_split(split)
        def counted(path, split=split):
            counter[split] += 1
            return load_png(path)
        started = time.perf_counter()
        ds = FixedClassImageFolder(ROOT / DATASET_REL / "images" / split, loader=counted)
        elapsed = time.perf_counter() - started
        if list(ds.classes) != list(CLASS_ORDER) or len(ds) != sum(EXPECTED_COUNTS[split]):
            raise ValueError(f"Frozen {split} class/count mismatch")
        actual = [sum(1 for _, target in ds.samples if target == i) for i in range(5)]
        if tuple(actual) != EXPECTED_COUNTS[split]:
            raise ValueError(f"Frozen {split} per-class count mismatch")
        result[split] = ds
        timing[split] = {"enumeration_seconds": elapsed, "files_enumerated": len(ds), "counts": actual}
    return result, timing


def one_window(model, dataset, split, *, seed, warmup, measured, deadline):
    safe_split(split)
    generator = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    loader = DataLoader(dataset, batch_size=16, shuffle=(split == "train"), num_workers=0,
                        pin_memory=False, generator=generator)
    loader_seconds = time.perf_counter() - start
    start = time.perf_counter()
    iterator = iter(loader)
    iterator_seconds = time.perf_counter() - start
    criterion = torch.nn.CrossEntropyLoss()
    rows = []
    model.train(split == "train")
    for i in range(warmup + measured):
        if time.monotonic() >= deadline:
            raise TimeoutError("Global 60-minute bounded benchmark deadline")
        t0 = time.perf_counter()
        images, labels = next(iterator)
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        x, y = images.to("cuda:0", non_blocking=False), labels.to("cuda:0", non_blocking=False)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if split == "train":
            model.zero_grad(set_to_none=True)
            logits = forward_logits(model, x)
            loss = criterion(logits, y)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite Train loss")
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            loss.backward()
            torch.cuda.synchronize()
            t4 = time.perf_counter()
            if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                raise FloatingPointError("Nonfinite Train gradient")
        else:
            with torch.no_grad():
                logits = forward_logits(model, x)
                loss = criterion(logits, y)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite Val loss")
            torch.cuda.synchronize()
            t3 = t4 = time.perf_counter()
        if i >= warmup:
            rows.append({"batch": i - warmup, "images": len(labels), "read_seconds": t1-t0,
                         "transfer_seconds": t2-t1, "forward_loss_seconds": t3-t2,
                         "backward_seconds": t4-t3 if split == "train" else 0.0,
                         "synchronized_total_seconds": t4-t0})
        del images, labels, x, y, logits, loss
    del iterator, loader
    return {"loader_construct_seconds": loader_seconds, "iterator_construct_seconds": iterator_seconds,
            "warmup_batches": warmup, "measured_batches": measured, "rows": rows}


def synthetic_adam_and_checkpoint(model, temp_dir, name):
    # Shape-matched independent storage; never attach an optimizer to a formal model.
    params = [torch.nn.Parameter(torch.zeros_like(p.detach(), device="cuda:0")) for p in model.parameters()]
    real_ptrs = {p.data_ptr() for p in model.parameters()}
    if any(p.data_ptr() in real_ptrs for p in params):
        raise AssertionError("Synthetic parameter shares formal model storage")
    opt = torch.optim.Adam(params, lr=1e-4, weight_decay=0)
    steps = []
    torch.cuda.reset_peak_memory_stats(0)
    for _ in range(4):
        for p in params:
            p.grad = torch.ones_like(p)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.step()  # synthetic parameters only
        torch.cuda.synchronize()
        steps.append(time.perf_counter()-t0)
        opt.zero_grad(set_to_none=True)
    state_bytes = sum(t.numel()*t.element_size() for s in opt.state.values() for t in s.values() if isinstance(t, torch.Tensor))
    state = {k: torch.zeros_like(v, device="cpu") for k, v in model.state_dict().items()}
    payloads = {"best": {"format": "ILiPar-R24-1", "kind": "best", "model_state_dict": state},
                "last": {"format": "ILiPar-R24-1", "kind": "last", "model_state_dict": state,
                         "optimizer_state_dict": opt.state_dict(), "synthetic_only": True}}
    files = {}
    for kind, payload in payloads.items():
        path = temp_dir / f"{name}-{kind}.pt"
        start = time.perf_counter()
        with path.open("xb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        write_seconds = time.perf_counter()-start
        start = time.perf_counter()
        digest = sha(path)
        hash_seconds = time.perf_counter()-start
        files[kind] = {"bytes": path.stat().st_size, "write_fsync_seconds": write_seconds,
                       "sha256_seconds": hash_seconds, "sha256": digest}
        path.unlink()  # only newly created synthetic file
    del opt, params, state, payloads
    return {"first_step_seconds": steps[0], "stable_steps_seconds": steps[1:],
            "synthetic_step_count": len(steps), "optimizer_state_tensor_bytes": state_bytes,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(0), "files": files,
            "formal_optimizer_constructed": False, "formal_optimizer_steps": 0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-batches", type=int, default=48)
    p.add_argument("--val-batches", type=int, default=24)
    p.add_argument("--train-warmup", type=int, default=4)
    p.add_argument("--val-warmup", type=int, default=2)
    p.add_argument("--max-minutes", type=float, default=60)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not (1 <= args.train_batches <= 48 and 1 <= args.val_batches <= 24 and
            0 <= args.train_warmup <= 4 and 0 <= args.val_warmup <= 2 and 0 < args.max_minutes <= 60):
        raise ValueError("Bounded Round 26-B limits exceeded")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.output.parent.resolve() != (ROUND / "reports").resolve():
        raise ValueError("Only small audit JSON under Round 26 reports is allowed")
    identity = verify_identity()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU fallback")
    deadline = time.monotonic() + args.max_minutes*60
    result = {"identity": identity, "started_utc": datetime.now(timezone.utc).isoformat(),
              "environment": {"python": sys.version, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                              "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
                              "allow_tf32": torch.backends.cuda.matmul.allow_tf32},
              "limits": vars(args) | {"output": str(args.output.resolve().relative_to(ROOT))},
              "models": {}, "actual_png_reads": {"train": 0, "val": 0, "test": 0},
              "formal_optimizer_steps": 0, "formal_training_run": False, "resource_samples": [monitor()]}
    counter = result["actual_png_reads"]
    datasets, result["dataset_enumeration"] = datasets_with_counter(counter)
    result["resource_samples"].append(monitor())
    temp_dir = ROOT / "24_formal_training_engine/outputs" / f"round26b-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    if temp_dir.exists():
        raise FileExistsError(temp_dir)
    temp_dir.mkdir(parents=True)
    result["synthetic_temp_dir"] = str(temp_dir.relative_to(ROOT))
    tasks = {t["model"]: t for t in matrix() if t["seed"] == 20261128}
    try:
        for name in MODELS:
            if time.monotonic() >= deadline:
                result["stopped_reason"] = "global deadline before model " + name
                break
            record = {"started_utc": datetime.now(timezone.utc).isoformat(), "resource_before": monitor()}
            start = time.perf_counter()
            model = None
            try:
                t0 = time.perf_counter()
                model, initial_sha, pairing = _make_model(tasks[name])
                record["init_seconds"] = time.perf_counter() - t0
                record["initial_state_sha256"] = initial_sha
                record["pairing"] = pairing
                record["parameters"] = sum(p.numel() for p in model.parameters())
                record["source_sha256"] = tasks[name]["source_sha256"]
                before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.to("cuda:0")
                torch.cuda.reset_peak_memory_stats(0)
                record["windows"] = {}
                for w in range(2):
                    record["windows"][str(w+1)] = {}
                    for split, warm, count in (("train", args.train_warmup, args.train_batches),
                                               ("val", args.val_warmup, args.val_batches)):
                        record["windows"][str(w+1)][split] = one_window(
                            model, datasets[split], split, seed=20261128 + w,
                            warmup=warm, measured=count, deadline=deadline)
                    record.setdefault("resource_between_windows", []).append(monitor())
                record["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
                record["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
                record["gpu_free_bytes_after_windows"] = torch.cuda.mem_get_info(0)[0]
                model.load_state_dict(before, strict=True)
                record["state_restored_exact"] = all(torch.equal(before[k], v.detach().cpu()) for k, v in model.state_dict().items())
                if not record["state_restored_exact"]:
                    raise AssertionError("Model state not restored")
                record["synthetic"] = synthetic_adam_and_checkpoint(model, temp_dir, name)
                record["status"] = "PASS"
            except Exception as exc:
                record["status"] = "FAIL"
                record["error"] = repr(exc)
                result["stopped_reason"] = f"Model {name}: {exc!r}"
            finally:
                record["elapsed_seconds"] = time.perf_counter()-start
                record["resource_after"] = monitor()
                result["models"][name] = record
                if model is not None:
                    del model
                torch.cuda.empty_cache()
                result["actual_png_reads"] = counter.copy()
                result["last_update_utc"] = datetime.now(timezone.utc).isoformat()
                args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            if record["status"] != "PASS":
                break
    finally:
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        result["actual_png_reads"] = counter.copy()
        result["resource_samples"].append(monitor())
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"completed": sum(v["status"] == "PASS" for v in result["models"].values()),
                      "png_reads": counter, "stopped_reason": result.get("stopped_reason"),
                      "result": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
