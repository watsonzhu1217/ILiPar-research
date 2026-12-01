"""Future opt-in Train/Val full-pass throughput probe with zero parameter updates.

Default invocation refuses to run. Round 22 executes synthetic tests only.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
ROUND18 = ROOT / "18_independent_training_pipeline"
MODELDIR = Path(__file__).resolve().parents[1] / "models"
for path in (str(MODELDIR), str(ROUND18)):
    if path not in sys.path:
        sys.path.insert(0, path)
from ablation_factory import build_pair, load_registry, sha256, state_sha  # noqa: E402
from pipeline.model_factory import build_model, registry  # noqa: E402
from models.forward_adapters import forward_logits  # noqa: E402


MAIN_IDS = ("DWPar", "STPar", "IDWPar_100", "IDWPar_075", "IDWPar_050",
            "ISTPar_100", "ISTPar_075", "ISTPar_050", "CANet",
            "EfficientNetB0", "MobileNetV3Small")
CONTROL_IDS = ("IDWPar_100_SB", "ISTPar_100_LSTM")
BATCH_SIZE = 16
NUM_WORKERS = 0
PIN_MEMORY = False


def cpu_memory_bytes():
    """Current RSS and process-lifetime high-water mark (not a model peak)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        counts = Counters()
        counts.cb = ctypes.sizeof(Counters)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        get_memory.restype = wintypes.BOOL
        ok = get_memory(get_process(), ctypes.byref(counts), counts.cb)
        if not ok:
            raise OSError("GetProcessMemoryInfo failed")
        return {"current_rss_bytes": int(counts.WorkingSetSize),
                "process_lifetime_peak_rss_bytes": int(counts.PeakWorkingSetSize)}
    if platform.system() == "Linux":
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        import resource
        return {"current_rss_bytes": pages * os.sysconf("SC_PAGE_SIZE"),
                "process_lifetime_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)}
    raise OSError("Current RSS sampling is not implemented on this platform")


def observed_class_counts(loader, expected):
    """Check ImageFolder target metadata without opening any image."""
    from collections import Counter

    counts = Counter(int(target) for target in loader.dataset.targets)
    actual = [counts.get(index, 0) for index in range(len(expected))]
    if set(counts) - set(range(len(expected))) or actual != list(expected):
        raise AssertionError(f"Per-class Train/Val count mismatch: {actual} != {list(expected)}")
    return actual


def environment_identity():
    return {"git_commit_full": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python_executable": sys.executable, "python": platform.python_version(),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "cudnn_enabled": bool(torch.backends.cudnn.enabled),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None}


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _one_loader(model, loader, device, training):
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    loading_seconds = 0.0
    transfer_seconds = 0.0
    compute_seconds = 0.0
    samples = 0
    batches = 0
    loss_sum = 0.0
    wall_start = time.perf_counter()
    rss_peak = cpu_memory_bytes()["current_rss_bytes"]
    t = time.perf_counter()
    iterator = iter(loader)
    loading_seconds += time.perf_counter() - t
    while True:
        t = time.perf_counter()
        try:
            inputs, targets = next(iterator)
        except StopIteration:
            break
        loading_seconds += time.perf_counter() - t
        t = time.perf_counter()
        inputs = inputs.to(device, non_blocking=False)
        targets = targets.to(device, non_blocking=False)
        _sync(device)
        transfer_seconds += time.perf_counter() - t
        t = time.perf_counter()
        if training:
            model.zero_grad(set_to_none=True)
            logits = forward_logits(model, inputs)
            loss = criterion(logits, targets)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Non-finite Train loss")
            loss.backward()
            if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                raise FloatingPointError("Non-finite Train gradient")
        else:
            with torch.no_grad():
                logits = forward_logits(model, inputs)
                loss = criterion(logits, targets)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Non-finite Val loss")
        _sync(device)
        compute_seconds += time.perf_counter() - t
        samples += int(inputs.shape[0])
        batches += 1
        loss_sum += float(loss.item()) * int(inputs.shape[0])
        rss_peak = max(rss_peak, cpu_memory_bytes()["current_rss_bytes"])
    wall_seconds = time.perf_counter() - wall_start
    total = loading_seconds + transfer_seconds + compute_seconds
    return {"split": "train" if training else "val", "samples": samples, "batches": batches,
            "data_loading_seconds": loading_seconds, "forward_backward_seconds" if training else "validation_compute_seconds": compute_seconds,
            "host_to_device_seconds": transfer_seconds,
            "accounted_seconds": total, "wall_seconds": wall_seconds,
            "unattributed_wall_seconds": max(0.0, wall_seconds - total),
            "samples_per_second": samples / wall_seconds if wall_seconds else None,
            "cpu_rss_sampled_peak_bytes": rss_peak,
            "cpu_rss_sampling_scope": "sampled at split start and after every batch; transient between-sample peaks may be missed",
            "mean_ce_loss_for_probe_only": loss_sum / samples if samples else None}


def measure_no_update_pass(model, train_loader, val_loader, device):
    """No optimizer exists; BN running buffers may change in this disposable model."""
    device = torch.device(device)
    model = model.to(device)
    before_weights = state_sha(dict(model.named_parameters()))
    before_buffers = state_sha(dict(model.named_buffers()))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cpu_before = cpu_memory_bytes()
    train = _one_loader(model, train_loader, device, training=True)
    val = _one_loader(model, val_loader, device, training=False)
    after_weights = state_sha(dict(model.named_parameters()))
    after_buffers = state_sha(dict(model.named_buffers()))
    if before_weights != after_weights:
        raise AssertionError("Weights changed during no-update probe")
    cpu_after = cpu_memory_bytes()
    return {"train": train, "val": val, "optimizer_created": False,
            "adam_state_present": False, "optimizer_steps": 0,
            "full_training_epoch_equivalent": False,
            "throughput_limitation": "No Adam state, optimizer.step, scheduler or checkpoint I/O; this is not complete training-epoch performance",
            "weights_updated": False, "parameter_sha256_before": before_weights,
            "parameter_sha256_after": after_weights,
            "bn_or_other_buffers_changed": before_buffers != after_buffers,
            "cpu_rss_bytes_before": cpu_before["current_rss_bytes"],
            "cpu_rss_bytes_after": cpu_after["current_rss_bytes"],
            "cpu_rss_sampled_peak_bytes": max(cpu_before["current_rss_bytes"], cpu_after["current_rss_bytes"],
                                              train["cpu_rss_sampled_peak_bytes"], val["cpu_rss_sampled_peak_bytes"]),
            "process_lifetime_peak_rss_bytes_after": cpu_after["process_lifetime_peak_rss_bytes"],
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None}


def make_candidate_model(model_id, seed):
    if model_id == "IDWPar_100_SB":
        pair = build_pair("C2", seed)
        return pair["control"], pair["control_state_sha256"], {
            "treatment_model_id": pair["treatment_model_id"],
            "treatment_state_sha256": pair["treatment_state_sha256"],
            "shared_state_sha256": pair["shared"]["shared_state_sha256"],
            "data_order_seed": pair["data_order_seed"],
            "training_config_sha256": pair["training_config_sha256"]}
    if model_id == "ISTPar_100_LSTM":
        pair = build_pair("C4", seed)
        return pair["control"], pair["control_state_sha256"], {
            "treatment_model_id": pair["treatment_model_id"],
            "treatment_state_sha256": pair["treatment_state_sha256"],
            "shared_state_sha256": pair["shared"]["shared_state_sha256"],
            "data_order_seed": pair["data_order_seed"],
            "training_config_sha256": pair["training_config_sha256"]}
    spec = registry()[model_id]
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = build_model(model_id, temporal_order_mode="correct" if spec["temporal_modes"] else None)
    return model, state_sha(model.state_dict()), None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-no-update-probe", action="store_true",
                        help="Explicitly authorize a real full Train/Val no-update pass")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--run-id", type=str)
    args = parser.parse_args(argv)
    if not args.execute_no_update_probe:
        parser.error("Refusing real data access without --execute-no-update-probe")
    if not args.run_id or not args.run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("A unique alphanumeric --run-id is required")
    cfg = load_registry()
    if args.seed not in cfg["candidate_seed_set"]:
        parser.error("Seed must be in the candidate seed set")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the candidate full-pass resource measurement")

    # Import the reader only after explicit opt-in. No Test loader is constructed.
    from pipeline.data_io import inspect_frozen_dataset, make_loader
    from pipeline.constants import EXPECTED_COUNTS

    dataset_identity = inspect_frozen_dataset(hash_manifest=True)
    output = Path(__file__).resolve().parents[1] / "outputs" / f"{args.run_id}.json"
    if output.exists():
        parser.error(f"Refusing to overwrite {output}")
    rows = []
    specs = registry()
    if tuple(specs) != MAIN_IDS:
        raise ValueError("Main registry model order/count drift")
    for model_id in MAIN_IDS + CONTROL_IDS:
        model, init_sha, pairing = make_candidate_model(model_id, args.seed)
        gen = torch.Generator().manual_seed(args.seed)
        loader_setup_start = time.perf_counter()
        train_loader = make_loader("train", batch_size=BATCH_SIZE, shuffle=True,
                                   num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, generator=gen)
        val_loader = make_loader("val", batch_size=BATCH_SIZE, shuffle=False,
                                 num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
        loader_setup_seconds = time.perf_counter() - loader_setup_start
        train_counts = observed_class_counts(train_loader, EXPECTED_COUNTS["train"])
        val_counts = observed_class_counts(val_loader, EXPECTED_COUNTS["val"])
        measurements = measure_no_update_pass(model, train_loader, val_loader, "cuda:0")
        if measurements["train"]["samples"] != sum(EXPECTED_COUNTS["train"]) or measurements["val"]["samples"] != sum(EXPECTED_COUNTS["val"]):
            raise AssertionError("Full Train/Val traversal count mismatch")
        source_sha = (sha256(ROOT / specs[model_id]["source"]) if model_id in specs
                      else sha256(MODELDIR / "ablation_models.py"))
        rows.append({"model_id": model_id, "source_sha256": source_sha,
                     "initialization_state_sha256": init_sha,
                     "pairing_identity": pairing,
                     "observed_train_class_counts": train_counts,
                     "observed_val_class_counts": val_counts,
                     "loader_setup_seconds": loader_setup_seconds, **measurements})
        del model, train_loader, val_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result = {"scope": "opt-in no-update full Train/Val throughput; no Test loader",
              "environment": environment_identity(),
              "training_authorized": False, "seed": args.seed, "dataset_identity": dataset_identity,
              "candidate_loader": cfg["candidate_loader"], "python": platform.python_version(),
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
              "ablation_registry_sha256": sha256(Path(__file__).resolve().parents[1] / "configs/ablation_registry.json"),
              "guarded_source_sha256": {rel: cfg["guarded_files"][rel] for rel in (
                  "18_independent_training_pipeline/pipeline/data_io.py",
                  "18_independent_training_pipeline/pipeline/constants.py",
                  "22_core_ablation/models/ablation_factory.py",
                  "22_core_ablation/models/ablation_models.py")},
              "probe_source_sha256": sha256(Path(__file__).resolve()),
              "model_count": len(rows), "rows": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(output)


if __name__ == "__main__":
    main()
