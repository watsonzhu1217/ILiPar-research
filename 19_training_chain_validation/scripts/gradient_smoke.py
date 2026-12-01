"""Exactly one CUDA Adam update per model; no epoch, test inference or saved weight."""

import argparse
import json
import math
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "18_independent_training_pipeline"))

import torch  # noqa: E402

from pipeline.constants import (CLASS_ORDER, CLASS_TO_INDEX, DATASET_RUN_ID,
                                MANIFEST_SHA256, PROTOCOL_SHA256, PROTOCOL_VERSION)  # noqa: E402
from pipeline.data_io import inspect_frozen_dataset, sha256_stream  # noqa: E402
from pipeline.model_adapters import forward_logits  # noqa: E402
from pipeline.model_factory import build_model, compare_structure, registry  # noqa: E402
from pipeline.reproducibility import environment_record, seed_all  # noqa: E402
from r19.checkpoint_guard import IDENTITY_KEYS, load_checked, save_checked  # noqa: E402
from r19.config_guard import git_guard, validate_config  # noqa: E402
from r19.inventory import verify_loaders_and_sample  # noqa: E402


class CountingAdam(torch.optim.Adam):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_calls = 0

    def step(self, closure=None):
        if self.step_calls >= 1:
            raise RuntimeError("More than one optimizer.step is forbidden")
        self.step_calls += 1
        return super().step(closure)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _identity(config, spec):
    return {"model_name": config["model_name"], "model_source_sha256": spec["source_sha256"],
            "experiment_id": config["experiment_id"], "git_commit": config["git_commit"],
            "temporal_order_mode": config["temporal_order_mode"],
            "class_order": list(CLASS_ORDER), "class_to_index": dict(CLASS_TO_INDEX),
            "dataset_run_id": DATASET_RUN_ID, "protocol_version": PROTOCOL_VERSION,
            "protocol_sha256": PROTOCOL_SHA256, "manifest_sha256": MANIFEST_SHA256,
            "transform_config": "ToTensor", "seed": config["seed"]}


def _checkpoint_metadata(identity, config, environment):
    return {**identity, "best_epoch": 0, "best_val_macro_f1": None,
            "training_config": {"purpose": "bounded_gradient_smoke", "optimizer": "Adam",
                                "learning_rate": config["learning_rate"],
                                "weight_decay": config["weight_decay"], "batch_size": 5},
            "environment": environment}


def smoke_one(name, config, batches, checkpoint_dir, environment):
    start = time.perf_counter()
    spec = registry()[name]
    mode = "correct" if spec["temporal_modes"] else None
    local = {**config, "model_name": name, "temporal_order_mode": mode,
             "experiment_id": f"{config['experiment_id']}-{name}"}
    validate_config(local, execute_gradient_smoke=True, check_paths=False)
    seed_all(local["seed"])
    torch.cuda.reset_peak_memory_stats(0)
    model = build_model(name, temporal_order_mode=mode).to("cuda:0")
    if sum(p.numel() for p in model.parameters()) != spec["parameters"]:
        raise ValueError("Parameter count drift")
    model.train()
    optimizer = CountingAdam(model.parameters(), lr=local["learning_rate"],
                             weight_decay=local["weight_decay"])
    criterion = torch.nn.CrossEntropyLoss()
    images, labels = (tensor.to("cuda:0") for tensor in batches["train"])
    before = {key: p.detach().clone() for key, p in model.named_parameters() if p.requires_grad}
    optimizer.zero_grad(set_to_none=True)
    logits = forward_logits(model, images)
    if logits.shape != (5, 5):
        raise ValueError("Training logits shape mismatch")
    loss = criterion(logits, labels)
    if loss.ndim != 0 or not torch.isfinite(loss):
        raise FloatingPointError("Training loss invalid")
    train_loss = float(loss.detach())
    loss.backward()
    grad_finite = True
    grad_nonzero_tensors = grad_zero_tensors = grad_none_tensors = 0
    grad_nonzero_elements = 0
    grad_squares = 0.0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            grad_none_tensors += 1
            continue
        if not torch.isfinite(p.grad).all():
            grad_finite = False
            break
        nonzero = int(torch.count_nonzero(p.grad))
        grad_nonzero_elements += nonzero
        if nonzero:
            grad_nonzero_tensors += 1
        else:
            grad_zero_tensors += 1
        grad_squares += float(torch.sum(p.grad.double().square()))
    if not grad_finite or grad_nonzero_tensors == 0 or not math.isfinite(grad_squares):
        raise FloatingPointError("No finite nonzero gradient")
    gradient_norm = math.sqrt(grad_squares)
    optimizer.step()
    if optimizer.step_calls != 1:
        raise RuntimeError("Adam step count mismatch")
    changes = [(p.detach() - before[key]).abs().max().item()
               for key, p in model.named_parameters() if p.requires_grad]
    max_change = max(changes)
    if not math.isfinite(max_change) or max_change <= 0:
        raise RuntimeError("No effective parameter update")
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Nonfinite parameter after update")
    state_tensors = [v for state in optimizer.state.values() for v in state.values()
                     if isinstance(v, torch.Tensor)]
    if any(not torch.isfinite(v).all() for v in state_tensors):
        raise FloatingPointError("Nonfinite optimizer state")
    model.eval()
    val_images, val_labels = (tensor.to("cuda:0") for tensor in batches["val"])
    with torch.no_grad():
        val_logits = forward_logits(model, val_images)
        val_loss = criterion(val_logits, val_labels)
    if val_logits.shape != (5, 5) or not torch.isfinite(val_loss):
        raise FloatingPointError("Validation forward/loss invalid")
    identity = _identity(local, spec)
    metadata = _checkpoint_metadata(identity, local, environment)
    with tempfile.TemporaryDirectory(dir=checkpoint_dir, prefix=f"{name}-") as temporary:
        path = Path(temporary) / "synthetic_after_one_step.pth"
        saved = save_checked(path, model, metadata, identity)
        restored = build_model(name, temporal_order_mode=mode)
        loaded = load_checked(path, restored, identity)
        old_state, new_state = model.state_dict(), restored.state_dict()
        exact = list(old_state) == list(new_state) and all(
            torch.equal(value.detach().cpu(), new_state[key]) for key, value in old_state.items())
        if not exact or any(loaded[key] != identity[key] for key in IDENTITY_KEYS):
            raise RuntimeError("Checkpoint strict restore mismatch")
    temporary_removed = not Path(temporary).exists() and not path.exists()
    torch.cuda.synchronize()
    output = {"model_name": name, "model_source_sha256": spec["source_sha256"],
              "temporal_order_mode": mode, "parameters": spec["parameters"],
              "train_loss": train_loss, "val_loss": float(val_loss),
              "train_logits_shape": list(logits.shape), "val_logits_shape": list(val_logits.shape),
              "gradient_finite": grad_finite, "gradient_norm": gradient_norm,
              "gradient_nonzero_parameter_tensors": grad_nonzero_tensors,
              "gradient_zero_parameter_tensors": grad_zero_tensors,
              "gradient_none_parameter_tensors": grad_none_tensors,
              "gradient_nonzero_elements": grad_nonzero_elements,
              "max_parameter_abs_change": max_change, "optimizer_step_calls": optimizer.step_calls,
              "optimizer_state_tensors": len(state_tensors), "checkpoint_sha256": saved["sha256"],
              "checkpoint_bytes": saved["bytes"], "checkpoint_restored_exact": exact,
              "temporary_checkpoint_removed": temporary_removed,
              "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
              "elapsed_seconds": time.perf_counter() - start, "status": "PASS"}
    del model, optimizer, restored, before, images, labels, val_images, val_labels
    torch.cuda.empty_cache()
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--execute-gradient-smoke", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not args.execute_gradient_smoke or config.get("gradient_smoke_authorized") is not True:
        raise PermissionError("Dedicated CLI flag and config authorization both required")
    git = git_guard(config["git_commit"])
    names = list(registry())
    if config.get("model_names") != names or config.get("batch_size") != 5 or config.get("seed") != 20261128:
        raise ValueError("Frozen smoke model list/batch/seed mismatch")
    if config.get("learning_rate") != 1e-4 or config.get("weight_decay") != 0:
        raise ValueError("Frozen smoke Adam settings mismatch")
    run_id = config.get("run_id")
    if not isinstance(run_id, str) or not run_id or config_path.name != f"{run_id}.json":
        raise ValueError("Run ID/config identity mismatch")
    run_dir = HERE / "outputs/runs" / run_id
    if run_dir.exists():
        raise FileExistsError("Run ID already used; never resume or retry this smoke")
    for name in names:
        spec = registry()[name]
        local = {**config, "model_name": name,
                 "temporal_order_mode": "correct" if spec["temporal_modes"] else None,
                 "experiment_id": f"{config['experiment_id']}-{name}"}
        validate_config(local, execute_gradient_smoke=True)
        structure = compare_structure(name, local["temporal_order_mode"])
        if not structure["keys_equal"] or not structure["shapes_equal"] or structure["parameters_adapted"] != spec["parameters"]:
            raise ValueError(f"Source/model structure drift: {name}")
    if not torch.cuda.is_available() or "RTX 5060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected CUDA GPU unavailable; no CPU fallback")
    with torch.no_grad():
        probe = torch.nn.Conv2d(3, 4, 3).to("cuda:0")(torch.zeros(1, 3, 9, 9, device="cuda:0"))
    if not torch.isfinite(probe).all():
        raise RuntimeError("CUDA convolution probe failed")
    dataset = inspect_frozen_dataset(hash_manifest=True)
    inventory_path = HERE / "outputs/dataset_inventory.json"
    sample_path = HERE / "outputs/fixed_sample_manifest.json"
    if (sha256_stream(inventory_path) != config.get("dataset_inventory_sha256")
            or sha256_stream(sample_path) != config.get("sample_manifest_sha256")):
        raise ValueError("Inventory/sample identity mismatch")
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    sample_manifest = json.loads(sample_path.read_text(encoding="utf-8"))
    if (sample_manifest.get("seed") != 20261128
            or sample_manifest.get("samples") != inventory.get("samples")
            or sample_manifest.get("test_pixels_read") is not False):
        raise ValueError("Frozen sample list and inventory disagree")
    if inventory["total_png"] != 509835 or inventory["test_pixels_read"] is not False:
        raise ValueError("Inventory not complete or test pixel boundary broken")
    for split in ("train", "val", "test"):
        for i, name in enumerate(CLASS_ORDER):
            if inventory["cells"][split][name]["png_count"] != dataset["expected_counts"][split][name]:
                raise ValueError(f"Inventory cell drift: {split}/{name}")
    batches = verify_loaders_and_sample(inventory)
    for split in ("train", "val"):
        for item in inventory["samples"][split]:
            if sha256_stream(ROOT / item["relative_path"]) != item["file_sha256"]:
                raise ValueError("Fixed sample changed")
    if git_guard(config["git_commit"]) != git:
        raise RuntimeError("Git state drift before gradient")
    run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = run_dir / "checkpoints"
    log_dir = run_dir / "logs"
    checkpoint_dir.mkdir()
    log_dir.mkdir()
    environment = environment_record()
    meta = {"run_id": run_id, "status": "INCOMPLETE", "created_utc": utc_now(),
            "git": git, "environment": environment, "config_sha256": sha256_stream(config_path),
            "inventory_sha256": sha256_stream(inventory_path),
            "sample_manifest_sha256": sha256_stream(sample_path),
            "protocol_sha256": PROTOCOL_SHA256, "manifest_sha256": MANIFEST_SHA256,
            "dataset_run_id": DATASET_RUN_ID, "test_pixels_read": False,
            "formal_training_executed": False}
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    results = []
    log_path = log_dir / "model_results.jsonl"
    fatal = False
    for name in names:
        print(f"START {name} {utc_now()}", flush=True)
        try:
            item = smoke_one(name, config, batches, checkpoint_dir, environment)
        except Exception as error:
            item = {"model_name": name, "status": "FAIL", "error": str(error),
                    "traceback": traceback.format_exc(), "optimizer_step_calls": "unknown_after_failure"}
            if isinstance(error, torch.cuda.OutOfMemoryError) or any(
                    word in str(error).lower() for word in ("cuda error", "cudnn", "cuda out of memory", "driver")):
                fatal = True
        results.append(item)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(json.dumps({k: item.get(k) for k in ("model_name", "status", "optimizer_step_calls",
                                                  "max_parameter_abs_change", "error")}, ensure_ascii=False), flush=True)
        if fatal:
            break
    report = {"status": "PASS" if len(results) == 11 and all(x["status"] == "PASS" for x in results) else "FAIL",
              "run_id": run_id, "git_commit": config["git_commit"], "environment": environment,
              "config_sha256": meta["config_sha256"], "inventory_sha256": meta["inventory_sha256"],
              "sample_manifest_sha256": meta["sample_manifest_sha256"], "dataset_run_id": DATASET_RUN_ID,
              "protocol_sha256": PROTOCOL_SHA256, "manifest_sha256": MANIFEST_SHA256,
              "class_to_index": CLASS_TO_INDEX, "transform": "ToTensor", "seed": 20261128,
              "models": results, "test_pixels_read": False, "formal_training_executed": False,
              "finished_utc": utc_now()}
    (run_dir / "gradient_smoke_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta["status"] = report["status"]
    meta["finished_utc"] = report["finished_utc"]
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "models_attempted": len(results),
                      "models_passed": sum(x["status"] == "PASS" for x in results),
                      "run_id": run_id}, ensure_ascii=False))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
