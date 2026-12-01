"""Guarded epoch engine exercised only by tiny synthetic CPU data in Round 20.

The official dataset and eleven registered models cannot enter this entry point.
It has no Test loader argument and does not select on Test results.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
for relative in ("18_independent_training_pipeline", "19_training_chain_validation"):
    item = str(ROOT / relative)
    if item not in sys.path:
        sys.path.insert(0, item)

from pipeline.model_adapters import forward_logits  # noqa: E402
from r19.early_stopping import EarlyStopping  # noqa: E402

from .checkpoint import (FORMAT_VERSION, config_digest, file_sha256,
                         load_checkpoint, save_checkpoint)
from .experiment_config import CLASS_TO_INDEX, validate_synthetic_config
from .metrics import CLASS_ORDER, FiveClassAccumulator
from .reproducibility import capture_rng, record_environment, restore_rng, seed_strict
from .scheduler import make_scheduler, scheduler_step
from .synthetic_data import SyntheticTinyNet, make_synthetic_loaders


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_new_json(path: Path, record: dict) -> None:
    encoded = (json.dumps(record, sort_keys=True, indent=2, ensure_ascii=False,
                          allow_nan=False) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


def _append_jsonl(path: Path, record: dict) -> None:
    encoded = (json.dumps(record, sort_keys=True, ensure_ascii=False,
                          allow_nan=False) + "\n").encode("utf-8")
    with path.open("ab") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


def _batch(batch):
    if not isinstance(batch, (list, tuple)) or len(batch) not in (2, 3):
        raise ValueError("Expected images, labels and optional synthetic row positions")
    images, labels = batch[:2]
    positions = batch[2] if len(batch) == 3 else None
    if (not isinstance(images, torch.Tensor) or not isinstance(labels, torch.Tensor)
            or images.ndim != 4 or tuple(images.shape[1:]) != (3, 9, 9)
            or images.dtype != torch.float32 or labels.dtype != torch.long
            or labels.ndim != 1 or images.shape[0] != labels.shape[0]
            or images.shape[0] == 0):
        raise ValueError("Invalid frozen-shape synthetic batch")
    if not bool(torch.isfinite(images).all()) or bool(torch.any(images < -10)) or bool(torch.any(images > 10)):
        raise ValueError("Synthetic batch contains invalid pixels")
    if bool(torch.any(labels < 0)) or bool(torch.any(labels > 4)):
        raise ValueError("Labels outside frozen class range")
    if positions is not None and (not isinstance(positions, torch.Tensor)
                                  or positions.ndim != 1 or positions.shape[0] != labels.shape[0]):
        raise ValueError("Invalid synthetic order trace")
    return images, labels, positions


def train_one_epoch(model, loader, criterion, optimizer, device, *, clip_grad_norm=None):
    """Fail on nonfinite logits/loss/gradients/parameters before writing any checkpoint."""
    model.train()
    loss_sum = 0.0
    samples = 0
    order = []
    nonzero_gradient_tensors = 0
    for raw in loader:
        images, labels, positions = _batch(raw)
        if positions is not None:
            order.extend(int(value) for value in positions.tolist())
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = forward_logits(model, images)
        loss = criterion(logits, labels)
        if loss.ndim != 0 or not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite or nonscalar training loss")
        loss.backward()
        batch_nonzero = 0
        for parameter in model.parameters():
            if not parameter.requires_grad or parameter.grad is None:
                continue
            if not bool(torch.isfinite(parameter.grad).all()):
                raise FloatingPointError("Nonfinite training gradient")
            if bool(torch.any(parameter.grad != 0)):
                batch_nonzero += 1
        if batch_nonzero == 0:
            raise FloatingPointError("No nonzero training gradient")
        nonzero_gradient_tensors += batch_nonzero
        if clip_grad_norm is not None:
            if (isinstance(clip_grad_norm, bool) or not isinstance(clip_grad_norm, (int, float))
                    or not math.isfinite(clip_grad_norm) or clip_grad_norm <= 0):
                raise ValueError("clip_grad_norm must be finite and positive")
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm,
                                           error_if_nonfinite=True)
        optimizer.step()
        if any(not bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
            raise FloatingPointError("Nonfinite parameter after optimizer step")
        for state in optimizer.state.values():
            if any(isinstance(value, torch.Tensor) and not bool(torch.isfinite(value).all())
                   for value in state.values()):
                raise FloatingPointError("Nonfinite optimizer state")
        loss_sum += float(loss.detach()) * len(labels)
        samples += len(labels)
    if samples == 0:
        raise ValueError("Empty train loader")
    return {"mean_loss": loss_sum / samples, "samples": samples,
            "order_trace": order, "nonzero_gradient_tensors": nonzero_gradient_tensors}


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    accumulator = FiveClassAccumulator()
    weighted_loss = 0.0
    samples = 0
    for raw in loader:
        images, labels, _ = _batch(raw)
        images, labels = images.to(device), labels.to(device)
        logits = forward_logits(model, images)
        loss = criterion(logits, labels)
        if loss.ndim != 0 or not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite or nonscalar validation loss")
        accumulator.update(logits, labels)
        weighted_loss += float(loss) * len(labels)
        samples += len(labels)
    result = accumulator.compute()
    if samples != result["samples"]:
        raise RuntimeError("Validation sample count drift")
    result["val_loss"] = weighted_loss / samples
    return result


def _identity(config: dict) -> dict:
    source = ROOT / "20_training_protocol_hardening/r20/synthetic_data.py"
    return {
        "model_name": "SyntheticTinyNet",
        "model_source_sha256": file_sha256(source),
        "experiment_id": config["experiment_id"],
        "git_commit": config["git_commit"],
        "temporal_order_mode": None,
        "class_order": list(CLASS_ORDER),
        "class_to_index": dict(CLASS_TO_INDEX),
        "dataset_run_id": "SYNTHETIC",
        "protocol_version": "SYNTHETIC-TEST-v1",
        "protocol_sha256": "0" * 64,
        "manifest_sha256": "0" * 64,
        "transform_config": "TaggedSyntheticDataset-9x9x3-fp32",
        "seed": config["seed"],
        "training_config_sha256": config_digest(config),
    }


def _stop_state(stopping: EarlyStopping) -> dict:
    return {"patience": stopping.patience, "min_delta": stopping.min_delta,
            "best_score": stopping.best_score, "best_epoch": stopping.best_epoch,
            "bad_epochs": stopping.bad_epochs}


def _restore_stop_state(stopping: EarlyStopping, state: dict, epoch: int) -> None:
    if (not isinstance(state, dict) or state.get("patience") != stopping.patience
            or state.get("min_delta") != stopping.min_delta
            or state.get("best_epoch") is None
            or not isinstance(state.get("bad_epochs"), int)
            or state["bad_epochs"] < 0 or state["best_epoch"] > epoch):
        raise ValueError("Incomplete or mismatched early-stopping state")
    best = state["best_score"]
    if not isinstance(best, (int, float)) or not math.isfinite(best):
        raise ValueError("Invalid restored best metric")
    stopping.best_score = float(best)
    stopping.best_epoch = int(state["best_epoch"])
    stopping.bad_epochs = int(state["bad_epochs"])


def _checkpoint_payload(kind, identity, config, model, optimizer, scheduler,
                        epoch, stopping, generator):
    return {"checkpoint_format_version": FORMAT_VERSION, "checkpoint_kind": kind,
            "identity": identity, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch, "best_metric": stopping.best_score,
            "best_epoch": stopping.best_epoch, "early_stopping": _stop_state(stopping),
            "rng_state": capture_rng(generator), "training_config": config}


def _read_records(path: Path) -> list[dict]:
    records = []
    with path.open("rb") as stream:
        for raw in stream:
            if not raw.endswith(b"\n") or not raw.strip():
                raise ValueError("Partial or blank epoch log record")
            records.append(json.loads(raw.decode("utf-8")))
    if any(record.get("epoch") != index + 1 for index, record in enumerate(records)):
        raise ValueError("Epoch log order or completeness mismatch")
    return records


def run_synthetic_training(config: dict, output_dir: str | Path, *,
                           resume_checkpoint: str | Path | None = None,
                           resume_sha256: str | None = None,
                           stop_after_epoch: int | None = None,
                           inject_failure_after_epoch: int | None = None) -> dict:
    """Run only an in-memory tiny model; no official model or PNG can be supplied."""
    validate_synthetic_config(config)
    if stop_after_epoch is not None and (type(stop_after_epoch) is not int or
                                         not 1 <= stop_after_epoch < config["max_epochs"]):
        raise ValueError("Controlled stop must be before final epoch")
    if inject_failure_after_epoch is not None and (type(inject_failure_after_epoch) is not int or
                                                    not 1 <= inject_failure_after_epoch <= config["max_epochs"]):
        raise ValueError("Invalid synthetic failure epoch")
    destination = Path(output_dir).resolve()
    identity = _identity(config)
    resume = resume_checkpoint is not None
    if resume != (resume_sha256 is not None):
        raise ValueError("Resume path and expected SHA must be supplied together")
    if resume:
        if (not destination.is_dir() or not (destination / "INCOMPLETE").is_file()
                or (destination / "COMPLETE.json").exists()
                or (destination / "failure.json").exists()):
            raise RuntimeError("Only an incomplete, reviewed epoch-boundary run may resume")
        meta = json.loads((destination / "run_meta.json").read_text(encoding="utf-8"))
        if meta.get("identity") != identity or meta.get("training_config_sha256") != config_digest(config):
            raise ValueError("Run metadata identity changed")
        records = _read_records(destination / "epochs.jsonl")
        if not records:
            raise ValueError("No completed epoch to resume")
        last = records[-1]["last_checkpoint"]
        expected_path = destination / last["relative_path"]
        if (Path(resume_checkpoint).resolve() != expected_path.resolve()
                or resume_sha256 != last["sha256"]):
            raise ValueError("Resume must use the most recent recorded Last checkpoint")
    else:
        destination.mkdir(parents=True, exist_ok=False)
        (destination / "checkpoints").mkdir()
        _write_new_json(destination / "run_meta.json",
                        {"mode": "SYNTHETIC_ONLY", "created_utc": _utc_now(),
                         "identity": identity, "training_config_sha256": config_digest(config),
                         "training_authorized": False})
        (destination / "INCOMPLETE").write_text("Synthetic run incomplete until COMPLETE.json exists.\n",
                                                   encoding="utf-8")
        records = []
    try:
        generator = torch.Generator()
        seed_strict(config["seed"], generator, device="cpu")
        model = SyntheticTinyNet().to("cpu")
        train_loader, val_loader = make_synthetic_loaders(
            seed=config["seed"], batch_size=config["batch_size"], generator=generator)
        if not getattr(train_loader.dataset, "synthetic_only", False) or not getattr(val_loader.dataset, "synthetic_only", False):
            raise PermissionError("Only in-memory tagged synthetic data is permitted")
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(),
                                     lr=config["optimizer"]["learning_rate"],
                                     weight_decay=config["optimizer"]["weight_decay"])
        scheduler = make_scheduler(optimizer, config["scheduler"])
        stopping = EarlyStopping(**config["early_stopping"])
        environment = record_environment(config["seed"],
                                         {"num_workers": 0, "pin_memory": False,
                                          "batch_size": config["batch_size"], "shuffle_train": True},
                                         "fp32")
        start_epoch = 1
        if resume:
            saved = load_checkpoint(expected_path, identity, resume_sha256)
            if saved["checkpoint_kind"] != "last" or saved["epoch"] != records[-1]["epoch"]:
                raise ValueError("Not a complete Last checkpoint for the logged epoch")
            if saved["training_config"] != config:
                raise ValueError("Training config changed since checkpoint")
            model.load_state_dict(saved["model_state_dict"], strict=True)
            optimizer.load_state_dict(saved["optimizer_state_dict"])
            if scheduler is None and saved["scheduler_state_dict"] is not None:
                raise ValueError("Scheduler unexpectedly present in checkpoint")
            if scheduler is not None:
                if saved["scheduler_state_dict"] is None:
                    raise ValueError("Scheduler state missing from checkpoint")
                scheduler.load_state_dict(saved["scheduler_state_dict"])
            _restore_stop_state(stopping, saved["early_stopping"], saved["epoch"])
            restore_rng(saved["rng_state"], generator)
            start_epoch = saved["epoch"] + 1
            if start_epoch > config["max_epochs"]:
                raise ValueError("Checkpoint already reached configured epoch limit")
        cumulative = sum(record["epoch_seconds"] for record in records)
        for epoch in range(start_epoch, config["max_epochs"] + 1):
            begin = time.perf_counter()
            current_lr = float(optimizer.param_groups[0]["lr"])
            train = train_one_epoch(model, train_loader, criterion, optimizer, "cpu",
                                    clip_grad_norm=config.get("gradient_clip_norm"))
            validation = validate_one_epoch(model, val_loader, criterion, "cpu")
            macro_f1 = validation["macro_f1"]
            if not math.isfinite(macro_f1):
                raise FloatingPointError("Nonfinite validation macro-F1")
            step = stopping.update(macro_f1, epoch)
            scheduler_step(scheduler, macro_f1)
            next_lr = float(optimizer.param_groups[0]["lr"])
            duration = time.perf_counter() - begin
            cumulative += duration
            stem = f"epoch-{epoch:04d}"
            best_record = None
            if step["improved"]:
                best_path = destination / "checkpoints" / f"best-{stem}.pth"
                best_record = save_checkpoint(
                    best_path, _checkpoint_payload("best", identity, config, model, optimizer,
                                                   scheduler, epoch, stopping, generator))
            last_path = destination / "checkpoints" / f"last-{stem}.pth"
            last_record = save_checkpoint(
                last_path, _checkpoint_payload("last", identity, config, model, optimizer,
                                               scheduler, epoch, stopping, generator))
            log = {"epoch": epoch, "train_loss": train["mean_loss"],
                   "train_samples": train["samples"], "val_loss": validation["val_loss"],
                   "val_samples": validation["samples"], "accuracy": validation["accuracy"],
                   "macro_precision": validation["macro_precision"],
                   "macro_recall": validation["macro_recall"], "macro_f1": macro_f1,
                   "per_class": validation["per_class"],
                   "confusion_matrix": validation["confusion_matrix"],
                   "confusion_rows": "true_class", "confusion_columns": "predicted_class",
                   "learning_rate": current_lr, "next_learning_rate": next_lr,
                   "epoch_seconds": duration, "cumulative_seconds": cumulative,
                   "gpu_peak_allocated_bytes": 0, "best_epoch": stopping.best_epoch,
                   "early_stopping": step, "synthetic_order_trace": train["order_trace"],
                   "nonzero_gradient_tensors": train["nonzero_gradient_tensors"],
                   "last_checkpoint": {"relative_path": f"checkpoints/{last_path.name}",
                                       "sha256": last_record["sha256"], "bytes": last_record["bytes"]},
                   "best_checkpoint": (None if best_record is None else
                                       {"relative_path": f"checkpoints/{best_path.name}",
                                        "sha256": best_record["sha256"], "bytes": best_record["bytes"]})}
            _append_jsonl(destination / "epochs.jsonl", log)
            records.append(log)
            if inject_failure_after_epoch == epoch:
                raise RuntimeError("Controlled synthetic failure after completed epoch")
            if stop_after_epoch == epoch:
                return {"status": "CONTROLLED_INTERRUPTION", "records": records,
                        "identity": identity, "environment": environment,
                        "output_dir": str(destination)}
            if step["stop"]:
                break
        marker = {"status": "COMPLETE", "mode": "SYNTHETIC_ONLY",
                  "training_authorized": False, "completed_utc": _utc_now(),
                  "epochs_completed": len(records), "best_epoch": stopping.best_epoch,
                  "best_macro_f1": stopping.best_score,
                  "epoch_log_sha256": file_sha256(destination / "epochs.jsonl"),
                  "last_checkpoint": records[-1]["last_checkpoint"],
                  "identity": identity}
        _write_new_json(destination / "COMPLETE.json", marker)
        (destination / "INCOMPLETE").unlink()
        return {"status": "COMPLETE", "records": records, "identity": identity,
                "environment": environment, "output_dir": str(destination),
                "marker": marker}
    except Exception as exc:
        if destination.is_dir() and not (destination / "failure.json").exists():
            _write_new_json(destination / "failure.json",
                            {"status": "FAIL", "error_type": type(exc).__name__,
                             "error": str(exc), "traceback": traceback.format_exc(),
                             "failed_utc": _utc_now()})
        raise
