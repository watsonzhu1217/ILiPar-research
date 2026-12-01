"""Formal single-experiment worker. Import only after authorization_gate passes."""
from __future__ import annotations

import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch

from . import checkpoints as tx
from .common import ROOT, ROUND, authorization_gate, digest, git_identity, matrix, policy, read_json, replace_json, sha, utc, write_new_json

for relative in ("18_independent_training_pipeline", "20_training_protocol_hardening",
                 "19_training_chain_validation", "22_core_ablation/models"):
    path = str(ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

from pipeline.constants import CLASS_ORDER, EXPECTED_COUNTS  # noqa: E402
from pipeline.data_io import inspect_frozen_dataset, make_loader  # noqa: E402
from pipeline.model_factory import build_model, registry  # noqa: E402
from models.forward_adapters import forward_logits  # noqa: E402
from r20.metrics import FiveClassAccumulator  # noqa: E402
from r20.reproducibility import capture_rng, record_environment, restore_rng, seed_strict  # noqa: E402
from r20.scheduler import make_scheduler, scheduler_step  # noqa: E402
from r19.early_stopping import EarlyStopping  # noqa: E402
from ablation_factory import build_pair, state_sha  # noqa: E402


def checked_loader(split, **kwargs):
    if split not in ("train", "val"):
        raise PermissionError("Round 24 formal worker may never construct a Test loader")
    return make_loader(split, **kwargs)


def _make_model(task):
    """CPU construction; verify direct treatment SHA against the paired arm."""
    name, seed = task["model"], task["seed"]
    pair_kind = ("C2" if name in ("IDWPar_100", "IDWPar_100_SB") else
                 "C4" if name in ("ISTPar_100", "ISTPar_100_LSTM") else None)
    pairing = None
    if pair_kind:
        pair = build_pair(pair_kind, seed)
        treatment_name = pair["treatment_model_id"]
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            direct = build_model(treatment_name, temporal_order_mode="correct" if pair_kind == "C4" else None)
        direct_sha = state_sha(direct.state_dict())
        if direct_sha != pair["treatment_state_sha256"] or not pair["shared"]["exact"]:
            raise ValueError("Direct treatment and paired treatment initialization differ")
        model = pair["control"] if name.endswith(("_SB", "_LSTM")) else direct
        pairing = {"kind": pair_kind, "treatment_model": treatment_name,
                   "control_model": pair["control_model_id"],
                   "direct_treatment_state_sha256": direct_sha,
                   "paired_treatment_state_sha256": pair["treatment_state_sha256"],
                   "control_state_sha256": pair["control_state_sha256"],
                   "shared_state_sha256": pair["shared"]["shared_state_sha256"],
                   "ablation_factory_sha256": sha(ROOT / "22_core_ablation/models/ablation_factory.py"),
                   "ablation_registry_sha256": sha(ROOT / "22_core_ablation/configs/ablation_registry.json"),
                   "treatment_source_sha256": registry()[treatment_name]["source_sha256"],
                   "data_order_seed": seed,
                   "training_config_sha256": pair["training_config_sha256"]}
    else:
        spec = registry()[name]
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            model = build_model(name, temporal_order_mode="correct" if spec["temporal_modes"] else None)
    return model, state_sha(model.state_dict()), pairing


def _identity(task, code, proposal, init_sha, pairing):
    return {"experiment_id": task["experiment_id"], "model": task["model"], "seed": task["seed"],
            "git_commit": code["commit"], "git_branch": code["branch"],
            "model_source": task["source"], "model_source_sha256": task["source_sha256"],
            "initialization_state_sha256": init_sha, "pairing": pairing,
            "data_order_seed": task["data_order_seed"],
            "training_config_sha256": task["training_config_sha256"],
            "dataset_run_id": proposal["dataset_run_id"],
            "protocol_version": proposal["protocol_version"],
            "protocol_sha256": proposal["protocol_sha256"],
            "manifest_sha256": proposal["manifest_sha256"],
            "class_order": list(CLASS_ORDER), "transform": "ToTensor",
            "test_pixel_access": False}


def _heartbeat(matrix_dir, task, epoch, batch, phase, last_sha, interval, *, force=False):
    path = Path(matrix_dir) / "heartbeat.json"
    now = time.monotonic()
    previous = getattr(_heartbeat, "_last", 0.0)
    if force or now - previous >= interval:
        replace_json(path, {"experiment_id": task["experiment_id"], "model": task["model"],
                            "seed": task["seed"], "epoch": epoch, "batch": batch,
                            "phase": phase, "last_checkpoint_sha256": last_sha,
                            "pid": os.getpid(), "updated_utc": utc()})
        _heartbeat._last = now


def _run_epoch(model, loader, optimizer, criterion, device, *, train, matrix_dir, task, epoch, last_sha, interval):
    model.train(train)
    accumulator = FiveClassAccumulator() if not train else None
    samples, loss_sum = 0, 0.0
    for batch_number, (images, labels) in enumerate(loader, 1):
        if tuple(images.shape[1:]) != (3, 9, 9) or labels.dtype != torch.long:
            raise ValueError("Frozen input/label contract mismatch")
        images, labels = images.to(device), labels.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
            logits = forward_logits(model, images)
            loss = criterion(logits, labels)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite Train loss")
            loss.backward()
            if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                raise FloatingPointError("Nonfinite gradient")
            optimizer.step()
            if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
                raise FloatingPointError("Nonfinite parameter")
        else:
            with torch.no_grad():
                logits = forward_logits(model, images)
                loss = criterion(logits, labels)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite Val loss")
                accumulator.update(logits, labels)
        samples += len(labels)
        loss_sum += float(loss.detach()) * len(labels)
        _heartbeat(matrix_dir, task, epoch, batch_number, "train" if train else "val", last_sha, interval)
    if samples == 0:
        raise ValueError("Empty Train/Val loader")
    result = {"samples": samples, "mean_loss": loss_sum / samples}
    if accumulator is not None:
        result.update(accumulator.compute())
    return result


def _last_payload(identity, proposal, environment, model, optimizer, scheduler, stopping, generator,
                  epoch, best_epoch, best_metric):
    return {"format": tx.FORMAT, "kind": "last", "identity": identity,
            "training_config": proposal, "training_config_sha256": digest(proposal),
            "environment": environment,
            "model_state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
            "early_stopping": {"patience": stopping.patience, "min_delta": stopping.min_delta,
                               "best_score": stopping.best_score, "best_epoch": stopping.best_epoch,
                               "bad_epochs": stopping.bad_epochs},
            "rng_state": capture_rng(generator), "completed_epoch": epoch,
            "best_epoch": best_epoch, "best_metric": best_metric}


def _best_payload(last):
    return {key: last[key] for key in ("format", "identity", "training_config",
                                   "training_config_sha256", "environment",
                                   "model_state_dict", "completed_epoch", "best_epoch", "best_metric")} | {"kind": "best"}


def consume_run_retry_approval(run_dir, matrix_dir, task, code_sha, proposal_sha, attempt_id):
    """Check the run-level handoff against the current attempt before consuming it."""
    from .attempts import latest, task_dir
    approval = Path(run_dir) / "retry_approval.json"
    if not approval.is_file():
        raise PermissionError("FAILED task requires explicit retry-failed approval")
    current = latest(matrix_dir, task["experiment_id"])
    record = read_json(approval)
    if (not attempt_id or current is None or current.get("attempt_id") != attempt_id
            or current.get("status") != "RUNNING"
            or record.get("failed_attempt") != current.get("previous_attempt")
            or record.get("code_sha") != code_sha
            or record.get("proposal_sha") != proposal_sha):
        raise PermissionError("Run-level retry approval identity mismatch")
    reference = record.get("consumed_approval")
    if not isinstance(reference, str) or not isinstance(record.get("consumed_approval_sha256"), str):
        raise PermissionError("Consumed approval reference missing")
    consumed = (Path(matrix_dir) / reference).resolve()
    if consumed.parent != task_dir(matrix_dir, task["experiment_id"]).resolve():
        raise PermissionError("Consumed approval path escaped attempt journal")
    consumed_record = read_json(consumed)
    if (consumed.name != f"retry_used-{consumed_record.get('approval_id')}.json"
            or sha(consumed) != record["consumed_approval_sha256"]
            or consumed_record.get("experiment_id") != task["experiment_id"]
            or consumed_record.get("failed_attempt") != current["previous_attempt"]
            or consumed_record.get("code_sha") != code_sha
            or consumed_record.get("training_config_sha256") != proposal_sha):
        raise PermissionError("Consumed retry approval does not match run handoff")
    used = Path(run_dir) / f"retry_approval_used-{attempt_id}.json"
    if used.exists():
        raise FileExistsError("Run-level approval already consumed")
    os.rename(approval, used)
    return used


def run_task(task, code, matrix_dir, *, authorization_path=None, confirmation=False, attempt_id=None):
    """Repeat the independent gate even for direct Python callers."""
    actual_code = git_identity(require_clean=True)
    if code != actual_code:
        raise PermissionError("Worker code identity mismatch")
    authorization_gate(authorization_path, confirmation, code=actual_code)
    cfg, proposal = policy()
    if task not in matrix():
        raise ValueError("Unknown matrix task")
    if proposal["device"] != "cuda:0" or not torch.cuda.is_available():
        raise RuntimeError("Strict CUDA required; no CPU fallback")
    dataset_identity = inspect_frozen_dataset(hash_manifest=True)
    if dataset_identity["manifest_sha256"] != proposal["manifest_sha256"]:
        raise ValueError("Frozen dataset identity mismatch")
    generator = seed_strict(task["seed"], device="cuda:0")
    model, init_sha, pairing = _make_model(task)
    identity = _identity(task, code, proposal, init_sha, pairing)
    device = torch.device("cuda:0")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=proposal["optimizer"]["learning_rate"],
                                 weight_decay=proposal["optimizer"]["weight_decay"])
    scheduler = make_scheduler(optimizer, proposal["scheduler"])
    stopping = EarlyStopping(proposal["early_stopping"]["patience"],
                             proposal["early_stopping"]["min_delta"])
    environment = record_environment(task["seed"],
                                     {"batch_size": proposal["batch_size"], "num_workers": proposal["num_workers"],
                                      "pin_memory": proposal["pin_memory"]}, proposal["precision"])
    from .environment import check_matrix
    run_dir = Path(matrix_dir) / "runs" / task["experiment_id"]
    if not run_dir.exists():
        check_matrix(matrix_dir, environment)
        state = tx.prepare_run(run_dir, identity, proposal, environment)
    else:
        if tx.reconcile_complete(run_dir, identity, proposal, expected_environment=environment):
            return "COMPLETE"
        state, last = tx.verify_committed_state(run_dir, identity, proposal,
                                                expected_environment=environment)
        check_matrix(matrix_dir, environment)
        if state["status"] == "FAILED":
            consume_run_retry_approval(run_dir, matrix_dir, task, code["commit"],
                                       cfg["proposal_sha256"], attempt_id)
        if state["status"] not in ("RUNNING", "PAUSED", "INTERRUPTED", "FAILED", "PLANNED"):
            raise ValueError("Run state cannot be resumed")
        if last is not None:
            model.load_state_dict(last["model_state_dict"], strict=True)
            optimizer.load_state_dict(last["optimizer_state_dict"])
            if scheduler is None and last["scheduler_state_dict"] is not None:
                raise ValueError("Unexpected scheduler state")
            if scheduler is not None:
                scheduler.load_state_dict(last["scheduler_state_dict"])
            stop = last["early_stopping"]
            if stop["patience"] != stopping.patience or stop["min_delta"] != stopping.min_delta:
                raise ValueError("EarlyStopping config changed")
            stopping.best_score, stopping.best_epoch, stopping.bad_epochs = (
                stop["best_score"], stop["best_epoch"], stop["bad_epochs"])
            restore_rng(last["rng_state"], generator)
    tx.set_status(run_dir, "RUNNING")
    if state["completed_epoch"] and (state["completed_epoch"] >= proposal["max_epochs"]
                                      or stopping.bad_epochs >= stopping.patience):
        tx.mark_complete(run_dir, identity, proposal)
        return "COMPLETE"
    train_loader = checked_loader("train", batch_size=proposal["batch_size"], shuffle=True,
                               num_workers=proposal["num_workers"], pin_memory=proposal["pin_memory"],
                               generator=generator)
    val_loader = checked_loader("val", batch_size=proposal["batch_size"], shuffle=False,
                             num_workers=proposal["num_workers"], pin_memory=proposal["pin_memory"])
    from collections import Counter
    for split, loader in (("train", train_loader), ("val", val_loader)):
        observed = Counter(loader.dataset.targets)
        if [observed.get(i, 0) for i in range(5)] != list(EXPECTED_COUNTS[split]):
            raise ValueError(f"{split} five-class counts changed")
    criterion = torch.nn.CrossEntropyLoss()
    for epoch in range(state["completed_epoch"] + 1, proposal["max_epochs"] + 1):
        started = time.perf_counter()
        last_sha = state["last_refs"][-1]["sha256"] if state["last_refs"] else None
        _heartbeat(matrix_dir, task, epoch, 0, "train", last_sha, cfg["heartbeat_seconds"], force=True)
        train = _run_epoch(model, train_loader, optimizer, criterion, device, train=True,
                           matrix_dir=matrix_dir, task=task, epoch=epoch, last_sha=last_sha,
                           interval=cfg["heartbeat_seconds"])
        val = _run_epoch(model, val_loader, optimizer, criterion, device, train=False,
                         matrix_dir=matrix_dir, task=task, epoch=epoch, last_sha=last_sha,
                         interval=cfg["heartbeat_seconds"])
        metric = val["macro_f1"]
        if not math.isfinite(metric):
            raise FloatingPointError("Nonfinite Val macro-F1")
        scheduler_step(scheduler, metric)
        stop_info = stopping.update(metric, epoch)
        best_improved = state["best_metric"] is None or metric > state["best_metric"]
        best_epoch = epoch if best_improved else state["best_epoch"]
        best_metric = metric if best_improved else state["best_metric"]
        last = _last_payload(identity, proposal, environment, model, optimizer, scheduler, stopping,
                             generator, epoch, best_epoch, best_metric)
        row = {"epoch": epoch, "train": train, "val": val, "val_macro_f1": metric,
               "early_stopping": stop_info, "duration_seconds": time.perf_counter() - started,
               "learning_rate_after_scheduler": optimizer.param_groups[0]["lr"]}
        state = tx.commit_epoch(run_dir, identity, proposal, state, last, row,
                                best_payload=_best_payload(last) if best_improved else None)
        _heartbeat(matrix_dir, task, epoch, 0, "committed", state["last_refs"][-1]["sha256"],
                   cfg["heartbeat_seconds"], force=True)
        if (Path(matrix_dir) / "PAUSE.request").exists():
            tx.set_status(run_dir, "PAUSED")
            replace_json(run_dir / "PAUSED.json", {"epoch": epoch, "paused_utc": utc(),
                           "last_checkpoint": state["last_refs"][-1]})
            return "PAUSED"
        if stop_info["stop"]:
            break
    tx.mark_complete(run_dir, identity, proposal)
    return "COMPLETE"


def record_failure(run_dir, error):
    run_dir = Path(run_dir)
    from .environment import EnvironmentDriftError
    if isinstance(error, EnvironmentDriftError):
        return  # Attempt ledger records refusal; historical run state stays untouched.
    if not run_dir.is_dir() or not (run_dir / "run_state.json").is_file():
        return
    tx.set_status(run_dir, "FAILED")
    name = "failure.json" if not (run_dir / "failure.json").exists() else f"failure-{int(time.time())}.json"
    write_new_json(run_dir / name, {"failed_utc": utc(), "error_type": type(error).__name__,
                                     "error": str(error), "traceback": traceback.format_exc()})
