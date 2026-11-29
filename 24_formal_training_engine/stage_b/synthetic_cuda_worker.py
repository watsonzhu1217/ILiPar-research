"""Round 24-B isolated tiny CUDA worker; never imports official models or data."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

ROUND = Path(__file__).resolve().parents[1]
ROOT = ROUND.parent
sys.path.insert(0, str(ROUND))
sys.path.insert(0, str(ROOT / "20_training_protocol_hardening"))
sys.path.insert(0, str(ROOT / "19_training_chain_validation"))

# The process launcher sets CUBLAS_WORKSPACE_CONFIG and PYTHONHASHSEED first.
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from engine import checkpoints as tx  # noqa: E402
from engine.common import ProcessLock, canonical, digest, io_retry_stats, read_json, replace_json, sha, utc, write_new_json  # noqa: E402
from r19.early_stopping import EarlyStopping  # noqa: E402
from r20.metrics import FiveClassAccumulator  # noqa: E402
from r20.reproducibility import capture_rng, restore_rng, seed_strict  # noqa: E402

SEED = 20261128
HEARTBEAT_BURST = 1
CONFIG = {"scope": "ROUND24_STAGE_B_SYNTHETIC_ONLY", "epochs": 3, "seed": SEED,
          "batch_size": 4, "optimizer": "Adam", "learning_rate": 0.005,
          "scheduler": "ReduceLROnPlateau", "patience": 5, "min_delta": 0.0,
          "dataset": "in_memory_tensors_only", "device": "cuda:0"}


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(243, 16), nn.ReLU(),
                                 nn.Dropout(p=0.3), nn.Linear(16, 5))

    def forward(self, images):
        return self.net(images)


def _normalize(value):
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        return {"dtype": str(tensor.dtype), "shape": list(tensor.shape),
                "sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest()}
    if isinstance(value, dict):
        return {str(key): _normalize(item) for key, item in sorted(value.items(), key=lambda x: str(x[0]))}
    if isinstance(value, (tuple, list)):
        return [_normalize(item) for item in value]
    if isinstance(value, np.ndarray):
        return _normalize(torch.as_tensor(value))
    if isinstance(value, np.generic):
        return _normalize(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"special_float": repr(value)}
    return value


def state_digest(value):
    return digest(_normalize(value))


def rng_equal(left, right):
    return state_digest(left) == state_digest(right)


def identity(experiment_id):
    return {"experiment_id": experiment_id, "model": "Round24StageBTinyNet",
            "seed": SEED, "code_source_sha256": sha(Path(__file__)),
            "training_config_sha256": digest(CONFIG), "data": "SYNTHETIC_ONLY",
            "test_pixel_access": False}


def environment():
    return {"python": sys.version.split()[0], "torch": str(torch.__version__),
            "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32}


def _data(generator):
    source = torch.Generator(device="cpu").manual_seed(99123)
    images = torch.rand((20, 3, 9, 9), generator=source)
    labels = torch.arange(20, dtype=torch.long) % 5
    train = DataLoader(TensorDataset(images, labels, torch.arange(20)), batch_size=4,
                       shuffle=True, generator=generator, num_workers=0)
    val = DataLoader(TensorDataset(images[:10], labels[:10]), batch_size=5,
                     shuffle=False, num_workers=0)
    return train, val


def _heartbeat(matrix_dir, experiment_id, epoch, batch, phase, last_sha):
    for _ in range(HEARTBEAT_BURST):
        replace_json(Path(matrix_dir) / "heartbeat.json",
                     {"experiment_id": experiment_id, "model": "Round24StageBTinyNet", "seed": SEED,
                      "epoch": epoch, "batch": batch, "phase": phase,
                      "last_checkpoint_sha256": last_sha, "updated_utc": utc(), "pid": os.getpid()})


def _train_epoch(model, optimizer, loader, matrix_dir, experiment_id, epoch, last_sha, delay):
    model.train()
    loss_sum, order = 0.0, []
    for batch, (images, labels, positions) in enumerate(loader, 1):
        order.extend(positions.tolist())
        images, labels = images.cuda(), labels.cuda()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Synthetic CUDA logits nonfinite")
        loss = nn.CrossEntropyLoss()(logits, labels)
        loss.backward()
        optimizer.step()  # Only TinyNet, never one of the 13 formal models.
        # Exercise all process RNG streams between committed epochs.
        random.random()
        np.random.random()
        torch.rand(1)
        torch.rand(1, device="cuda:0")
        loss_sum += float(loss.detach()) * len(labels)
        _heartbeat(matrix_dir, experiment_id, epoch, batch, "train", last_sha)
        if delay:
            time.sleep(delay)
    return {"train_loss": loss_sum / len(loader.dataset), "train_order": order,
            "train_batches": len(loader)}


@torch.no_grad()
def _validate(model, loader, matrix_dir, experiment_id, epoch, last_sha):
    model.eval()
    accumulator = FiveClassAccumulator()
    loss_sum = 0.0
    for batch, (images, labels) in enumerate(loader, 1):
        logits = model(images.cuda())
        targets = labels.cuda()
        loss_sum += float(nn.CrossEntropyLoss()(logits, targets)) * len(labels)
        accumulator.update(logits, targets)
        _heartbeat(matrix_dir, experiment_id, epoch, batch, "val", last_sha)
    metrics = accumulator.compute()
    return {"val_loss": loss_sum / len(loader.dataset), "val_macro_f1": metrics["macro_f1"],
            "confusion_matrix": metrics["confusion_matrix"]}


def _payload(kind, ident, env, model, optimizer, scheduler, stopping, generator, epoch, best_epoch, best_metric):
    payload = {"format": tx.FORMAT, "kind": kind, "identity": ident,
               "training_config": CONFIG, "training_config_sha256": digest(CONFIG),
               "environment": env,
               "model_state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
               "completed_epoch": epoch, "best_epoch": best_epoch, "best_metric": best_metric}
    if kind == "last":
        payload.update(optimizer_state_dict=optimizer.state_dict(),
                       scheduler_state_dict=scheduler.state_dict(),
                       early_stopping={"patience": stopping.patience, "min_delta": stopping.min_delta,
                                       "best_score": stopping.best_score, "best_epoch": stopping.best_epoch,
                                       "bad_epochs": stopping.bad_epochs},
                       rng_state=capture_rng(generator))
    return payload


def run(matrix_dir, experiment_id, *, stop_after=None, fail_after=None, batch_delay=0.0):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8" or os.environ.get("PYTHONHASHSEED") != str(SEED):
        raise RuntimeError("Deterministic child environment missing before Torch import")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU fallback")
    matrix_dir = Path(matrix_dir)
    run_dir = matrix_dir / "runs" / experiment_id
    ident = identity(experiment_id)
    with ProcessLock(matrix_dir / "locks" / f"{experiment_id}.lock"):
        try:
            generator = seed_strict(SEED, device="cuda:0")
            model = TinyNet().cuda()
            optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                                    factor=0.5, patience=0,
                                                                    threshold=0.0, threshold_mode="abs")
            stopping = EarlyStopping(CONFIG["patience"], CONFIG["min_delta"])
            train, val = _data(generator)
            env = environment()
            restored_rng_exact = None
            if not run_dir.exists():
                state = tx.prepare_run(run_dir, ident, CONFIG, env)
            else:
                if tx.reconcile_complete(run_dir, ident, CONFIG):
                    return {"status": "COMPLETE_ALREADY", "completed_epoch": 3}
                state, last = tx.verify_committed_state(run_dir, ident, CONFIG)
                if state["status"] == "FAILED":
                    approval = run_dir / "retry_approval.json"
                    if not approval.is_file():
                        raise PermissionError("FAILED synthetic task requires explicit retry-failed")
                    os.replace(approval, run_dir / f"retry_approval_used-{int(time.time())}.json")
                if last is not None:
                    model.load_state_dict(last["model_state_dict"], strict=True)
                    optimizer.load_state_dict(last["optimizer_state_dict"])
                    scheduler.load_state_dict(last["scheduler_state_dict"])
                    stop = last["early_stopping"]
                    stopping.best_score, stopping.best_epoch, stopping.bad_epochs = (
                        stop["best_score"], stop["best_epoch"], stop["bad_epochs"])
                    restore_rng(last["rng_state"], generator)
                    restored_rng_exact = rng_equal(capture_rng(generator), last["rng_state"])
                    if not restored_rng_exact:
                        raise AssertionError("CUDA/Python/NumPy/CPU/DataLoader RNG restore mismatch")
            tx.set_status(run_dir, "RUNNING")
            for epoch in range(state["completed_epoch"] + 1, CONFIG["epochs"] + 1):
                last_sha = state["last_refs"][-1]["sha256"] if state["last_refs"] else None
                _heartbeat(matrix_dir, experiment_id, epoch, 0, "train", last_sha)
                train_result = _train_epoch(model, optimizer, train, matrix_dir, experiment_id, epoch, last_sha, batch_delay)
                val_result = _validate(model, val, matrix_dir, experiment_id, epoch, last_sha)
                score = val_result["val_macro_f1"]
                scheduler.step(score)
                stopping_update = stopping.update(score, epoch)
                improved = state["best_metric"] is None or score > state["best_metric"]
                best_epoch = epoch if improved else state["best_epoch"]
                best_metric = score if improved else state["best_metric"]
                last_payload = _payload("last", ident, env, model, optimizer, scheduler, stopping,
                                        generator, epoch, best_epoch, best_metric)
                row = {"epoch": epoch, "val_macro_f1": score, **train_result, **val_result,
                       "scheduler_lr": optimizer.param_groups[0]["lr"],
                       "early_stopping": stopping_update,
                       "model_state_sha256": state_digest(last_payload["model_state_dict"]),
                       "adam_state_sha256": state_digest(last_payload["optimizer_state_dict"]),
                       "scheduler_state_sha256": state_digest(last_payload["scheduler_state_dict"]),
                       "rng_state_sha256": state_digest(last_payload["rng_state"])}
                best_payload = _payload("best", ident, env, model, optimizer, scheduler, stopping,
                                         generator, epoch, best_epoch, best_metric) if improved else None
                state = tx.commit_epoch(run_dir, ident, CONFIG, state, last_payload, row, best_payload=best_payload)
                _heartbeat(matrix_dir, experiment_id, epoch, 0, "committed", state["last_refs"][-1]["sha256"])
                if fail_after == epoch:
                    raise RuntimeError(f"Injected synthetic Python failure after committed epoch {epoch}")
                if (matrix_dir / "PAUSE.request").exists():
                    tx.set_status(run_dir, "PAUSED")
                    replace_json(run_dir / "PAUSED.json", {"completed_epoch": epoch,
                                  "head_commit": state["head_commit"], "paused_utc": utc()})
                    return {"status": "PAUSED", "completed_epoch": epoch,
                            "pause_after_commit": True, "restored_rng_exact": restored_rng_exact}
                if stop_after == epoch:
                    return {"status": "INTERRUPTED_AFTER_COMMIT", "completed_epoch": epoch,
                            "restored_rng_exact": restored_rng_exact}
            tx.mark_complete(run_dir, ident, CONFIG)
            return {"status": "COMPLETE", "completed_epoch": CONFIG["epochs"],
                    "restored_rng_exact": restored_rng_exact, "cuda_rng_devices": torch.cuda.device_count(),
                    "io_retry_stats": io_retry_stats()}
        except Exception as error:
            if run_dir.is_dir() and (run_dir / "run_state.json").is_file():
                tx.set_status(run_dir, "FAILED")
                name = "failure.json" if not (run_dir / "failure.json").exists() else f"failure-{int(time.time())}.json"
                write_new_json(run_dir / name, {"error": str(error), "type": type(error).__name__,
                                                "traceback": traceback.format_exc(), "failed_utc": utc()})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--fail-after", type=int)
    parser.add_argument("--batch-delay", type=float, default=0.0)
    parser.add_argument("--heartbeat-burst", type=int, default=1)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.heartbeat_burst <= 100:
        parser.error("heartbeat burst must be 1..100")
    global HEARTBEAT_BURST
    HEARTBEAT_BURST = args.heartbeat_burst
    result = run(args.matrix_dir, args.experiment_id, stop_after=args.stop_after,
                 fail_after=args.fail_after, batch_delay=args.batch_delay)
    write_new_json(args.result, result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
