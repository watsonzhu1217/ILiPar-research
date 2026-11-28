"""No-overwrite, SHA-checked epoch checkpoint records for Round 20.

The caller must use a unique path per completed epoch. Loading validates the
record and identity before the caller restores model/optimizer/scheduler state.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import torch


FORMAT_VERSION = 1
IDENTITY_KEYS = (
    "model_name", "model_source_sha256", "experiment_id", "git_commit",
    "temporal_order_mode", "class_order", "class_to_index",
    "dataset_run_id", "protocol_version", "protocol_sha256",
    "manifest_sha256", "transform_config", "seed",
    "training_config_sha256",
)
REQUIRED_KEYS = (
    "checkpoint_format_version", "checkpoint_kind", "identity", "model_state_dict",
    "optimizer_state_dict", "scheduler_state_dict", "epoch", "best_metric",
    "best_epoch", "early_stopping", "rng_state", "training_config",
)


def config_digest(config: dict[str, Any]) -> str:
    """Canonical digest of the complete, JSON-compatible training config."""
    if not isinstance(config, dict):
        raise ValueError("Training config must be a dictionary")
    try:
        encoded = json.dumps(config, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Training config must be finite and JSON-compatible") from exc
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_payload(payload: dict[str, Any]) -> None:
    if not isinstance(payload, dict) or any(key not in payload for key in REQUIRED_KEYS):
        raise ValueError("Incomplete checkpoint record")
    if type(payload["checkpoint_format_version"]) is not int or payload["checkpoint_format_version"] != FORMAT_VERSION:
        raise ValueError("Unsupported checkpoint format version")
    if payload["checkpoint_kind"] not in ("best", "last"):
        raise ValueError("Checkpoint kind must be best or last")
    identity = payload["identity"]
    if not isinstance(identity, dict) or any(key not in identity for key in IDENTITY_KEYS):
        raise ValueError("Incomplete checkpoint identity")
    if identity["training_config_sha256"] != config_digest(payload["training_config"]):
        raise ValueError("Checkpoint training config digest mismatch")
    if (not isinstance(payload["model_state_dict"], dict)
            or not payload["model_state_dict"]):
        raise ValueError("Model state must be a nonempty dictionary")
    optimizer_state = payload["optimizer_state_dict"]
    if (not isinstance(optimizer_state, dict)
            or "state" not in optimizer_state or "param_groups" not in optimizer_state
            or not isinstance(optimizer_state["param_groups"], list)):
        raise ValueError("Optimizer state is incomplete")
    if payload["scheduler_state_dict"] is not None and not isinstance(payload["scheduler_state_dict"], dict):
        raise ValueError("Scheduler state must be a dictionary or None")
    epoch = payload["epoch"]
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Only completed positive epochs may be checkpointed")
    best_epoch = payload["best_epoch"]
    if best_epoch is not None and (type(best_epoch) is not int or not 1 <= best_epoch <= epoch):
        raise ValueError("Best epoch is invalid")
    best_metric = payload["best_metric"]
    if best_metric is not None and (type(best_metric) not in (int, float)
                                    or not math.isfinite(best_metric) or not 0 <= best_metric <= 1):
        raise ValueError("Best metric is invalid")
    if (best_metric is None) != (best_epoch is None):
        raise ValueError("Best metric and epoch must both be present or absent")
    if payload["checkpoint_kind"] == "best" and best_epoch != epoch:
        raise ValueError("Best checkpoint must be from its best epoch")
    if not isinstance(payload["early_stopping"], dict) or not isinstance(payload["rng_state"], dict):
        raise ValueError("Stopping and random states must be dictionaries")


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Atomically publish one immutable checkpoint; never overwrite an old one."""
    validate_payload(payload)
    destination = Path(path)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, pending = tempfile.mkstemp(prefix=".pending-r20-", suffix=".pth",
                                   dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        # Hard-link creation is exclusive even if another process races us.
        os.link(pending, destination)
    finally:
        if os.path.exists(pending):
            os.unlink(pending)
    return {"path": str(destination), "bytes": destination.stat().st_size,
            "sha256": file_sha256(destination)}


def load_checkpoint(path: str | Path, expected_identity: dict[str, Any],
                    expected_sha256: str) -> dict[str, Any]:
    """Verify bytes and every identity field before returning safe-loadable state."""
    if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
            or any(c not in "0123456789abcdef" for c in expected_sha256.lower())):
        raise ValueError("Expected checkpoint SHA-256 is required")
    source = Path(path)
    if file_sha256(source) != expected_sha256.lower():
        raise ValueError("Checkpoint SHA-256 mismatch")
    saved = torch.load(source, map_location="cpu", weights_only=True)
    validate_payload(saved)
    if not isinstance(expected_identity, dict) or any(k not in expected_identity for k in IDENTITY_KEYS):
        raise ValueError("Expected checkpoint identity is incomplete")
    for key in IDENTITY_KEYS:
        if saved["identity"][key] != expected_identity[key]:
            raise ValueError(f"Checkpoint identity mismatch: {key}")
    return saved
