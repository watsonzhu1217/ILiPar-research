"""Atomic checkpoint records. Round18 tests only use TemporaryDirectory."""

import hashlib
import os
import tempfile
from pathlib import Path

import torch

from .constants import (CLASS_ORDER, CLASS_TO_INDEX, DATASET_RUN_ID, MANIFEST_SHA256,
                        PROTOCOL_SHA256, PROTOCOL_VERSION)

REQUIRED = ("model_name", "class_to_index", "class_order", "dataset_run_id",
            "protocol_version", "protocol_sha256", "manifest_sha256", "transform_config",
            "temporal_order_mode", "seed", "best_epoch", "best_val_macro_f1",
            "training_config", "environment", "git_commit", "model_source_sha256")


def validate_metadata(meta):
    if any(key not in meta for key in REQUIRED):
        raise ValueError(f"Missing checkpoint metadata: {set(REQUIRED) - set(meta)}")
    if (meta["class_order"] != list(CLASS_ORDER)
            or meta["class_to_index"] != CLASS_TO_INDEX
            or meta["dataset_run_id"] != DATASET_RUN_ID):
        raise ValueError("Checkpoint class order or dataset identity mismatch")
    if meta["protocol_version"] != PROTOCOL_VERSION or meta["protocol_sha256"] != PROTOCOL_SHA256:
        raise ValueError("Checkpoint protocol identity mismatch")
    if meta["manifest_sha256"] != MANIFEST_SHA256:
        raise ValueError("Checkpoint manifest identity mismatch")


def save_checkpoint(path, model, meta):
    path = Path(path)
    validate_metadata(meta)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", suffix=".pth", dir=path.parent)
    os.close(fd)
    try:
        torch.save({"model_state_dict": model.state_dict(), **meta}, temporary)
        # os.link creates the final name only if it is absent; keep any old checkpoint safe.
        os.link(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}


def load_checkpoint(path, model, *, expected_model_name=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    validate_metadata(saved)
    if expected_model_name is not None and saved["model_name"] != expected_model_name:
        raise ValueError("Checkpoint model identity mismatch")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return saved
