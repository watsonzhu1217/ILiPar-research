"""Identity-checked loading before strict state restore; reuse Round18 atomic save."""

from pathlib import Path

import torch

from pipeline.checkpoint import save_checkpoint as atomic_save_checkpoint

IDENTITY_KEYS = ("model_name", "model_source_sha256", "experiment_id", "git_commit",
                 "temporal_order_mode", "class_order", "class_to_index", "dataset_run_id",
                 "protocol_version", "protocol_sha256", "manifest_sha256", "transform_config", "seed")


def verify_identity(saved, expected):
    if not isinstance(saved, dict) or "model_state_dict" not in saved:
        raise ValueError("Invalid checkpoint record")
    for key in IDENTITY_KEYS:
        if key not in saved or key not in expected or saved[key] != expected[key]:
            raise ValueError(f"Checkpoint identity mismatch: {key}")


def load_checked(path, model, expected):
    saved = torch.load(Path(path), map_location="cpu", weights_only=True)
    verify_identity(saved, expected)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return saved


def save_checked(path, model, metadata, expected):
    verify_identity({"model_state_dict": model.state_dict(), **metadata}, expected)
    return atomic_save_checkpoint(path, model, metadata)
