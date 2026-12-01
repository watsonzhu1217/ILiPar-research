"""Round 20 proposal and synthetic-only authorization gates."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

from .metrics import CLASS_ORDER

ROOT = Path(__file__).resolve().parents[2]
ROUND = ROOT / "20_training_protocol_hardening"
BRANCH = "audit/20-training-protocol-hardening"
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_ORDER)}
DATASET_RUN_ID = "ilipar-bc-v1-full-20261127-223453"
PROTOCOL_VERSION = "ILiPar-B-C-v1.0"
PROTOCOL_SHA256 = "c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6"
MANIFEST_SHA256 = "2bbbe75dc762093cc3810dd0455f30adb98fd9ccedc01317270d11a7ee3a842d"


def _positive_int(value, name, *, zero_ok=False):
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if zero_ok else 1):
        raise ValueError(f"{name} must be an integer in range")


def _finite_number(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f"{name} must be finite and in range")


def validate_proposal(config: dict) -> None:
    """Verify that the archived research proposal cannot authorize training."""
    if not isinstance(config, dict):
        raise ValueError("Proposal must be a dictionary")
    if config.get("status") != "PROPOSAL_ONLY" or config.get("training_authorized") is not False:
        raise PermissionError("Round 20 configs must be proposal-only and unauthorized")
    frozen = {"dataset_run_id": DATASET_RUN_ID, "protocol_version": PROTOCOL_VERSION,
              "protocol_sha256": PROTOCOL_SHA256, "manifest_sha256": MANIFEST_SHA256,
              "class_order": list(CLASS_ORDER), "transform": "ToTensor"}
    for key, expected in frozen.items():
        if config.get(key) != expected:
            raise ValueError(f"Frozen proposal field mismatch: {key}")
    if config.get("selection_metric") != "val_macro_f1":
        raise ValueError("Validation macro-F1 must be the selection metric")
    if (config.get("class_to_index") != CLASS_TO_INDEX
            or config.get("dataset_images") != 509835
            or config.get("input_shape_chw") != [3, 9, 9]
            or config.get("output_classes") != 5
            or config.get("test_pixel_access") is not False):
        raise ValueError("Frozen label, shape, count or Test protection mismatch")
    if any(config.get(key) is not None for key in
           ("model_name", "git_commit", "experiment_id", "checkpoint_dir", "log_dir")):
        raise PermissionError("Proposal may not contain a runnable experiment identity")
    if config.get("initialization_strategy") != "pytorch_default" or config.get("precision") != "fp32":
        raise ValueError("Unsupported main initialization or precision proposal")
    if config.get("temporal_order_mode") != "correct":
        raise ValueError("Main temporal proposal must use correct ordering")
    if config.get("loss") != {"name": "CrossEntropyLoss", "class_weights": None,
                              "reduction": "mean"}:
        raise ValueError("Main proposal must use unweighted cross entropy")
    optimizer = config.get("optimizer")
    if not isinstance(optimizer, dict) or optimizer.get("name") != "Adam":
        raise ValueError("Main proposal requires Adam")
    _finite_number(optimizer.get("learning_rate"), "learning_rate", positive=True)
    _finite_number(optimizer.get("weight_decay"), "weight_decay")
    _positive_int(config.get("batch_size"), "batch_size")
    _positive_int(config.get("max_epochs"), "max_epochs")
    if config.get("scheduler") != {"name": "none"}:
        raise ValueError("Undeclared main scheduler")
    early = config.get("early_stopping")
    if (not isinstance(early, dict) or early.get("monitor") != "val_macro_f1"
            or early.get("mode") != "max"):
        raise ValueError("Early-stopping monitor mismatch")
    _positive_int(early.get("patience"), "early_stopping.patience")
    _finite_number(early.get("min_delta"), "early_stopping.min_delta")
    seeds = config.get("seed_set")
    if not isinstance(seeds, list) or len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("At least three unique proposed seeds required")
    for seed in seeds:
        _positive_int(seed, "seed", zero_ok=True)


def validate_synthetic_config(config: dict) -> None:
    """A strict tiny-model config; never accepts the formal dataset or an official model."""
    if (config.get("status") != "PROPOSAL_ONLY" or config.get("training_authorized") is not False
            or config.get("synthetic_only") is not True):
        raise PermissionError("Synthetic-only test requires explicit unauthorized proposal config")
    if config.get("model_name") != "SyntheticTinyNet" or config.get("dataset_run_id") != "SYNTHETIC":
        raise PermissionError("Official models and datasets are forbidden in synthetic integration")
    if (config.get("class_order") != list(CLASS_ORDER)
            or config.get("class_to_index") != CLASS_TO_INDEX
            or config.get("selection_metric") != "val_macro_f1"):
        raise ValueError("Class/selection contract mismatch")
    if config.get("device") != "cpu" or config.get("precision") != "fp32":
        raise ValueError("Synthetic integration is strict FP32 CPU only")
    for name in ("batch_size", "max_epochs", "seed"):
        _positive_int(config.get(name), name, zero_ok=name == "seed")
    _positive_int(config.get("num_workers"), "num_workers", zero_ok=True)
    if config["num_workers"] != 0 or config.get("pin_memory") is not False:
        raise ValueError("Synthetic integration uses single-process unpinned data")
    optimizer = config.get("optimizer")
    if not isinstance(optimizer, dict) or optimizer.get("name") != "Adam":
        raise ValueError("Only Adam is implemented")
    _finite_number(optimizer.get("learning_rate"), "learning_rate", positive=True)
    _finite_number(optimizer.get("weight_decay"), "weight_decay")
    scheduler = config.get("scheduler")
    if not isinstance(scheduler, dict) or scheduler.get("name") not in ("none", "ReduceLROnPlateau"):
        raise ValueError("Unsupported scheduler")
    early = config.get("early_stopping")
    if not isinstance(early, dict):
        raise ValueError("Early-stopping settings required")
    _positive_int(early.get("patience"), "early_stopping.patience")
    _finite_number(early.get("min_delta"), "early_stopping.min_delta")
    if not isinstance(config.get("experiment_id"), str) or not re.fullmatch(r"[A-Za-z0-9_-]+", config["experiment_id"]):
        raise ValueError("Unsafe experiment_id")
    if not isinstance(config.get("git_commit"), str) or not re.fullmatch(r"[0-9a-f]{40}", config["git_commit"]):
        raise ValueError("Full code SHA required")
    if config.get("test_loader") is not None or config.get("resume_from_test") is not None:
        raise PermissionError("Test split is inaccessible in Round 20")


def git_guard(expected_sha: str) -> dict:
    if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", expected_sha):
        raise ValueError("Full source SHA required")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    branch, head = git("branch", "--show-current"), git("rev-parse", "HEAD")
    status = git("status", "--porcelain=v1", "--untracked-files=all")
    ignored = subprocess.run(["git", "check-ignore", "-q", "20_training_protocol_hardening/outputs/probe"],
                             cwd=ROOT, check=False).returncode == 0
    if branch != BRANCH or head != expected_sha or status or not ignored:
        raise RuntimeError("Git source identity, cleanliness or ignored-output gate failed")
    return {"branch": branch, "head": head, "status": "clean", "outputs_ignored": True}
