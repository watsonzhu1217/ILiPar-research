"""Round19 smoke configuration, Git cleanliness and output-path protection."""

import math
import re
import subprocess
from pathlib import Path

from pipeline.constants import (CLASS_ORDER, CLASS_TO_INDEX, DATASET_RUN_ID,
                                MANIFEST_SHA256, PROTOCOL_SHA256, PROTOCOL_VERSION, ROOT)
from pipeline.model_factory import registry

ROUND = ROOT / "19_training_chain_validation"
BRANCH = "audit/19-training-chain-validation"


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def git_guard(expected_sha, *, branch=BRANCH):
    if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", expected_sha):
        raise ValueError("Full lowercase Git SHA required")
    actual_branch = _git("branch", "--show-current")
    actual_sha = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain=v1", "--untracked-files=all")
    if actual_branch != branch or actual_sha != expected_sha or status:
        raise RuntimeError(f"Git identity/cleanliness mismatch: branch={actual_branch}, head={actual_sha}, status={status!r}")
    ignored = subprocess.run(["git", "check-ignore", "-q", "19_training_chain_validation/outputs/probe.json"],
                             cwd=ROOT, check=False)
    if ignored.returncode != 0:
        raise RuntimeError("Round19 outputs directory is not Git-ignored")
    return {"branch": actual_branch, "head": actual_sha, "status": "clean", "outputs_ignored": True}


def _positive_int(value, name, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'} integer")


def _real(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite real")
    if (positive and value <= 0) or (not positive and value < 0):
        raise ValueError(f"{name} out of range")


def validate_config(config, *, execute_gradient_smoke=False, check_paths=True):
    if not execute_gradient_smoke or config.get("gradient_smoke_authorized") is not True:
        raise PermissionError("Smoke requires both CLI flag and gradient_smoke_authorized=true")
    if config.get("training_authorized") is not False:
        raise PermissionError("Formal training authorization must remain false")
    if config.get("dataset_run_id") != DATASET_RUN_ID or config.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Frozen data/version mismatch")
    if config.get("protocol_sha256") != PROTOCOL_SHA256 or config.get("manifest_sha256") != MANIFEST_SHA256:
        raise ValueError("Frozen SHA mismatch")
    if config.get("class_to_index") != CLASS_TO_INDEX or config.get("class_order") != list(CLASS_ORDER):
        raise ValueError("Class mapping mismatch")
    if config.get("transform") != "ToTensor" or config.get("image_shape_chw") != [3, 9, 9]:
        raise ValueError("Input transform mismatch")
    name = config.get("model_name")
    if not isinstance(name, str) or name not in registry():
        raise ValueError("Unknown model_name")
    modes = registry()[name]["temporal_modes"]
    if config.get("temporal_order_mode") != ("correct" if modes else None):
        raise ValueError("Temporal mode must be correct for temporal models and null otherwise")
    _positive_int(config.get("batch_size"), "batch_size")
    _positive_int(config.get("max_epochs"), "max_epochs")
    _positive_int(config.get("num_workers"), "num_workers", allow_zero=True)
    _positive_int(config.get("seed"), "seed", allow_zero=True)
    _real(config.get("learning_rate"), "learning_rate", positive=True)
    _real(config.get("weight_decay"), "weight_decay")
    if config.get("optimizer") != "Adam" or config.get("pin_memory") not in (True, False):
        raise ValueError("Unsupported optimizer/pin_memory")
    if not isinstance(config.get("pin_memory"), bool):
        raise ValueError("pin_memory must be bool")
    if config.get("device") != "cuda:0":
        raise ValueError("Round19 smoke requires cuda:0; no CPU fallback")
    if config.get("scheduler") is not None or config.get("resume_checkpoint") is not None:
        raise ValueError("Scheduler/resume are not implemented")
    if config.get("initialization_strategy") != "pytorch_default":
        raise ValueError("Default model initialization required")
    if not isinstance(config.get("experiment_id"), str) or not re.fullmatch(r"[A-Za-z0-9_-]+", config["experiment_id"]):
        raise ValueError("Unsafe experiment_id")
    if not isinstance(config.get("git_commit"), str) or not re.fullmatch(r"[0-9a-f]{40}", config["git_commit"]):
        raise ValueError("Full git_commit required")
    paths = {}
    for field in ("checkpoint_dir", "log_dir"):
        value = config.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{field} must be a path")
        path = (ROOT / value).resolve()
        if not path.is_relative_to((ROUND / "outputs").resolve()):
            raise ValueError(f"{field} must be inside ignored Round19 outputs")
        if check_paths and path.exists():
            raise FileExistsError(f"Refusing existing {field}: {path}")
        paths[field] = path
    if (paths["checkpoint_dir"] == paths["log_dir"]
            or paths["checkpoint_dir"] in paths["log_dir"].parents
            or paths["log_dir"] in paths["checkpoint_dir"].parents):
        raise ValueError("Checkpoint/log directories overlap")
    return {"model_name": name, "paths": {k: str(v) for k, v in paths.items()}}
