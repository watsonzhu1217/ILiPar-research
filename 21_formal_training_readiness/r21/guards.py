"""Fail-closed identity and authorization gates for Round 21."""
from __future__ import annotations
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BRANCH = "audit/21-formal-training-readiness"
PROTOCOL = "c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6"
MANIFEST = "2bbbe75dc762093cc3810dd0455f30adb98fd9ccedc01317270d11a7ee3a842d"
RUN_ID = "ilipar-bc-v1-full-20261127-223453"
REGISTRY = ROOT / "18_independent_training_pipeline/configs/model_registry.json"
DATASET = ROOT / "data/15_full_build_integrity_gate/outputs" / RUN_ID
OUTPUTS = ROOT / "21_formal_training_readiness/outputs"

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def git_guard(expected):
    if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{40}", expected):
        raise ValueError("Full source commit required")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    if git("branch", "--show-current") != BRANCH or git("rev-parse", "HEAD") != expected:
        raise RuntimeError("Branch or source commit mismatch")
    if git("status", "--porcelain=v1", "--untracked-files=all"):
        raise RuntimeError("Worktree must be clean before runtime probes")
    return expected

def verify_identity(config):
    if not isinstance(config, dict) or config.get("training_authorized") is not False:
        raise PermissionError("Only unauthorized preflight configs are accepted")
    required = ("git_commit", "model_name", "model_source_sha256", "temporal_order_mode",
                "seed", "training_parameters", "protocol_sha256", "manifest_sha256")
    if any(key not in config for key in required):
        raise ValueError("Incomplete experiment identity")
    if config["protocol_sha256"] != PROTOCOL or config["manifest_sha256"] != MANIFEST:
        raise ValueError("Frozen data SHA mismatch")
    if config.get("test_pixel_access") is not False or config.get("split") == "test":
        raise PermissionError("Test pixels forbidden")
    if config.get("git_commit") != subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip():
        raise ValueError("Git SHA mismatch")
    models = json.loads(REGISTRY.read_text(encoding="utf-8"))["models"]
    name = config["model_name"]
    if name not in models:
        raise ValueError("Unregistered model")
    spec = models[name]
    mode = "correct" if spec["temporal_modes"] else None
    if config["temporal_order_mode"] != mode:
        raise ValueError("Temporal mode mismatch")
    if config["model_source_sha256"] != spec["source_sha256"] or sha(ROOT / spec["source"]) != spec["source_sha256"]:
        raise ValueError("Model source SHA mismatch")
    if not isinstance(config["training_parameters"], dict) or not isinstance(config["seed"], int):
        raise ValueError("Training identity incomplete")
    return spec

def assert_new_output(path):
    path = Path(path).resolve()
    if not path.is_relative_to(OUTPUTS.resolve()) or path.exists():
        raise FileExistsError("Output must be a new ignored Round 21 path")

def formal_training_gate(config, *, authorization_record=None, cli_confirmation=False, output_dir=None):
    """Round 21 cannot authorize formal training, even with a forged True flag."""
    if config.get("training_authorized") is not False:
        raise PermissionError("No Round 21 formal training authorization exists")
    verify_identity(config)
    if output_dir is not None:
        assert_new_output(output_dir)
    if not authorization_record or not cli_confirmation:
        raise PermissionError("Independent authorization record and CLI confirmation required")
    raise PermissionError("Formal training entry is deliberately unavailable in Round 21")
