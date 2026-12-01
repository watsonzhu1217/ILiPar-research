"""Torch-free identity, authorization, matrix and atomic file primitives."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUND = ROOT / "24_formal_training_engine"
POLICY_PATH = ROUND / "configs/engine_policy.json"
SYNTHETIC_OUTPUTS = ROUND / "outputs"  # Archived synthetic tests remain here.
OUTPUTS = ROOT / "training_runs"  # Formal matrices only.
RELEASE_IDENTITY = ROUND / "configs/release_candidate_identity.json"
MAIN_REGISTRY = ROOT / "18_independent_training_pipeline/configs/model_registry.json"
ABLATION_REGISTRY = ROOT / "22_core_ablation/configs/ablation_registry.json"
BRANCH = "research/22-paper-claim-experiment-matrix"


def reviewed_branches():
    candidate = read_json(RELEASE_IDENTITY)
    expected = [BRANCH, "release/formal-training-v1", "main"]
    if (candidate.get("status") != "UNAUTHORIZED_RELEASE_CANDIDATE"
            or candidate.get("training_authorized") is not False
            or candidate.get("allowed_branches") != expected
            or candidate.get("commit_binding") != "external_authorization_full_sha"):
        raise PermissionError("Release identity candidate drift")
    return tuple(expected)
MODELS = ("DWPar", "STPar", "IDWPar_100", "IDWPar_075", "IDWPar_050",
          "ISTPar_100", "ISTPar_075", "ISTPar_050", "CANet", "EfficientNetB0",
          "MobileNetV3Small", "IDWPar_100_SB", "ISTPar_100_LSTM")
STATES = ("PLANNED", "RUNNING", "PAUSE_REQUESTED", "PAUSED", "INTERRUPTED", "FAILED", "COMPLETE")


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


_IO_RETRIES = {"read": 0, "replace": 0, "cleanup": 0}
_WINDOWS_TRANSIENT_ERRORS = {5, 32, 33}  # access denied, sharing violation, lock violation


def _windows_io(operation, kind):
    """Retry only transient Windows sharing errors; preserve all other failures."""
    for attempt in range(9):
        try:
            return operation()
        except OSError as error:
            if os.name != "nt" or getattr(error, "winerror", None) not in _WINDOWS_TRANSIENT_ERRORS or attempt == 8:
                raise
            _IO_RETRIES[kind] += 1
            time.sleep(min(0.002 * (2 ** attempt), 0.05))


def io_retry_stats():
    """Per-process diagnostic counters; never part of checkpoint identity."""
    return dict(_IO_RETRIES)


def read_json(path):
    path = Path(path)
    return json.loads(_windows_io(lambda: path.read_text(encoding="utf-8"), "read"))


def write_new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return {"path": path.name, "sha256": sha(path), "bytes": path.stat().st_size}


def replace_json(path, value):
    """Same-directory temporary file and atomic replace for mutable state only."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, pending = tempfile.mkstemp(prefix=".pending-r24-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        _windows_io(lambda: os.replace(pending, path), "replace")
    finally:
        if os.path.exists(pending):
            _windows_io(lambda: os.unlink(pending), "cleanup")


def policy():
    cfg = read_json(POLICY_PATH)
    if (cfg.get("stage") != "A_CPU_SYNTHETIC_ONLY" or cfg.get("training_authorized") is not False
            or cfg.get("checkpoint_format") != "ILiPar-R24-1" or cfg.get("retain_last") != 2
            or cfg.get("candidate_seeds") != [20261128, 20261129, 20261130]):
        raise PermissionError("Round 24 policy drift")
    proposal_path = ROOT / cfg["proposal_path"]
    if sha(proposal_path) != cfg["proposal_sha256"]:
        raise ValueError("Training proposal SHA drift")
    proposal = read_json(proposal_path)
    if proposal.get("status") != "PROPOSAL_ONLY" or proposal.get("training_authorized") is not False:
        raise PermissionError("Historical proposal must stay unauthorized")
    if proposal["seed_set"] != cfg["candidate_seeds"] or proposal["model_names"] != list(MODELS[:11]):
        raise ValueError("Proposed matrix changed")
    return cfg, proposal


def matrix():
    cfg, proposal = policy()
    main = read_json(MAIN_REGISTRY)["models"]
    ablations = read_json(ABLATION_REGISTRY)
    if tuple(main) != MODELS[:11] or ablations["status"] != "SYNTHETIC_PREFLIGHT_ONLY" or ablations["training_authorized"]:
        raise ValueError("Model registry/order or ablation status drift")
    for rel, expected in ablations["guarded_files"].items():
        if sha(ROOT / rel) != expected:
            raise ValueError(f"Ablation SHA drift: {rel}")
    tasks = []
    for model in MODELS:
        for seed in cfg["candidate_seeds"]:
            source = main[model]["source"] if model in main else "22_core_ablation/models/ablation_models.py"
            source_sha = main[model]["source_sha256"] if model in main else sha(ROOT / source)
            if sha(ROOT / source) != source_sha:
                raise ValueError(f"Model source SHA drift: {model}")
            tasks.append({"experiment_id": f"{model}-{seed}", "model": model, "seed": seed,
                          "source": source, "source_sha256": source_sha,
                          "data_order_seed": seed,
                          "treatment_model": ("IDWPar_100" if model == "IDWPar_100_SB" else
                                              "ISTPar_100" if model == "ISTPar_100_LSTM" else None),
                          "training_config_sha256": cfg["proposal_sha256"]})
    if len(tasks) != 39 or len({item["experiment_id"] for item in tasks}) != 39:
        raise ValueError("Expected exactly 39 distinct model-seed tasks")
    return tasks


def git_identity(*, require_clean=True):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    branch, head = git("branch", "--show-current"), git("rev-parse", "HEAD")
    status = git("status", "--porcelain=v1", "--untracked-files=all")
    if branch not in reviewed_branches() or not re.fullmatch(r"[0-9a-f]{40}", head) or (require_clean and status):
        raise RuntimeError("Branch, full commit or clean worktree gate failed")
    return {"branch": branch, "commit": head, "clean": not bool(status)}


def authorization_gate(path, confirmation, *, code=None):
    """Fail closed before import of Torch, data reader or official optimizer."""
    if not confirmation:
        raise PermissionError("Explicit --confirm-formal-training required")
    cfg, proposal = policy()
    del proposal
    code = code or git_identity(require_clean=True)
    if not code["clean"] or code["branch"] not in reviewed_branches():
        raise PermissionError("Authorized code must be a clean reviewed commit")
    if path is None or not Path(path).is_file():
        raise PermissionError("No separate user authorization record exists")
    record = read_json(path)
    required = {"scope": cfg["authorization_scope"], "status": "APPROVED",
                "training_authorized": True, "training_config_sha256": cfg["proposal_sha256"],
                "code_commit": code["commit"], "branch": code["branch"]}
    if any(record.get(key) != value for key, value in required.items()) or not record.get("authorized_by"):
        raise PermissionError("Authorization scope, proposal SHA or code SHA mismatch")
    authorization = Path(path).resolve()
    if authorization.is_relative_to(ROOT.resolve()):
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(authorization.relative_to(ROOT))],
                                 cwd=ROOT, capture_output=True).returncode == 0
        ignored_auth = subprocess.run(["git", "check-ignore", "-q", str(authorization)],
                                      cwd=ROOT).returncode == 0
        if tracked or not ignored_auth:
            raise PermissionError("Authorization record must be untracked and Git ignored")
    tag = record.get("release_tag")
    if tag is not None:
        if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9._/-]+", tag):
            raise PermissionError("Unsafe release tag")
        tagged = subprocess.run(["git", "rev-parse", f"refs/tags/{tag}^{{commit}}"], cwd=ROOT,
                                capture_output=True, text=True)
        if tagged.returncode != 0 or tagged.stdout.strip() != code["commit"]:
            raise PermissionError("Release tag does not point to authorized commit")
    ignored = subprocess.run(["git", "check-ignore", "-q", str(OUTPUTS / "probe")], cwd=ROOT).returncode == 0
    if not ignored:
        raise PermissionError("Formal outputs are not Git ignored")
    return record


def disk_budget(tasks=None):
    """Conservative estimate: two Adam Last copies and one weight-only Best per task."""
    tasks = tasks or matrix()
    main = read_json(MAIN_REGISTRY)["models"]
    ablations = read_json(ABLATION_REGISTRY)["ablations"]
    parameters = {name: spec["parameters"] for name, spec in main.items()}
    parameters["IDWPar_100_SB"] = ablations["C2"]["control_parameter_count_expected"]
    parameters["ISTPar_100_LSTM"] = ablations["C4"]["control_parameter_count_expected"]
    # Adam Last: model, first and second moment, plus metadata; 16 bytes/parameter.
    # Best: model only, 5 bytes/parameter. Multiply by two for filesystem overhead.
    estimated = sum((2 * 16 + 5) * parameters[item["model"]] for item in tasks) * 2
    minimum = max(policy()[0]["minimum_free_bytes"], estimated)
    existing = OUTPUTS if OUTPUTS.exists() else ROOT
    free = shutil.disk_usage(existing).free
    return {"estimated_matrix_bytes_with_2x_margin": estimated,
            "required_free_bytes": minimum, "available_bytes": free,
            "volume_path": str(existing.resolve()), "sufficient": free >= minimum}


class ProcessLock:
    """Nonblocking OS process lock; a dead process releases it automatically."""
    def __init__(self, path):
        self.path = Path(path)
        self.stream = None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        try:
            self.stream.seek(0)
            if self.stream.read(1) != b"1":
                self.stream.seek(0)
                self.stream.write(b"1")
                self.stream.flush()
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError):
            self.stream.close()
            self.stream = None
            raise RuntimeError(f"Already locked: {self.path}") from None
        return self

    def release(self):
        if self.stream is not None:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()
            self.stream = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *_):
        self.release()


def lock_available(path):
    try:
        with ProcessLock(path):
            return True
    except RuntimeError:
        return False
