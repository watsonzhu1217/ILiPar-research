"""Round 24 immutable checkpoints and committed epoch transaction chain."""
from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

import torch

from .common import digest, read_json, replace_json, sha, utc, write_new_json

FORMAT = "ILiPar-R24-1"  # Deliberately independent of Round 20 FORMAT_VERSION.


def _plain_metadata(value):
    """Reject TorchVersion and other custom objects before torch.save."""
    if value is None or type(value) in (str, int, float, bool):
        return
    if type(value) in (list, tuple):
        for item in value:
            _plain_metadata(item)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("Non-string metadata key")
            _plain_metadata(item)
        return
    raise ValueError(f"Unsupported weights-only metadata type: {type(value).__name__}")


def _identity(saved, expected):
    if not isinstance(expected, dict) or not expected or saved != expected:
        raise ValueError("Checkpoint experiment identity mismatch")


def _validate_payload(payload, identity, kind):
    if not isinstance(payload, dict) or payload.get("format") != FORMAT or payload.get("kind") != kind:
        raise ValueError("Checkpoint kind/format mismatch")
    _identity(payload.get("identity"), identity)
    for key in ("identity", "training_config", "environment"):
        _plain_metadata(payload.get(key))
    if payload.get("training_config_sha256") != digest(payload.get("training_config")):
        raise ValueError("Checkpoint training config SHA mismatch")
    if not isinstance(payload.get("environment"), dict) or not isinstance(payload.get("model_state_dict"), dict):
        raise ValueError("Missing model or environment state")
    if type(payload.get("completed_epoch")) is not int or payload["completed_epoch"] < 1:
        raise ValueError("Invalid completed epoch")
    if kind == "last":
        required = ("optimizer_state_dict", "scheduler_state_dict", "early_stopping", "rng_state",
                    "best_epoch", "best_metric")
        if any(key not in payload for key in required):
            raise ValueError("Incomplete Last checkpoint")
        rng = payload["rng_state"]
        if not isinstance(rng, dict) or any(key not in rng for key in
                                            ("python", "numpy", "torch_cpu", "torch_cuda", "dataloader_generator")):
            raise ValueError("Incomplete RNG snapshot")
        if not isinstance(payload["optimizer_state_dict"], dict) or not isinstance(payload["early_stopping"], dict):
            raise ValueError("Incomplete optimizer or stopping state")
    elif kind == "best":
        if "optimizer_state_dict" in payload or "rng_state" in payload:
            raise ValueError("Best may not carry optimizer or RNG state")
        if payload.get("best_epoch") != payload["completed_epoch"]:
            raise ValueError("Best epoch mismatch")
    else:
        raise ValueError(kind)


def save_checkpoint(path, payload, identity, kind):
    """Write temp, fsync, then exclusively publish an immutable checkpoint."""
    _validate_payload(payload, identity, kind)
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, pending = tempfile.mkstemp(prefix=".pending-r24-", suffix=".pt", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(pending, path)  # Fails if the immutable destination already exists.
    finally:
        if os.path.exists(pending):
            os.unlink(pending)
    return {"path": path.name, "sha256": sha(path), "bytes": path.stat().st_size}


def load_checkpoint(path, expected_sha, identity, kind):
    if not isinstance(expected_sha, str) or len(expected_sha) != 64 or sha(path) != expected_sha:
        raise ValueError("Checkpoint SHA mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _validate_payload(payload, identity, kind)
    return payload


def prepare_run(directory, identity, training_config, environment):
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    pending = directory.with_name(f".pending-{directory.name}-{uuid.uuid4().hex[:12]}")
    pending.mkdir(exist_ok=False)
    (pending / "checkpoints").mkdir()
    state = {"status": "PLANNED", "identity": identity,
             "training_config_sha256": digest(training_config), "completed_epoch": 0,
             "best_epoch": None, "best_metric": None, "bad_epochs": 0,
             "last_refs": [], "best_ref": None, "head_commit": None,
             "updated_utc": utc()}
    write_new_json(pending / "run_meta.json", {"identity": identity,
                   "training_config": training_config, "training_config_sha256": digest(training_config),
                   "environment": environment, "checkpoint_format": FORMAT})
    write_new_json(pending / "run_state.json", state)
    with (pending / "INCOMPLETE").open("xb") as stream:
        stream.write(b"Incomplete until a verified COMPLETE marker exists.\n")
    os.rename(pending, directory)  # Atomic initial publication; orphan pending stays auditable.
    return state


def _checked_ref(directory, ref):
    if not isinstance(ref, dict) or set(ref) != {"path", "sha256", "bytes"}:
        raise ValueError("Invalid artifact reference")
    path = (Path(directory) / ref["path"]).resolve()
    if not path.is_relative_to(Path(directory).resolve()) or not path.is_file():
        raise ValueError("Artifact path invalid or missing")
    if path.stat().st_size != ref["bytes"] or sha(path) != ref["sha256"]:
        raise ValueError("Committed artifact SHA/size mismatch")
    return path


def _ref(directory, path):
    path = Path(path)
    return {"path": str(path.relative_to(directory)).replace("\\", "/"),
            "sha256": sha(path), "bytes": path.stat().st_size}


def verify_committed_state(directory, identity, training_config, *, verify_chain=True, expected_environment=None):
    """Only run_state points to committed epochs; orphan files are never resumed."""
    directory = Path(directory)
    state = read_json(directory / "run_state.json")
    _identity(state.get("identity"), identity)
    if state.get("training_config_sha256") != digest(training_config):
        raise ValueError("Run training config changed")
    meta = read_json(directory / "run_meta.json")
    if expected_environment is not None:
        from .environment import compare
        compare(meta.get("environment"), expected_environment)
    _identity(meta.get("identity"), identity)
    if meta.get("training_config_sha256") != digest(training_config) or meta.get("training_config") != training_config:
        raise ValueError("Run metadata/config changed")
    epoch = state.get("completed_epoch")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Invalid committed epoch")
    if epoch == 0:
        if state.get("head_commit") is not None or state.get("last_refs"):
            raise ValueError("Uncommitted epoch cannot own a Last checkpoint")
        return state, None
    head = state.get("head_commit")
    if head is None:
        raise ValueError("Committed epoch has no commit record")
    expected_epoch = epoch
    while head is not None:
        commit = read_json(_checked_ref(directory, head))
        _identity(commit.get("identity"), identity)
        if (commit.get("training_config_sha256") != digest(training_config)
                or commit.get("run_meta_sha256") != sha(directory / "run_meta.json")
                or commit.get("checkpoint_format") != FORMAT):
            raise ValueError("Epoch commit config/meta/format SHA mismatch")
        if commit.get("epoch") != expected_epoch:
            raise ValueError("Epoch commit chain broken")
        epoch_row = read_json(_checked_ref(directory, commit["epoch_record"]))
        if epoch_row.get("epoch") != expected_epoch or epoch_row.get("identity") != identity:
            raise ValueError("Epoch record mismatch")
        last = commit["last_checkpoint"]
        # Older Last payloads have been pruned; immutable commit/epoch records
        # retain their SHA while only the most recent two payloads are required.
        if expected_epoch >= epoch - 1:
            payload = load_checkpoint(_checked_ref(directory, last), last["sha256"], identity, "last")
            if expected_environment is not None:
                compare(payload.get("environment"), expected_environment)
            if payload["completed_epoch"] != expected_epoch or payload["training_config"] != training_config:
                raise ValueError("Last checkpoint epoch/config mismatch")
        if expected_epoch == epoch:
            if (state["last_refs"][-1] != last or state["best_epoch"] != payload["best_epoch"]
                    or state["best_metric"] != payload["best_metric"]):
                raise ValueError("State/Last mismatch")
            if state["best_ref"] is not None:
                best_ref = state["best_ref"]
                best = load_checkpoint(_checked_ref(directory, best_ref), best_ref["sha256"], identity, "best")
                if best["best_epoch"] != state["best_epoch"] or best["best_metric"] != state["best_metric"]:
                    raise ValueError("Best/state mismatch")
            latest = payload
        if not verify_chain:
            break
        head = commit.get("previous_commit")
        expected_epoch -= 1
        if expected_epoch == 0 and head is not None:
            raise ValueError("Extra commit before epoch 1")
    if verify_chain and expected_epoch != 0:
        raise ValueError("Incomplete epoch commit chain")
    return state, latest


def commit_epoch(directory, identity, training_config, state, last_payload, epoch_record,
                 *, best_payload=None, fail_after=None):
    """Last -> Best -> epoch JSON -> commit JSON -> atomic run_state -> prune."""
    directory = Path(directory)
    epoch = state["completed_epoch"] + 1
    if last_payload.get("completed_epoch") != epoch or epoch_record.get("epoch") != epoch:
        raise ValueError("Nonsequential epoch")
    _validate_payload(last_payload, identity, "last")
    if last_payload["training_config"] != training_config:
        raise ValueError("Training config changed before commit")
    score = float(epoch_record["val_macro_f1"])
    if not 0 <= score <= 1:
        raise ValueError("Invalid validation macro-F1")
    improved = state["best_metric"] is None or score > state["best_metric"]
    if improved != (best_payload is not None):
        raise ValueError("Best must update iff macro-F1 strictly improves")
    token = uuid.uuid4().hex[:12]
    stem = f"epoch-{epoch:04d}-{token}"
    last_path = directory / "checkpoints" / f"last-{stem}.pt"
    save_checkpoint(last_path, last_payload, identity, "last")
    last_ref = _ref(directory, last_path)
    if fail_after == "last":
        raise RuntimeError("Synthetic interruption after Last publish")
    best_ref = state["best_ref"]
    if improved:
        _validate_payload(best_payload, identity, "best")
        if best_payload["completed_epoch"] != epoch or best_payload["best_metric"] != score:
            raise ValueError("Best score/epoch mismatch")
        best_path = directory / "checkpoints" / f"best-{stem}.pt"
        save_checkpoint(best_path, best_payload, identity, "best")
        best_ref = _ref(directory, best_path)
    row_path = directory / f"{stem}.json"
    row = dict(epoch_record, identity=identity, last_checkpoint=last_ref, best_checkpoint=best_ref)
    write_new_json(row_path, row)
    row_ref = _ref(directory, row_path)
    if fail_after == "epoch_record":
        raise RuntimeError("Synthetic interruption after epoch JSON")
    commit_path = directory / f"{stem}.commit.json"
    commit = {"epoch": epoch, "identity": identity, "last_checkpoint": last_ref,
              "best_checkpoint": best_ref, "epoch_record": row_ref,
              "training_config_sha256": digest(training_config),
              "run_meta_sha256": sha(directory / "run_meta.json"),
              "checkpoint_format": FORMAT,
              "previous_commit": state["head_commit"], "committed_utc": utc()}
    write_new_json(commit_path, commit)
    commit_ref = _ref(directory, commit_path)
    if fail_after == "commit_record":
        raise RuntimeError("Synthetic interruption before state publication")
    refs = (state["last_refs"] + [last_ref])[-2:]
    new_state = dict(state, status="RUNNING", completed_epoch=epoch,
                     last_refs=refs, best_ref=best_ref, head_commit=commit_ref,
                     best_epoch=last_payload["best_epoch"], best_metric=last_payload["best_metric"],
                     bad_epochs=last_payload["early_stopping"]["bad_epochs"], updated_utc=utc())
    replace_json(directory / "run_state.json", new_state)
    # Deletion is after the transaction. A crash can leave extra old artifacts,
    # never a committed state pointing at a deleted artifact.
    for old in state["last_refs"]:
        if old not in refs:
            _checked_ref(directory, old).unlink()
    if improved and state["best_ref"] is not None and state["best_ref"] != best_ref:
        _checked_ref(directory, state["best_ref"]).unlink()
    return new_state


def set_status(directory, status):
    if status not in ("RUNNING", "PAUSE_REQUESTED", "PAUSED", "INTERRUPTED", "FAILED"):
        raise ValueError(status)
    path = Path(directory) / "run_state.json"
    state = read_json(path)
    if state["status"] == "COMPLETE":
        raise ValueError("Complete run cannot be restarted")
    state.update(status=status, updated_utc=utc())
    replace_json(path, state)
    return state


def mark_complete(directory, identity, training_config):
    directory = Path(directory)
    state, last = verify_committed_state(directory, identity, training_config)
    if last is None or state["status"] not in ("RUNNING", "PAUSED"):
        raise ValueError("No committed Last to complete")
    marker = {"status": "COMPLETE", "identity": identity,
              "completed_epoch": state["completed_epoch"], "best_epoch": state["best_epoch"],
              "best_metric": state["best_metric"], "head_commit": state["head_commit"],
              "completed_utc": utc()}
    write_new_json(directory / "COMPLETE.json", marker)
    state.update(status="COMPLETE", updated_utc=utc())
    replace_json(directory / "run_state.json", state)
    (directory / "INCOMPLETE").unlink()
    return marker


def reconcile_complete(directory, identity, training_config, *, expected_environment=None):
    """Finish only an already verified completion marker after a process crash."""
    directory = Path(directory)
    marker_path = directory / "COMPLETE.json"
    if not marker_path.exists():
        return False
    state, last = verify_committed_state(directory, identity, training_config,
                                         expected_environment=expected_environment)
    marker = read_json(marker_path)
    if (last is None or marker.get("status") != "COMPLETE" or marker.get("identity") != identity
            or marker.get("head_commit") != state["head_commit"]
            or marker.get("completed_epoch") != state["completed_epoch"]):
        raise ValueError("Completion marker does not match verified committed state")
    if state["status"] != "COMPLETE":
        state.update(status="COMPLETE", updated_utc=utc())
        replace_json(directory / "run_state.json", state)
    (directory / "INCOMPLETE").unlink(missing_ok=True)
    return True
