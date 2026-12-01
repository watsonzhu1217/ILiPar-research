"""Torch-free, run-directory-independent task attempt journal."""
from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

from .common import ProcessLock, read_json, replace_json, utc, write_new_json


class StaleAttemptError(RuntimeError):
    """An old child must exit before any model import or run mutation."""


def task_dir(matrix_dir, experiment_id):
    if not experiment_id or any(char in experiment_id for char in "\\/:"):
        raise ValueError("Unsafe experiment ID")
    return Path(matrix_dir) / "attempts" / experiment_id


def latest(matrix_dir, experiment_id):
    path = task_dir(matrix_dir, experiment_id) / "latest.json"
    return read_json(path) if path.is_file() else None


def worker_lock(matrix_dir, experiment_id, attempt_id, code_sha, proposal_sha, *, timeout=60):
    """Wait for manager reservation, then validate identity while owning its OS lock."""
    if not attempt_id:
        raise StaleAttemptError("Worker attempt ID missing")
    lock = ProcessLock(Path(matrix_dir) / "locks" / f"{experiment_id}.lock")
    deadline = time.monotonic() + timeout
    while True:
        try:
            lock.acquire()
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for manager task lock") from None
            time.sleep(0.02)
    try:
        entry = latest(matrix_dir, experiment_id)
        if entry is None or any((entry.get("attempt_id") != attempt_id,
                                 entry.get("status") != "RUNNING",
                                 entry.get("experiment_id") != experiment_id,
                                 entry.get("code_sha") != code_sha,
                                 entry.get("proposal_sha") != proposal_sha,
                                 entry.get("launch_committed") is not True,
                                 entry.get("pid") is None)):
            raise StaleAttemptError("Worker attempt no longer current or authorized")
        return lock
    except BaseException:
        lock.release()
        raise


def start(matrix_dir, matrix_id, task, code, proposal_sha):
    directory = task_dir(matrix_dir, task["experiment_id"])
    directory.mkdir(parents=True, exist_ok=True)
    prior = latest(matrix_dir, task["experiment_id"])
    if prior and prior["status"] == "RUNNING":
        raise RuntimeError("Unreconciled running attempt")
    attempt_id = uuid.uuid4().hex
    entry = {"matrix_id": matrix_id, "experiment_id": task["experiment_id"],
             "attempt_id": attempt_id, "code_sha": code["commit"],
             "proposal_sha": proposal_sha, "started_utc": utc(), "pid": None,
             "launch_committed": False, "status": "RUNNING",
             "previous_attempt": prior["attempt_id"] if prior else None}
    write_new_json(directory / f"{attempt_id}.start.json", entry)
    replace_json(directory / "latest.json", entry)
    return entry


def update(matrix_dir, experiment_id, attempt_id, **changes):
    directory = task_dir(matrix_dir, experiment_id)
    entry = latest(matrix_dir, experiment_id)
    if entry is None or entry["attempt_id"] != attempt_id:
        raise ValueError("Attempt identity changed")
    entry.update(changes, updated_utc=utc())
    replace_json(directory / "latest.json", entry)
    if entry["status"] != "RUNNING":
        write_new_json(directory / f"{attempt_id}.final.json", entry)
    return entry


def approve_retry(matrix_dir, task, code_sha, proposal_sha):
    entry = latest(matrix_dir, task["experiment_id"])
    if entry is None or entry["status"] != "FAILED":
        raise RuntimeError("Only a FAILED attempt may be retried")
    directory = task_dir(matrix_dir, task["experiment_id"])
    if (directory / "retry_approval.json").exists():
        raise FileExistsError("Retry already approved")
    approval = {"experiment_id": task["experiment_id"], "failed_attempt": entry["attempt_id"],
                "code_sha": code_sha, "training_config_sha256": proposal_sha,
                "approval_id": uuid.uuid4().hex,
                "approved_utc": utc()}
    return write_new_json(directory / "retry_approval.json", approval)


def consume_retry(matrix_dir, task, code_sha, proposal_sha):
    directory = task_dir(matrix_dir, task["experiment_id"])
    entry = latest(matrix_dir, task["experiment_id"])
    approval = read_json(directory / "retry_approval.json")
    if entry is None or entry["status"] != "FAILED" or any((
            approval.get("experiment_id") != task["experiment_id"],
            approval.get("failed_attempt") != entry["attempt_id"],
            approval.get("code_sha") != code_sha,
            approval.get("training_config_sha256") != proposal_sha)):
        raise PermissionError("Retry approval identity mismatch")
    approval_id = approval.get("approval_id")
    if not isinstance(approval_id, str) or len(approval_id) != 32:
        raise PermissionError("Retry approval ID missing or invalid")
    consumed = directory / f"retry_used-{approval_id}.json"
    if consumed.exists():
        raise FileExistsError("Retry approval already consumed")
    os.rename(directory / "retry_approval.json", consumed)
    return consumed
