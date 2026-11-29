"""Torch-free, serial matrix manager and file-control operations."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .common import (OUTPUTS, ROOT, ROUND, ProcessLock, authorization_gate, disk_budget,
                     git_identity, io_retry_stats, lock_available, matrix, read_json, replace_json, sha, utc, write_new_json)


def matrix_path(matrix_id):
    if not isinstance(matrix_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", matrix_id):
        raise ValueError("Unsafe matrix ID")
    return OUTPUTS / matrix_id


def _task_lock(directory, task):
    return directory / "locks" / f"{task['experiment_id']}.lock"


def _task_status(directory, task):
    run = directory / "runs" / task["experiment_id"]
    if not (run / "run_state.json").is_file():
        return "PLANNED"
    state = read_json(run / "run_state.json")
    status = state.get("status")
    if status not in ("PLANNED", "RUNNING", "PAUSE_REQUESTED", "PAUSED", "INTERRUPTED", "FAILED", "COMPLETE"):
        raise ValueError("Unknown task state")
    if status == "COMPLETE":
        marker = read_json(run / "COMPLETE.json")
        ref = state.get("head_commit")
        if (marker.get("head_commit") != ref or marker.get("completed_epoch") != state.get("completed_epoch")
                or marker.get("identity") != state.get("identity")
                or not ref or sha(run / ref["path"]) != ref["sha256"]):
            raise ValueError("COMPLETE marker/commit inconsistent")
        for artifact in state.get("last_refs", []) + ([state["best_ref"]] if state.get("best_ref") else []):
            if sha(run / artifact["path"]) != artifact["sha256"]:
                raise ValueError("COMPLETE checkpoint SHA mismatch")
        if (run / "INCOMPLETE").exists():
            return "INTERRUPTED"  # Worker reconciles a verified completion marker.
    return status


def status(directory):
    directory = Path(directory)
    tasks = matrix()
    values = {name: 0 for name in ("PLANNED", "RUNNING", "PAUSE_REQUESTED", "PAUSED", "INTERRUPTED", "FAILED", "COMPLETE")}
    current = None
    last_checkpoint = None
    for task in tasks:
        task_status = _task_status(directory, task)
        values[task_status] += 1
        if task_status in ("RUNNING", "PAUSE_REQUESTED", "PAUSED", "INTERRUPTED", "FAILED"):
            current = task["experiment_id"]
            state = read_json(directory / "runs" / task["experiment_id"] / "run_state.json")
            if state.get("last_refs"):
                last_checkpoint = state["last_refs"][-1]
    heartbeat = read_json(directory / "heartbeat.json") if (directory / "heartbeat.json").is_file() else None
    matrix_state = read_json(directory / "matrix_state.json") if (directory / "matrix_state.json").is_file() else None
    if heartbeat and matrix_state and matrix_state.get("status") in ("RUNNING", "PAUSE_REQUESTED"):
        current = heartbeat.get("experiment_id", current)
    return {"matrix_dir": str(directory), "matrix_state": matrix_state, "counts": values,
            "completed": values["COMPLETE"], "failed": values["FAILED"],
            "current_experiment": current, "last_checkpoint": last_checkpoint,
            "current_model": heartbeat.get("model") if heartbeat else None,
            "current_seed": heartbeat.get("seed") if heartbeat else None,
            "current_epoch": heartbeat.get("epoch") if heartbeat else None,
            "current_batch": heartbeat.get("batch") if heartbeat else None,
            "last_heartbeat_utc": heartbeat.get("updated_utc") if heartbeat else None,
            "heartbeat": heartbeat, "pause_requested": (directory / "PAUSE.request").exists(),
            "io_retry_stats": io_retry_stats()}


def _validate_matrix_meta(directory, tasks, code, proposal_sha):
    meta_path = directory / "matrix_meta.json"
    if meta_path.exists():
        saved = read_json(meta_path)
        if (saved.get("tasks") != tasks or saved.get("code") != code
                or saved.get("training_config_sha256") != proposal_sha):
            raise ValueError("Matrix task list, code or training config changed")
    else:
        write_new_json(meta_path, {"tasks": tasks, "code": code,
                       "training_config_sha256": proposal_sha, "created_utc": utc()})


def recover_stale_running(directory, task):
    if _task_status(directory, task) != "RUNNING":
        return False
    if not lock_available(_task_lock(directory, task)):
        raise RuntimeError("Existing live worker owns RUNNING task")
    state_path = Path(directory) / "runs" / task["experiment_id"] / "run_state.json"
    state = read_json(state_path)
    state.update(status="INTERRUPTED", updated_utc=utc())
    replace_json(state_path, state)
    return True


def run_matrix(matrix_id, authorization_path, confirmation):
    code = git_identity(require_clean=True)
    authorization_gate(authorization_path, confirmation, code=code)
    tasks = matrix()
    budget = disk_budget(tasks)
    if not budget["sufficient"]:
        raise OSError(f"Insufficient disk space: {budget}")
    directory = matrix_path(matrix_id)
    directory.mkdir(parents=True, exist_ok=True)
    _validate_matrix_meta(directory, tasks, code, read_json(ROUND / "configs/engine_policy.json")["proposal_sha256"])
    with ProcessLock(directory / "manager.lock"):
        replace_json(directory / "matrix_state.json", {"status": "RUNNING", "updated_utc": utc(),
                                                    "pid": os.getpid(), "disk_budget": budget})
        for task in tasks:
            if (directory / "PAUSE.request").exists():
                replace_json(directory / "matrix_state.json", {"status": "PAUSED", "updated_utc": utc(),
                                                            "current_experiment": task["experiment_id"]})
                return "PAUSED"
            task_status = _task_status(directory, task)
            if task_status == "COMPLETE":
                continue
            if task_status == "FAILED" and not (directory / "runs" / task["experiment_id"] / "retry_approval.json").is_file():
                replace_json(directory / "matrix_state.json", {"status": "FAILED", "updated_utc": utc(),
                                                            "current_experiment": task["experiment_id"]})
                return "FAILED"
            if task_status == "RUNNING":
                recover_stale_running(directory, task)
            env = os.environ.copy()
            env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            env["PYTHONHASHSEED"] = str(task["seed"])
            command = [sys.executable, "-B", str(ROUND / "scripts/train_worker.py"),
                       "--matrix-id", matrix_id, "--model", task["model"],
                       "--seed", str(task["seed"]), "--authorization", str(authorization_path),
                       "--confirm-formal-training"]
            log_dir = directory / "logs"
            log_dir.mkdir(exist_ok=True)
            with (log_dir / f"{task['experiment_id']}.stdout.log").open("ab") as out, (
                    log_dir / f"{task['experiment_id']}.stderr.log").open("ab") as err:
                proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=out, stderr=err, shell=False)
                replace_json(directory / "matrix_state.json", {"status": "RUNNING", "updated_utc": utc(),
                             "current_experiment": task["experiment_id"], "worker_pid": proc.pid})
                returncode = proc.wait()
            write_new_json(directory / "logs" / f"{task['experiment_id']}-{uuid.uuid4().hex[:12]}.exit.json",
                           {"experiment_id": task["experiment_id"], "native_returncode": returncode,
                            "finished_utc": utc(), "command": command,
                            "CUBLAS_WORKSPACE_CONFIG": env["CUBLAS_WORKSPACE_CONFIG"],
                            "PYTHONHASHSEED": env["PYTHONHASHSEED"]})
            after = _task_status(directory, task)
            if returncode != 0 or after == "FAILED":
                replace_json(directory / "matrix_state.json", {"status": "FAILED", "updated_utc": utc(),
                                                            "current_experiment": task["experiment_id"],
                                                            "native_returncode": returncode})
                return "FAILED"
            if after == "PAUSED" or (directory / "PAUSE.request").exists():
                replace_json(directory / "matrix_state.json", {"status": "PAUSED", "updated_utc": utc(),
                                                            "current_experiment": task["experiment_id"]})
                return "PAUSED"
            if after != "COMPLETE":
                raise RuntimeError(f"Worker returned success without COMPLETE: {after}")
        replace_json(directory / "matrix_state.json", {"status": "COMPLETE", "updated_utc": utc(),
                                                    "completed_tasks": 39})
        return "COMPLETE"


def request_pause(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pause = directory / "PAUSE.request"
    if not pause.exists():
        write_new_json(pause, {"requested_utc": utc(), "reason": "operator_pause"})
    if (directory / "matrix_state.json").exists():
        state = read_json(directory / "matrix_state.json")
        if state.get("status") == "RUNNING":
            state.update(status="PAUSE_REQUESTED", updated_utc=utc())
            replace_json(directory / "matrix_state.json", state)
    return pause


def resume_request(directory, authorization_path, confirmation):
    code = git_identity(require_clean=True)
    authorization_gate(authorization_path, confirmation, code=code)
    directory = Path(directory)
    if not directory.is_dir() or not lock_available(directory / "manager.lock"):
        raise RuntimeError("Matrix manager is still active or matrix missing")
    tasks = matrix()
    for task in tasks:
        if not lock_available(_task_lock(directory, task)):
            raise RuntimeError("A training worker is still active")
    (directory / "PAUSE.request").unlink(missing_ok=True)
    return "READY_TO_RELAUNCH"


def approve_failed_retry(directory, experiment_id):
    directory = Path(directory)
    if not lock_available(directory / "manager.lock"):
        raise RuntimeError("Manager is active")
    task = next((item for item in matrix() if item["experiment_id"] == experiment_id), None)
    if task is None or _task_status(directory, task) != "FAILED" or not lock_available(_task_lock(directory, task)):
        raise RuntimeError("Only a stopped FAILED task can be retried")
    path = directory / "runs" / experiment_id / "retry_approval.json"
    if path.exists():
        raise FileExistsError("Retry already approved; review prior attempt")
    return write_new_json(path, {"experiment_id": experiment_id, "approved_utc": utc(),
                                 "reason": "explicit_retry_failed_command"})
