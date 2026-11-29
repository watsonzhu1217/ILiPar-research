"""Synthetic-only serial manager for Windows process-lifetime verification.

Never imports formal models, opens project PNGs, or calls the authorized
production matrix entrypoint. All task output lives below an ignored directory.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import uuid
from pathlib import Path

ROUND = Path(__file__).resolve().parents[1]
ROOT = ROUND.parent
sys.path.insert(0, str(ROUND))
from engine.common import ProcessLock, read_json, replace_json, utc, write_new_json  # noqa: E402
from engine import matrix_manager as manager  # noqa: E402

TASKS = ("SYNTH-BG-A", "SYNTH-BG-B")


def run(directory: Path, delay: float) -> str:
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with ProcessLock(directory / "manager.lock"):
        replace_json(directory / "matrix_state.json", {"status": "RUNNING", "pid": os.getpid(), "updated_utc": utc()})
        for experiment_id in TASKS:
            if (directory / "PAUSE.request").exists():
                replace_json(directory / "matrix_state.json", {"status": "PAUSED", "updated_utc": utc()})
                return "PAUSED"
            task = {"experiment_id": experiment_id}
            status = manager._task_status(directory, task)
            if status == "COMPLETE":
                continue
            if status == "RUNNING":
                manager.recover_stale_running(directory, task)
            if status == "FAILED" and not (directory / "runs" / experiment_id / "retry_approval.json").exists():
                replace_json(directory / "matrix_state.json", {"status": "FAILED", "updated_utc": utc()})
                return "FAILED"
            env = os.environ.copy()
            env.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED="20261128")
            attempt_id = uuid.uuid4().hex[:12]
            command = [sys.executable, "-B", str(Path(__file__).with_name("synthetic_cuda_worker.py")),
                       "--matrix-dir", str(directory), "--experiment-id", experiment_id,
                       "--batch-delay", str(delay), "--result", str(directory / f"{experiment_id}-{attempt_id}.result.json")]
            logs = directory / "logs"
            logs.mkdir(exist_ok=True)
            with (logs / f"{experiment_id}.stdout.log").open("ab") as stdout, (logs / f"{experiment_id}.stderr.log").open("ab") as stderr:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, shell=False)
                replace_json(directory / "matrix_state.json", {"status": "RUNNING", "pid": os.getpid(),
                             "worker_pid": child.pid, "current_experiment": experiment_id, "updated_utc": utc()})
                code = child.wait()
            write_new_json(logs / f"{experiment_id}-{attempt_id}.exit.json", {"native_returncode": code,
                           "command": command, "updated_utc": utc()})
            status = manager._task_status(directory, task)
            if code != 0 or status == "FAILED":
                replace_json(directory / "matrix_state.json", {"status": "FAILED", "current_experiment": experiment_id,
                             "native_returncode": code, "updated_utc": utc()})
                return "FAILED"
            if status == "PAUSED" or (directory / "PAUSE.request").exists():
                replace_json(directory / "matrix_state.json", {"status": "PAUSED", "current_experiment": experiment_id,
                             "updated_utc": utc()})
                return "PAUSED"
            if status != "COMPLETE":
                raise RuntimeError(f"Synthetic worker did not finish: {status}")
        replace_json(directory / "matrix_state.json", {"status": "COMPLETE", "completed_tasks": len(TASKS),
                     "updated_utc": utc()})
        return "COMPLETE"


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--matrix-dir", required=True, type=Path)
    cli.add_argument("--batch-delay", type=float, default=0.15)
    args = cli.parse_args()
    result = run(args.matrix_dir, args.batch_delay)
    print(result, flush=True)
