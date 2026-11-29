"""Crashable synthetic manager reservation phase for real child-process tests."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "24_formal_training_engine"))
from engine import attempts  # noqa: E402
from engine.common import ProcessLock  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--phase", choices=("before_pid", "after_pid"), required=True)
    a = p.parse_args()
    directory = Path(a.matrix)
    prefix = Path(a.prefix)
    task = {"experiment_id": "SYNTH-20261128"}
    with ProcessLock(directory / "locks" / f"{task['experiment_id']}.lock"):
        entry = attempts.start(directory, "synthetic", task, {"commit": "a" * 40}, "b" * 64)
        cmd = [sys.executable, "-B", str(Path(__file__).with_name("synthetic_attempt_worker.py")),
               "--matrix", str(directory), "--experiment", task["experiment_id"],
               "--attempt", entry["attempt_id"], "--code", "a" * 40, "--proposal", "b" * 64,
               "--prefix", str(prefix)]
        out = (directory / "child.stdout.log").open("wb")
        err = (directory / "child.stderr.log").open("wb")
        child = subprocess.Popen(cmd, stdout=out, stderr=err, close_fds=True)
        deadline = time.monotonic() + 10
        while not Path(str(prefix) + ".ready").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("child ready")
            time.sleep(0.01)
        (directory / "child.pid").write_text(str(child.pid), encoding="ascii")
        if a.phase == "after_pid":
            attempts.update(directory, task["experiment_id"], entry["attempt_id"],
                            pid=child.pid, launch_committed=True)
        Path(str(prefix) + ".launcher_crash").touch(exist_ok=False)
        os._exit(77)  # OS releases reservation lock; child remains separate.


if __name__ == "__main__":
    main()
