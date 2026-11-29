"""Real OS child for Round 25-A.1 lock/attempt handshake tests; no Torch import."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "24_formal_training_engine"))
from engine import attempts  # noqa: E402


def wait(path):
    deadline = time.monotonic() + 20
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        time.sleep(0.01)


def main():
    p = argparse.ArgumentParser()
    for name in ("matrix", "experiment", "attempt", "code", "proposal", "prefix"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    prefix = Path(a.prefix)
    Path(str(prefix) + ".ready").touch(exist_ok=False)
    wait(Path(str(prefix) + ".go"))
    try:
        with attempts.worker_lock(Path(a.matrix), a.experiment, a.attempt, a.code, a.proposal, timeout=15):
            Path(str(prefix) + ".acquired").touch(exist_ok=False)
            wait(Path(str(prefix) + ".release"))
            Path(str(prefix) + ".executed").touch(exist_ok=False)
    except attempts.StaleAttemptError:
        Path(str(prefix) + ".diagnostic.json").write_text(json.dumps({
            "actual_pid": os.getpid(), "attempt_id": a.attempt,
            "latest": attempts.latest(Path(a.matrix), a.experiment)}), encoding="utf-8")
        Path(str(prefix) + ".stale").touch(exist_ok=False)
        return 12
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
