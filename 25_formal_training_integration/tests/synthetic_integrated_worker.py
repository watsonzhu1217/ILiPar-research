"""Synthetic CUDA worker behind the real attempt handshake; no formal model import."""
import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "24_formal_training_engine"),
                str(ROOT / "24_formal_training_engine/stage_b")]
from engine import attempts  # noqa: E402
from engine.common import write_new_json  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    for name in ("matrix_dir", "experiment_id", "attempt_id", "code_sha", "proposal_sha"):
        p.add_argument("--" + name.replace("_", "-"), required=True)
    p.add_argument("--batch-delay", type=float, default=0.0)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--fail-after", type=int)
    a = p.parse_args()
    events = Path(a.matrix_dir) / "synthetic_events"
    events.mkdir(exist_ok=True)
    write_new_json(events / f"{a.attempt_id}.started.json", {"pid": os.getpid(), "attempt_id": a.attempt_id})
    try:
        with attempts.worker_lock(a.matrix_dir, a.experiment_id, a.attempt_id, a.code_sha, a.proposal_sha):
            write_new_json(events / f"{a.attempt_id}.active.json", {"pid": os.getpid(), "attempt_id": a.attempt_id})
            import synthetic_cuda_worker as tiny  # Torch imported only after identity and OS lock.
            tiny.ProcessLock = lambda path: nullcontext()  # Outer handshake already holds the same lock.
            result = tiny.run(Path(a.matrix_dir), a.experiment_id, stop_after=a.stop_after,
                              fail_after=a.fail_after, batch_delay=a.batch_delay)
            write_new_json(events / f"{a.attempt_id}.returned.json", {"pid": os.getpid(), "result": result})
            print(json.dumps({"attempt_id": a.attempt_id, "result": result}), flush=True)
    except attempts.StaleAttemptError as error:
        write_new_json(events / f"{a.attempt_id}.stale.json", {"pid": os.getpid(), "error": str(error)})
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
