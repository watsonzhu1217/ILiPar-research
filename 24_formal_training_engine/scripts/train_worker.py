"""One formal task per child process. Authorization precedes Torch import."""
import argparse
import os
import sys
from pathlib import Path

ROUND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROUND))
from engine.common import authorization_gate, git_identity, matrix, policy  # noqa: E402
from engine.matrix_manager import matrix_path  # noqa: E402
from engine import attempts  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--confirm-formal-training", action="store_true")
    parser.add_argument("--attempt-id", required=True)
    args = parser.parse_args(argv)
    code = git_identity(require_clean=True)
    authorization_gate(args.authorization, args.confirm_formal_training, code=code)
    task = next((item for item in matrix() if item["model"] == args.model and item["seed"] == args.seed), None)
    if task is None:
        raise ValueError("Unknown model-seed task")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8") or os.environ.get("PYTHONHASHSEED") != str(args.seed):
        raise RuntimeError("Deterministic CUDA environment must be set before Torch import")
    directory = matrix_path(args.matrix_id)
    with attempts.worker_lock(directory, task["experiment_id"], args.attempt_id,
                              code["commit"], policy()[0]["proposal_sha256"]):
        from engine.worker import record_failure, run_task  # Imports Torch only now.
        try:
            result = run_task(task, code, directory, authorization_path=args.authorization,
                              confirmation=args.confirm_formal_training, attempt_id=args.attempt_id)
            print(f"{task['experiment_id']}: {result}", flush=True)
            return 0
        except Exception as error:
            record_failure(directory / "runs" / task["experiment_id"], error)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
