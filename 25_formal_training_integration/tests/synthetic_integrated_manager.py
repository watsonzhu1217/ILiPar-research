"""Run the production matrix_manager control flow with one synthetic CUDA task."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "24_formal_training_engine"))
from engine import attempts, matrix_manager as manager  # noqa: E402
from engine.common import SYNTHETIC_OUTPUTS, read_json  # noqa: E402

CODE = {"branch": "SYNTHETIC_ONLY", "commit": "d1c7ddec0fc999d6b32880f446088e68085132e7", "clean": True}
TASK = {"experiment_id": "DWPar-20261128", "model": "DWPar", "seed": 20261128,
        "source": "synthetic", "source_sha256": "0" * 64,
        "data_order_seed": 20261128, "training_config_sha256": "29228eb23b78367e6a46bdecd8bcd59a7920ad293e6cc72d85d3875c934d7aff"}
REAL_POPEN = subprocess.Popen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matrix-id", required=True)
    p.add_argument("--phase", choices=("normal", "after_consume", "after_run_approval",
                                      "after_attempt_start", "before_popen", "after_popen",
                                      "after_pid", "after_worker"), default="normal")
    p.add_argument("--batch-delay", type=float, default=0.0)
    p.add_argument("--fail-after", type=int)
    p.add_argument("--approve", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    manager.git_identity = lambda require_clean=True: CODE
    manager.authorization_gate = lambda *args, **kwargs: {"scope": "SYNTHETIC_ONLY"}
    manager.matrix = lambda: [TASK]
    manager.disk_budget = lambda tasks: {"sufficient": True, "synthetic_only": True}
    manager.matrix_path = lambda matrix_id: SYNTHETIC_OUTPUTS / matrix_id
    import engine.data_integrity as data_integrity
    data_integrity.verify_train_val = lambda: {"synthetic_only": True, "real_png_opened": False}
    directory = manager.matrix_path(a.matrix_id)
    if a.approve:
        print(json.dumps({"approval": str(manager.approve_failed_retry(directory, TASK["experiment_id"]))}), flush=True)
        return 0
    if a.resume:
        (directory / "PAUSE.request").unlink(missing_ok=True)
    original_update = attempts.update
    original_consume = attempts.consume_retry
    original_start = attempts.start
    original_write = manager.write_new_json

    def consume(*args, **kwargs):
        result = original_consume(*args, **kwargs)
        if a.phase == "after_consume":
            os._exit(68)
        return result

    def start(*args, **kwargs):
        result = original_start(*args, **kwargs)
        if a.phase == "after_attempt_start":
            os._exit(70)
        return result

    def write(path, value):
        result = original_write(path, value)
        if a.phase == "after_run_approval" and Path(path).name == "retry_approval.json":
            os._exit(69)
        return result

    attempts.consume_retry = consume
    attempts.start = start
    manager.write_new_json = write

    def update(*args, **kwargs):
        if a.phase == "after_worker" and kwargs.get("status") in ("COMPLETE", "FAILED", "INTERRUPTED"):
            os._exit(74)
        result = original_update(*args, **kwargs)
        if a.phase == "after_pid" and kwargs.get("launch_committed"):
            os._exit(73)
        return result

    attempts.update = update

    def spawn(command, **kwargs):
        if a.phase == "before_popen":
            os._exit(71)
        attempt_id = command[command.index("--attempt-id") + 1]
        synthetic = [sys.executable, "-B", str(Path(__file__).with_name("synthetic_integrated_worker.py")),
                     "--matrix-dir", str(directory), "--experiment-id", TASK["experiment_id"],
                     "--attempt-id", attempt_id, "--code-sha", CODE["commit"],
                     "--proposal-sha", TASK["training_config_sha256"],
                     "--batch-delay", str(a.batch_delay)]
        if a.fail_after is not None:
            synthetic.extend(["--fail-after", str(a.fail_after)])
        proc = REAL_POPEN(synthetic, **kwargs)
        if a.phase == "after_popen":
            os._exit(72)
        return proc

    manager.subprocess.Popen = spawn
    status = manager.run_matrix(a.matrix_id, Path("SYNTHETIC_NO_FORMAL_AUTH"), True)
    print(json.dumps({"status": status, "matrix": str(directory)}), flush=True)


if __name__ == "__main__":
    main()
