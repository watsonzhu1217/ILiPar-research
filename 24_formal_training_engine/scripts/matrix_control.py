"""File-based pause/status/resume/retry-failed; no terminal keyboard needed."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROUND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROUND))
from engine.matrix_manager import (approve_failed_retry, matrix_path, request_pause,
                                   resume_request, status)  # noqa: E402
from engine.common import SYNTHETIC_OUTPUTS  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pause", "status", "resume", "retry-failed"))
    parser.add_argument("--matrix-id", required=True)
    parser.add_argument("--experiment-id")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--confirm-formal-training", action="store_true")
    parser.add_argument("--synthetic-output-root", action="store_true",
                        help="Status/pause only for archived synthetic engineering tests")
    args = parser.parse_args(argv)
    if args.synthetic_output_root and args.action not in ("status", "pause"):
        parser.error("Synthetic output root is restricted to status and pause")
    formal_directory = matrix_path(args.matrix_id)  # Validate both output-root modes identically.
    directory = (SYNTHETIC_OUTPUTS / args.matrix_id if args.synthetic_output_root else formal_directory)
    if args.action == "pause":
        print(request_pause(directory))
    elif args.action == "status":
        print(json.dumps(status(directory), ensure_ascii=False, indent=2))
    elif args.action == "retry-failed":
        if not args.experiment_id:
            parser.error("--experiment-id required")
        print(json.dumps(approve_failed_retry(directory, args.experiment_id), indent=2))
    else:
        resume_request(directory, args.authorization, args.confirm_formal_training)
        if os.name == "nt":
            command = ["powershell.exe", "-NoProfile", "-File", str(ROUND / "scripts/start_matrix_background.ps1"),
                       "-MatrixId", args.matrix_id, "-Authorization", str(args.authorization),
                       "-ConfirmFormalTraining"]
            subprocess.run(command, check=True)
        else:
            logs = directory / "logs"
            logs.mkdir(exist_ok=True)
            with (logs / "manager.stdout.log").open("ab") as out, (logs / "manager.stderr.log").open("ab") as err:
                process = subprocess.Popen([sys.executable, "-B", str(ROUND / "scripts/run_matrix.py"),
                                            "--execute", "--matrix-id", args.matrix_id,
                                            "--authorization", str(args.authorization), "--confirm-formal-training"],
                                           stdout=out, stderr=err, start_new_session=True)
            print(json.dumps({"manager_pid": process.pid, "status": "RELAUNCHED"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
