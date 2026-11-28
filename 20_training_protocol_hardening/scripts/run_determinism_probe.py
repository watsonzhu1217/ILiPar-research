"""Torch-free parent for one bounded CUDA child; never launches formal training."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from r20.launcher import launch  # noqa: E402 - this module never imports torch

BRANCH = "audit/20-training-protocol-hardening"
SEED = 20261128


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_sha):
        raise ValueError("Source commit must be a full lowercase SHA")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("Unsafe run ID")
    if (_git("branch", "--show-current") != BRANCH
            or _git("rev-parse", "HEAD") != args.source_sha
            or _git("status", "--porcelain=v1", "--untracked-files=all")):
        raise RuntimeError("Branch, source commit or clean worktree gate failed")
    if subprocess.run(["git", "check-ignore", "-q", "20_training_protocol_hardening/outputs/probe"],
                      cwd=ROOT, check=False).returncode:
        raise RuntimeError("Round 20 outputs are not Git-ignored")
    run_dir = HERE / "outputs" / args.run_id
    if run_dir.exists():
        raise FileExistsError("Never reuse a deterministic probe run ID")
    worker = HERE / "scripts" / "determinism_worker.py"
    command = [sys.executable, "-B", str(worker), "--source-sha", args.source_sha,
               "--output", str(run_dir / "probe_results.json")]
    # The parent has not imported torch; these variables exist before child import/CUDA.
    result = launch(command,
                    {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONHASHSEED": str(SEED)},
                    run_dir, required_outputs=("probe_results.json",),
                    timeout_seconds=240, cwd=ROOT)
    print(json.dumps({"run_dir": str(run_dir), "source_sha": args.source_sha,
                      "status": result["status"],
                      "native_returncode": result["native_returncode"],
                      "launcher_exit_code": result["launcher_exit_code"],
                      "stdout": str(run_dir / "stdout.log"),
                      "stderr": str(run_dir / "stderr.log")}, ensure_ascii=False))
    return int(result["launcher_exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
