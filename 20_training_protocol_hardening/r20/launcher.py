"""Native-exit-code child launcher. This parent module never imports torch."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _required_paths(output_dir: Path, required_outputs) -> list[Path]:
    if isinstance(required_outputs, (str, bytes)):
        raise ValueError("Required outputs must be a sequence of relative paths")
    result = []
    for relative in required_outputs:
        p = Path(relative)
        if p.is_absolute() or not p.parts or ".." in p.parts:
            raise ValueError("Required output must be a safe relative path")
        result.append(output_dir / p)
    return result


def launch(command: list[str], env_overrides: dict[str, str],
           output_dir: str | Path, *, required_outputs=(),
           timeout_seconds: float | None = None, cwd: str | Path | None = None) -> dict[str, Any]:
    """Run one child with separate logs and preserve the native return code.

    A child that exits zero without required nonempty outputs is separately
    classified INCOMPLETE_OUTPUT. The new output directory is never reused.
    """
    if not isinstance(command, list) or not command or any(not isinstance(x, str) or not x for x in command):
        raise ValueError("Command must be a nonempty list of strings")
    if (not isinstance(env_overrides, dict) or any(not isinstance(k, str) or not k
                                                 or not isinstance(v, str)
                                                 for k, v in env_overrides.items())):
        raise ValueError("Environment overrides must be string key/value pairs")
    if timeout_seconds is not None and (type(timeout_seconds) not in (float, int)
                                        or timeout_seconds <= 0):
        raise ValueError("Positive timeout required")
    directory = Path(output_dir)
    expected = _required_paths(directory, required_outputs)
    directory.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment.update(env_overrides)
    started = _utc()
    tick = time.perf_counter()
    child_returncode = None
    timed_out = False
    launch_error = None
    with (directory / "stdout.log").open("xb") as stdout, (directory / "stderr.log").open("xb") as stderr:
        try:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr,
                                       env=environment, cwd=cwd, shell=False)
            try:
                child_returncode = process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                process.kill()
                process.wait()
        except OSError as error:
            launch_error = f"{type(error).__name__}: {error}"
    missing = [str(path.relative_to(directory)) for path in expected
               if not path.is_file() or path.stat().st_size == 0]
    if launch_error:
        status, launcher_exit_code = "LAUNCH_FAILED", 127
    elif timed_out:
        status, launcher_exit_code = "TIMEOUT", 124
    elif child_returncode != 0:
        status, launcher_exit_code = "CHILD_FAILED", child_returncode
    elif missing:
        status, launcher_exit_code = "INCOMPLETE_OUTPUT", 1
    else:
        status, launcher_exit_code = "PASS", 0
    meta = {"status": status, "command": list(command),
            "started_utc": started, "finished_utc": _utc(),
            "elapsed_seconds": time.perf_counter() - tick,
            "native_returncode": child_returncode,
            "launcher_exit_code": launcher_exit_code,
            "missing_or_empty_outputs": missing,
            "stdout_path": "stdout.log", "stderr_path": "stderr.log",
            "stdout_bytes": (directory / "stdout.log").stat().st_size,
            "stderr_bytes": (directory / "stderr.log").stat().st_size,
            "environment_for_determinism": {
                key: environment.get(key) for key in ("CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED")},
            "launch_error": launch_error}
    pending = directory / ".launch_meta.pending"
    pending.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(pending, directory / "launch_meta.json")
    return meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Round 20 native-return-code child launcher")
    parser.add_argument("--spec", required=True, help="JSON launch spec; no torch import in this parent")
    args = parser.parse_args(argv)
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    meta = launch(spec["command"], spec.get("env_overrides", {}), spec["output_dir"],
                  required_outputs=spec.get("required_outputs", ()),
                  timeout_seconds=spec.get("timeout_seconds"), cwd=spec.get("cwd"))
    print(json.dumps({"status": meta["status"], "native_returncode": meta["native_returncode"],
                      "launcher_exit_code": meta["launcher_exit_code"]}))
    return int(meta["launcher_exit_code"])


if __name__ == "__main__":
    sys.exit(main())
