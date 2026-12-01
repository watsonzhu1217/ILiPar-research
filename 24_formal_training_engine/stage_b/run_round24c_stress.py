"""Real CUDA TinyNet plus four independent formal status CLI readers."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
ROOT = ROUND.parent
MATRIX = "r24c-" + datetime.now().strftime("%Y%m%d-%H%M%S")
DIRECTORY = ROUND / "outputs" / MATRIX
DIRECTORY.mkdir(parents=True, exist_ok=False)
ENV = os.environ.copy()
ENV.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED="20261128", PYTHONDONTWRITEBYTECODE="1")
worker_cmd = [sys.executable, "-B", str(HERE / "synthetic_cuda_worker.py"),
              "--matrix-dir", str(DIRECTORY), "--experiment-id", "DWPar-20261128",
              "--batch-delay", "15", "--heartbeat-burst", "40",
              "--result", str(DIRECTORY / "worker_result.json")]
started = time.time()
with (DIRECTORY / "worker.stdout.log").open("wb") as out, (DIRECTORY / "worker.stderr.log").open("wb") as err:
    worker = subprocess.Popen(worker_cmd, stdout=out, stderr=err, cwd=ROOT, env=ENV)
    # Start readers as soon as the first full checkpoint is committed. No
    # per-query delay or reduced polling rate is used to obtain a pass.
    state_path = DIRECTORY / "runs" / "DWPar-20261128" / "run_state.json"
    while True:
        if state_path.exists():
            try:
                if json.loads(state_path.read_text(encoding="utf-8")).get("completed_epoch", 0) >= 1:
                    break
            except (OSError, json.JSONDecodeError):
                pass
        if worker.poll() is not None:
            raise RuntimeError("Synthetic worker exited before the first checkpoint")
        time.sleep(0.05)
    readers = []
    for i in range(4):
        command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(HERE / "status_poll.ps1"),
                   "-MatrixId", MATRIX, "-Result", str(DIRECTORY / f"reader_{i}.json"),
                   "-Iterations", "250", "-DurationSeconds", "120"]
        stdout = (DIRECTORY / f"reader_{i}.stdout.log").open("wb")
        stderr = (DIRECTORY / f"reader_{i}.stderr.log").open("wb")
        readers.append((subprocess.Popen(command, stdout=stdout, stderr=stderr, cwd=ROOT, env=ENV), stdout, stderr, command))
    codes = []
    for proc, out, err, command in readers:
        codes.append(proc.wait(timeout=900))
        out.close(); err.close()
    worker_code = worker.wait(timeout=900)
result = {"matrix_id": MATRIX, "duration_seconds": time.time()-started,
          "worker_command": worker_cmd, "worker_native_exit": worker_code,
          "reader_native_exits": codes,
          "readers": [json.loads((DIRECTORY / f"reader_{i}.json").read_text(encoding="utf-8-sig")) for i in range(4)],
          "worker": json.loads((DIRECTORY / "worker_result.json").read_text(encoding="utf-8")) if worker_code == 0 else None}
result["total_successful_queries"] = sum(x["successful_queries"] for x in result["readers"])
result["total_read_errors"] = sum(x["errors"] for x in result["readers"])
result["total_read_retries"] = sum(x["read_retries"] for x in result["readers"])
result["pass"] = (worker_code == 0 and all(code == 0 for code in codes)
                  and result["total_successful_queries"] >= 1000 and result["total_read_errors"] == 0
                  and sum(x["checkpoint_seen"] for x in result["readers"]) > 0
                  and all(x["elapsed_seconds"] >= 120 for x in result["readers"]))
(DIRECTORY / "stress_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"pass": result["pass"], "matrix_id": MATRIX, "duration_seconds": result["duration_seconds"],
                  "queries": result["total_successful_queries"], "errors": result["total_read_errors"],
                  "read_retries": result["total_read_retries"], "worker_retries": result["worker"] and result["worker"]["io_retry_stats"]},
                 ensure_ascii=False))
if not result["pass"]:
    raise SystemExit(1)
