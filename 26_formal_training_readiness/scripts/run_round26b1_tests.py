"""Capture actual B/B.1 unittest exit codes in a new audit artifact."""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
output = ROOT / "26_formal_training_readiness/reports/round26b1_test_results.json"
if output.exists():
    raise FileExistsError(output)
command = [sys.executable, "-B", "-m", "unittest", "discover", "-s",
           "26_formal_training_readiness/tests", "-p", "test_round26b*.py", "-v"]
run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
record = {"utc": datetime.now(timezone.utc).isoformat(), "command": command,
          "returncode": run.returncode, "actual_pass_count": run.stderr.count(" ... ok"),
          "stdout": run.stdout, "stderr": run.stderr}
output.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"returncode": run.returncode, "actual_pass_count": record["actual_pass_count"]}))
if run.returncode:
    raise SystemExit(run.returncode)
