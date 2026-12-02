"""Persist actual unittest exit status and stdout without touching real data."""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
output = ROOT / "26_formal_training_readiness/reports/round26b_test_results.json"
if output.exists():
    raise FileExistsError(output)
command = [sys.executable, "-B", "-m", "unittest", "discover", "-s",
           "26_formal_training_readiness/tests", "-p", "test_round26b.py", "-v"]
run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
text = run.stdout + run.stderr
record = {"utc": datetime.now(timezone.utc).isoformat(), "command": command,
          "returncode": run.returncode, "actual_test_count": text.count(" ... ok"),
          "stdout": run.stdout, "stderr": run.stderr}
output.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"returncode": run.returncode, "actual_test_count": record["actual_test_count"],
                  "output": str(output)}, ensure_ascii=False))
if run.returncode:
    raise SystemExit(run.returncode)
