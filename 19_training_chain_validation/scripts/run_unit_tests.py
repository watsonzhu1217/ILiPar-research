"""Record actual Round19 guard tests without invoking gradient smoke."""

import io
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "18_independent_training_pipeline"))


def main():
    suite = unittest.defaultTestLoader.discover(str(HERE / "tests"), pattern="test_*.py")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(),
              "tests_run": result.testsRun,
              "passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
              "failures": [{"test": str(t), "traceback": tb} for t, tb in result.failures],
              "errors": [{"test": str(t), "traceback": tb} for t, tb in result.errors],
              "skipped": [{"test": str(t), "reason": reason} for t, reason in result.skipped],
              "transcript": stream.getvalue(), "gradient_steps": 0}
    output = HERE / "reports/unit_test_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("tests_run", "passed", "failures", "errors", "skipped")}))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
