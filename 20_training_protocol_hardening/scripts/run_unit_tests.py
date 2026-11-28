"""Run only Round 20 CPU/synthetic unit tests and save a small ignored result."""

from __future__ import annotations

import argparse
import io
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    ignored_root = (HERE / "outputs").resolve()
    if not output.is_relative_to(ignored_root) or output.exists():
        raise ValueError("A new file inside ignored Round 20 outputs is required")
    suite = unittest.defaultTestLoader.discover(str(HERE / "tests"), pattern="test_*.py")
    transcript = io.StringIO()
    result = unittest.TextTestRunner(stream=transcript, verbosity=2).run(suite)
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(),
              "tests_run": result.testsRun,
              "passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
              "failures": [(str(case), detail) for case, detail in result.failures],
              "errors": [(str(case), detail) for case, detail in result.errors],
              "skipped": [(str(case), detail) for case, detail in result.skipped],
              "transcript": transcript.getvalue(),
              "official_model_optimizer_steps": 0,
              "test_pixels_read": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(transcript.getvalue())
    print(json.dumps({key: report[key] for key in ("tests_run", "passed", "failures", "errors", "skipped")},
                     ensure_ascii=False))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
