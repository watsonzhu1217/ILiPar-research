"""Temporary synthetic subprocess tests for native return-code capture."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from r20.launcher import launch  # noqa: E402


class LauncherTests(unittest.TestCase):
    def test_stderr_only_success_preserves_native_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "success"
            result = launch([sys.executable, "-B", "-c",
                             "import sys; sys.stderr.write('warning only\\n')"],
                            {"PYTHONHASHSEED": "17", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                            directory)
            self.assertEqual((result["native_returncode"], result["launcher_exit_code"]), (0, 0))
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["stdout_bytes"], 0)
            self.assertGreater(result["stderr_bytes"], 0)
            self.assertEqual(json.loads((directory / "launch_meta.json").read_text(encoding="utf-8"))["native_returncode"], 0)
            with self.assertRaises(FileExistsError):
                launch([sys.executable, "-B", "-c", "pass"], {}, directory)

    def test_nonzero_exit_is_not_hidden_by_stdout(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = launch([sys.executable, "-B", "-c",
                             "import sys; print('started'); sys.exit(7)"],
                            {}, Path(temporary) / "nonzero")
            self.assertEqual(result["status"], "CHILD_FAILED")
            self.assertEqual(result["native_returncode"], 7)
            self.assertEqual(result["launcher_exit_code"], 7)
            self.assertGreater(result["stdout_bytes"], 0)

    def test_zero_exit_but_incomplete_output_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = launch([sys.executable, "-B", "-c", "pass"], {},
                            Path(temporary) / "incomplete",
                            required_outputs=["verification.json"])
            self.assertEqual(result["native_returncode"], 0)
            self.assertEqual(result["status"], "INCOMPLETE_OUTPUT")
            self.assertEqual(result["launcher_exit_code"], 1)
            self.assertEqual(result["missing_or_empty_outputs"], ["verification.json"])

    def test_abrupt_child_crash_records_native_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = launch([sys.executable, "-B", "-c",
                             "import os; os._exit(9)"], {}, Path(temporary) / "crash")
            self.assertEqual(result["status"], "CHILD_FAILED")
            self.assertEqual(result["native_returncode"], 9)
            self.assertEqual(result["launcher_exit_code"], 9)

    def test_launcher_cli_returns_child_native_code(self):
        import subprocess
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "cli-output"
            spec = Path(temporary) / "spec.json"
            spec.write_text(json.dumps({"command": [sys.executable, "-B", "-c", "import sys; sys.exit(5)"],
                                        "env_overrides": {}, "output_dir": str(directory)}), encoding="utf-8")
            result = subprocess.run([sys.executable, "-B", str(HERE / "r20/launcher.py"),
                                     "--spec", str(spec)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 5)
            self.assertEqual(json.loads((directory / "launch_meta.json").read_text(encoding="utf-8"))["native_returncode"], 5)


if __name__ == "__main__":
    unittest.main()
