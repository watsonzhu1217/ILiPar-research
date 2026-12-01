"""Synthetic Windows mutable-state collision and retry-limit tests."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import common  # noqa: E402


def transient(code):
    error = PermissionError(f"injected WinError {code}")
    error.winerror = code
    return error


class MutableStateTests(unittest.TestCase):
    def test_real_writer_reader_conflict(self):
        if sys.platform != "win32":
            self.skipTest("Windows file sharing required")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "heartbeat.json"
            common.replace_json(target, {"n": 0})
            errors = []
            before = common.io_retry_stats()["replace"]
            with target.open("rb") as reader:
                def write():
                    try:
                        common.replace_json(target, {"n": 1})
                    except Exception as error:
                        errors.append(repr(error))
                thread = threading.Thread(target=write)
                thread.start()
                time.sleep(0.06)
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(common.read_json(target), {"n": 1})
            self.assertGreater(common.io_retry_stats()["replace"], before)
            self.assertEqual(list(Path(tmp).glob(".pending-r24-*")), [])

    def test_reader_transient_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "state.json"
            target.write_text('{"ok":true}', encoding="utf-8")
            original = Path.read_text
            calls = [transient(5), transient(32)]
            before = common.io_retry_stats()["read"]
            def sometimes(path, *args, **kwargs):
                if calls:
                    raise calls.pop(0)
                return original(path, *args, **kwargs)
            with mock.patch.object(Path, "read_text", sometimes):
                self.assertEqual(common.read_json(target), {"ok": True})
            self.assertEqual(common.io_retry_stats()["read"] - before, 2)

    def test_retry_limit_fails_and_cleans_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "state.json"
            target.write_text('{"old":true}', encoding="utf-8")
            with mock.patch.object(common.os, "replace", side_effect=transient(33)) as operation:
                with self.assertRaises(PermissionError):
                    common.replace_json(target, {"new": True})
            self.assertEqual(operation.call_count, 9)
            self.assertEqual(common.read_json(target), {"old": True})
            self.assertEqual(list(Path(tmp).glob(".pending-r24-*")), [])

    def test_nontransient_error_is_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "state.json"
            with mock.patch.object(common.os, "replace", side_effect=transient(87)) as operation:
                with self.assertRaises(PermissionError):
                    common.replace_json(target, {"new": True})
            self.assertEqual(operation.call_count, 1)
            self.assertEqual(list(Path(tmp).glob(".pending-r24-*")), [])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MutableStateTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps({"testsRun": result.testsRun, "failures": len(result.failures),
                      "errors": len(result.errors), "skipped": len(result.skipped),
                      "io_retry_stats": common.io_retry_stats()}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
