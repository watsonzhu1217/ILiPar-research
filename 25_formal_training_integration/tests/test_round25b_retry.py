"""Synthetic-only retry transaction tests; never construct a formal model."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "24_formal_training_engine"))
from engine import attempts, matrix_manager, worker  # noqa: E402
from engine.common import read_json, replace_json, sha, write_new_json  # noqa: E402

TASK = {"experiment_id": "DWPar-20261128", "model": "DWPar", "seed": 20261128}
CODE = "a" * 40
PROPOSAL = "29228eb23b78367e6a46bdecd8bcd59a7920ad293e6cc72d85d3875c934d7aff"


class RetryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.matrix = Path(temp.name) / "matrix"
        self.run = self.matrix / "runs" / TASK["experiment_id"]
        self.run.mkdir(parents=True)
        self.old = attempts.start(self.matrix, "synthetic", TASK, {"commit": CODE}, PROPOSAL)
        attempts.update(self.matrix, TASK["experiment_id"], self.old["attempt_id"], status="FAILED")

    def approve(self):
        attempts.approve_retry(self.matrix, TASK, CODE, PROPOSAL)
        return attempts.consume_retry(self.matrix, TASK, CODE, PROPOSAL)

    def test_approval_unique_and_cannot_be_consumed_twice(self):
        first = self.approve()
        with self.assertRaises(FileNotFoundError):
            attempts.consume_retry(self.matrix, TASK, CODE, PROPOSAL)
        attempts.approve_retry(self.matrix, TASK, CODE, PROPOSAL)
        second = attempts.consume_retry(self.matrix, TASK, CODE, PROPOSAL)
        self.assertNotEqual(first.name, second.name)
        self.assertNotEqual(read_json(first)["approval_id"], read_json(second)["approval_id"])

    def test_wrong_failed_attempt_code_and_proposal_rejected(self):
        attempts.approve_retry(self.matrix, TASK, CODE, PROPOSAL)
        path = self.matrix / "attempts" / TASK["experiment_id"] / "retry_approval.json"
        original = read_json(path)
        for key, changed in (("failed_attempt", "wrong"), ("code_sha", "wrong"),
                             ("training_config_sha256", "wrong"), ("experiment_id", "wrong")):
            replace_json(path, dict(original, **{key: changed}))
            with self.subTest(key=key), self.assertRaises(PermissionError):
                attempts.consume_retry(self.matrix, TASK, CODE, PROPOSAL)
        replace_json(path, original)
        self.assertTrue(attempts.consume_retry(self.matrix, TASK, CODE, PROPOSAL).is_file())

    def test_run_level_handoff_rejects_mismatch_and_consumes_once(self):
        consumed = self.approve()
        record = {"failed_attempt": self.old["attempt_id"], "code_sha": CODE,
                  "proposal_sha": PROPOSAL,
                  "consumed_approval": str(consumed.relative_to(self.matrix)),
                  "consumed_approval_sha256": sha(consumed)}
        approval = self.run / "retry_approval.json"
        write_new_json(approval, record)
        current = attempts.start(self.matrix, "synthetic", TASK, {"commit": CODE}, PROPOSAL)
        for field, wrong in (("failed_attempt", "wrong"), ("code_sha", "wrong"),
                             ("proposal_sha", "wrong"), ("consumed_approval_sha256", "0" * 64),
                             ("consumed_approval", "../outside.json")):
            replace_json(approval, dict(record, **{field: wrong}))
            with self.subTest(field=field), self.assertRaises(PermissionError):
                worker.consume_run_retry_approval(self.run, self.matrix, TASK, CODE, PROPOSAL,
                                                  current["attempt_id"])
        replace_json(approval, record)
        with self.assertRaises(PermissionError):
            worker.consume_run_retry_approval(self.run, self.matrix, TASK, CODE, PROPOSAL, "wrong")
        used = worker.consume_run_retry_approval(self.run, self.matrix, TASK, CODE, PROPOSAL,
                                                 current["attempt_id"])
        self.assertTrue(used.is_file())
        with self.assertRaises(PermissionError):
            worker.consume_run_retry_approval(self.run, self.matrix, TASK, CODE, PROPOSAL,
                                              current["attempt_id"])

    def test_stale_run_level_approval_archived_only_after_manual_approval(self):
        consumed = self.approve()
        stale = self.run / "retry_approval.json"
        write_new_json(stale, {"failed_attempt": self.old["attempt_id"], "code_sha": CODE,
                               "proposal_sha": PROPOSAL,
                               "consumed_approval": str(consumed.relative_to(self.matrix)),
                               "consumed_approval_sha256": sha(consumed)})
        before = stale.read_bytes()
        with mock.patch.object(matrix_manager, "matrix", return_value=[TASK]), \
             mock.patch.object(matrix_manager, "git_identity", return_value={"commit": CODE}):
            approved = matrix_manager.approve_failed_retry(self.matrix, TASK["experiment_id"])
        archives = list(self.run.glob("retry_approval_abandoned-*.json"))
        self.assertEqual(len(archives), 1)
        self.assertEqual(archives[0].read_bytes(), before)
        self.assertFalse(stale.exists())
        approval_path = self.matrix / "attempts" / TASK["experiment_id"] / approved["path"]
        self.assertTrue(approval_path.is_file())
        self.assertEqual(read_json(approval_path)["failed_attempt"], self.old["attempt_id"])
        with mock.patch.object(matrix_manager, "matrix", return_value=[TASK]), \
             mock.patch.object(matrix_manager, "git_identity", return_value={"commit": CODE}):
            with self.assertRaises(FileExistsError):
                matrix_manager.approve_failed_retry(self.matrix, TASK["experiment_id"])
        self.assertEqual(len(list(self.run.glob("retry_approval_abandoned-*.json"))), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
