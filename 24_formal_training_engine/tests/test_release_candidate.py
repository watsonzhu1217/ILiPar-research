"""Round 25-C1 path and authorization gates; synthetic/read-only only."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
ROUND = ROOT / "24_formal_training_engine"
sys.path.insert(0, str(ROUND))
from engine import common, matrix_manager  # noqa: E402
from scripts import matrix_control  # noqa: E402


class ReleaseCandidateTests(unittest.TestCase):
    def test_formal_and_synthetic_output_roots_are_separate(self):
        self.assertEqual(common.OUTPUTS, ROOT / "training_runs")
        self.assertEqual(common.SYNTHETIC_OUTPUTS, ROUND / "outputs")
        probe = f"round25c_{uuid.uuid4().hex}"
        self.assertEqual(matrix_manager.matrix_path(probe), ROOT / "training_runs" / probe)
        self.assertNotEqual(common.OUTPUTS, common.SYNTHETIC_OUTPUTS)
        for relative in (f"training_runs/{probe}",
                         f"24_formal_training_engine/outputs/{probe}"):
            ignored = subprocess.run(["git", "check-ignore", "-q", relative], cwd=ROOT)
            self.assertEqual(ignored.returncode, 0, relative)

    def test_status_with_absent_or_existing_formal_root_is_read_only(self):
        with tempfile.TemporaryDirectory(prefix="round25c-path-") as temporary:
            output_root = Path(temporary) / "training_runs"
            with mock.patch.object(matrix_manager, "OUTPUTS", output_root):
                for exists in (False, True):
                    if exists:
                        output_root.mkdir()
                        sentinel = output_root / "existing-run-marker.txt"
                        sentinel.write_text("preserve", encoding="utf-8")
                    probe = f"round25c_{uuid.uuid4().hex}"
                    directory = matrix_manager.matrix_path(probe)
                    self.assertFalse(directory.exists())
                    self.assertEqual(matrix_manager.status(directory)["matrix_dir"], str(directory))
                    self.assertFalse(directory.exists())
                    self.assertEqual(output_root.exists(), exists)
                    if exists:
                        self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")
                        directory.mkdir()
                        task_marker = directory / "user-task-evidence.txt"
                        task_marker.write_text("untouched", encoding="utf-8")
                        before = task_marker.stat().st_mtime_ns
                        self.assertEqual(matrix_manager.status(directory)["matrix_dir"], str(directory))
                        self.assertEqual(task_marker.read_text(encoding="utf-8"), "untouched")
                        self.assertEqual(task_marker.stat().st_mtime_ns, before)

    def test_release_candidate_has_no_training_authorization(self):
        candidate = json.loads(common.RELEASE_IDENTITY.read_text(encoding="utf-8"))
        self.assertFalse(candidate["training_authorized"])
        self.assertNotIn("code_commit", candidate)
        self.assertIn("release/formal-training-v1", common.reviewed_branches())
        self.assertIn("main", common.reviewed_branches())
        self.assertFalse(common.policy()[0]["training_authorized"])
        with self.assertRaises(PermissionError):
            common.authorization_gate(None, True,
                code={"clean": True, "branch": "release/formal-training-v1", "commit": "a" * 40})

    def test_git_identity_requires_current_reviewed_branch_and_cleanliness(self):
        identity = common.git_identity(require_clean=False)
        self.assertIn(identity["branch"], common.reviewed_branches())
        self.assertEqual(len(identity["commit"]), 40)
        self.assertRegex(identity["commit"], r"^[0-9a-f]{40}$")
        if not identity["clean"]:
            with self.assertRaises(RuntimeError):
                common.git_identity(require_clean=True)

    def test_main_identity_synthetic_and_unreviewed_branch_rejected(self):
        with mock.patch.object(common.subprocess, "check_output",
                               side_effect=["main\n", "a" * 40 + "\n", ""]):
            identity = common.git_identity(require_clean=True)
        self.assertEqual(identity, {"branch": "main", "commit": "a" * 40, "clean": True})
        with self.assertRaises(PermissionError):
            common.authorization_gate(None, True, code=identity)
        for branch, sha, worktree in (("unreviewed/branch", "a" * 40, ""),
                                      ("main", "a" * 7, ""),
                                      ("main", "a" * 40, " M tracked.py\n")):
            with self.subTest(branch=branch, sha=sha, worktree=worktree):
                with mock.patch.object(common.subprocess, "check_output",
                                       side_effect=[branch + "\n", sha + "\n", worktree]):
                    with self.assertRaises(RuntimeError):
                        common.git_identity(require_clean=True)

    def test_control_status_paths_and_no_directory_creation(self):
        script = ROUND / "scripts/matrix_control.py"
        probe = f"round25c_{uuid.uuid4().hex}"
        self.assertFalse((ROOT / "training_runs" / probe).exists())
        self.assertFalse((ROUND / "outputs" / probe).exists())
        for synthetic, expected in ((False, ROOT / "training_runs" / probe),
                                    (True, ROUND / "outputs" / probe)):
            command = [sys.executable, "-B", str(script), "status", "--matrix-id", probe]
            if synthetic:
                command.append("--synthetic-output-root")
            result = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            value = json.loads(result.stdout.decode("gbk" if os.name == "nt" else "utf-8"))
            self.assertEqual(Path(value["matrix_dir"]), expected)
            self.assertFalse(expected.exists())

    def test_invalid_matrix_ids_rejected_before_status_or_pause(self):
        invalid_ids = ("", "../escape", r"..\escape", "/absolute", r"C:\absolute",
                       "slash/name", r"back\name", "bad space", "dot.name", "中文")
        for action in ("status", "pause"):
            for synthetic in (False, True):
                for matrix_id in invalid_ids:
                    with self.subTest(action=action, synthetic=synthetic, matrix_id=matrix_id):
                        with (mock.patch.object(matrix_control, "status") as status,
                              mock.patch.object(matrix_control, "request_pause") as pause):
                            arguments = [action, "--matrix-id", matrix_id]
                            if synthetic:
                                arguments.append("--synthetic-output-root")
                            with self.assertRaises(ValueError):
                                matrix_control.main(arguments)
                            status.assert_not_called()
                            pause.assert_not_called()

    def test_background_script_uses_formal_root(self):
        script = (ROUND / "scripts/start_matrix_background.ps1").read_text(encoding="utf-8")
        self.assertIn("training_runs", script)
        self.assertNotIn("('outputs\\' + $MatrixId)", script)

    def test_matrix_model_and_seed_identity(self):
        tasks = common.matrix()
        self.assertEqual(len(tasks), 39)
        self.assertEqual(len({row["experiment_id"] for row in tasks}), 39)
        self.assertEqual(len({row["model"] for row in tasks}), 13)
        self.assertEqual({row["seed"] for row in tasks}, {20261128, 20261129, 20261130})


if __name__ == "__main__":
    unittest.main(verbosity=2)
