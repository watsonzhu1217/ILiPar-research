"""Round 25-C1 path and authorization gates; synthetic/read-only only."""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUND = ROOT / "24_formal_training_engine"
sys.path.insert(0, str(ROUND))
from engine import common, matrix_manager  # noqa: E402


class ReleaseCandidateTests(unittest.TestCase):
    def test_formal_and_synthetic_output_roots_are_separate(self):
        self.assertEqual(common.OUTPUTS, ROOT / "training_runs")
        self.assertEqual(common.SYNTHETIC_OUTPUTS, ROUND / "outputs")
        self.assertEqual(matrix_manager.matrix_path("matrix_probe"), ROOT / "training_runs/matrix_probe")
        self.assertNotEqual(common.OUTPUTS, common.SYNTHETIC_OUTPUTS)
        ignored = subprocess.run(["git", "check-ignore", "-q", "training_runs/probe"], cwd=ROOT)
        self.assertEqual(ignored.returncode, 0)
        self.assertFalse((ROOT / "training_runs").exists())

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
        self.assertEqual(identity["branch"], "release/formal-training-v1")
        self.assertEqual(len(identity["commit"]), 40)
        if not identity["clean"]:
            with self.assertRaises(RuntimeError):
                common.git_identity(require_clean=True)

    def test_control_status_paths_and_no_directory_creation(self):
        script = ROUND / "scripts/matrix_control.py"
        probe = "round25c-status-probe"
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
