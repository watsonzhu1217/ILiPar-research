"""Round 25-A CPU synthetic guards; no formal model or real image loading."""
import json
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "24_formal_training_engine"))
sys.path.insert(0, str(ROOT / "19_training_chain_validation"))
from engine import attempts, checkpoints as tx, environment, matrix_manager as manager  # noqa: E402
from engine.common import ProcessLock, read_json  # noqa: E402
from r19.early_stopping import EarlyStopping  # noqa: E402

TASK = {"experiment_id": "SYNTH-20261128", "model": "SyntheticTinyNet", "seed": 20261128}
CODE = {"commit": "a" * 40}
PROPOSAL = "b" * 64


def env(seed=20261128):
    return {key: "stable" for key in environment.REQUIRED} | {
        "seed": seed, "PYTHONHASHSEED": str(seed), "torch": "2.7.1+cu128",
        "cuda_runtime": "12.8", "gpu": "synthetic GPU", "driver_version": "synthetic driver",
        "dataloader_config": {"num_workers": 0}, "precision": "fp32"}


class Round25ATests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "matrix"

    def test_01_early_worker_failures_have_independent_ledger(self):
        for phase in ("import", "cuda", "manifest", "model_init", "pre_run", "post_run"):
            with self.subTest(phase=phase):
                directory = self.path / phase
                entry = attempts.start(directory, "synthetic-matrix", TASK, CODE, PROPOSAL)
                self.assertFalse((directory / "runs" / TASK["experiment_id"]).exists())
                attempts.update(directory, TASK["experiment_id"], entry["attempt_id"],
                                status="FAILED", native_returncode=1, error_phase=phase)
                self.assertEqual(manager._task_status(directory, TASK), "FAILED")
                self.assertTrue((directory / "attempts" / TASK["experiment_id"] / f"{entry['attempt_id']}.final.json").is_file())

    def test_02_retry_is_bound_once_to_failed_attempt(self):
        first = attempts.start(self.path, "synthetic-matrix", TASK, CODE, PROPOSAL)
        attempts.update(self.path, TASK["experiment_id"], first["attempt_id"], status="FAILED", native_returncode=1)
        attempts.approve_retry(self.path, TASK, CODE["commit"], PROPOSAL)
        with self.assertRaises(FileExistsError):
            attempts.approve_retry(self.path, TASK, CODE["commit"], PROPOSAL)
        with self.assertRaises(PermissionError):
            attempts.consume_retry(self.path, TASK, "wrong", PROPOSAL)
        consumed = attempts.consume_retry(self.path, TASK, CODE["commit"], PROPOSAL)
        self.assertTrue(consumed.exists())
        with self.assertRaises(FileNotFoundError):
            attempts.consume_retry(self.path, TASK, CODE["commit"], PROPOSAL)

    def test_03_manager_death_before_run_publication_is_failed_not_planned(self):
        entry = attempts.start(self.path, "synthetic-matrix", TASK, CODE, PROPOSAL)
        status, after = manager.reconcile_attempt(self.path, TASK)
        self.assertEqual((status, after["status"]), ("FAILED", "FAILED"))
        self.assertEqual(after["attempt_id"], entry["attempt_id"])

    def test_04_live_worker_lock_rejects_restart(self):
        attempts.start(self.path, "synthetic-matrix", TASK, CODE, PROPOSAL)
        with ProcessLock(self.path / "locks" / f"{TASK['experiment_id']}.lock"):
            with self.assertRaisesRegex(RuntimeError, "worker still holds"):
                manager.reconcile_attempt(self.path, TASK)

    def test_05_failed_without_run_state_has_queryable_status(self):
        entry = attempts.start(self.path, "synthetic-matrix", TASK, CODE, PROPOSAL)
        attempts.update(self.path, TASK["experiment_id"], entry["attempt_id"], status="FAILED")
        with mock.patch.object(manager, "matrix", return_value=[TASK]):
            result = manager.status(self.path)
        self.assertEqual(result["failed"], 1)

    def test_06_environment_drift_matrix_and_seed(self):
        stable = env()
        environment.compare(stable, dict(stable))
        first = environment.check_matrix(self.path, stable)
        self.assertEqual(first, environment.check_matrix(self.path, env(20261129)))
        for key, value in (("torch", "2.8"), ("cuda_runtime", "13"), ("gpu", "other"),
                           ("driver_version", "other"), ("deterministic_algorithms", False)):
            changed = dict(stable, **{key: value})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "environment mismatch"):
                environment.compare(stable, changed)
            with self.assertRaisesRegex(ValueError, "Matrix.*drift"):
                environment.check_matrix(self.path, changed)

    def test_07_early_stopping_and_best_have_distinct_epoch_semantics(self):
        stopping = EarlyStopping(patience=3, min_delta=0.01)
        self.assertTrue(stopping.update(0.5, 1)["improved"])
        result = stopping.update(0.505, 2)
        self.assertFalse(result["improved"])
        self.assertEqual((stopping.best_epoch, stopping.bad_epochs), (1, 1))
        best_metric, best_epoch = 0.505, 2  # strict Best checkpoint improvement
        restored = EarlyStopping(patience=3, min_delta=0.01)
        restored.best_score, restored.best_epoch, restored.bad_epochs = (
            stopping.best_score, stopping.best_epoch, stopping.bad_epochs)
        self.assertEqual((best_metric, best_epoch, restored.best_epoch, restored.bad_epochs), (0.505, 2, 1, 1))

    def test_08_matrix_child_failure_before_run_requires_bound_retry(self):
        class FailedChild:
            pid = 12345
            def __init__(self, *args, **kwargs):
                pass
            def wait(self):
                return 7
        gates = (mock.patch.object(manager, "git_identity", return_value=CODE),
                 mock.patch.object(manager, "authorization_gate", return_value={}),
                 mock.patch.object(manager, "matrix", return_value=[TASK]),
                 mock.patch.object(manager, "disk_budget", return_value={"sufficient": True}),
                 mock.patch.object(manager, "matrix_path", return_value=self.path),
                 mock.patch.object(manager.subprocess, "Popen", FailedChild),
                 mock.patch("engine.data_integrity.verify_train_val", return_value={"synthetic": True}))
        with gates[0], gates[1], gates[2], gates[3], gates[4], gates[5], gates[6]:
            self.assertEqual(manager.run_matrix("synthetic", Path("unused"), True), "FAILED")
            first = attempts.latest(self.path, TASK["experiment_id"])
            self.assertEqual((first["status"], first["native_returncode"], first["pid"]), ("FAILED", 7, 12345))
            self.assertEqual(manager.run_matrix("synthetic", Path("unused"), True), "FAILED")
            self.assertEqual(attempts.latest(self.path, TASK["experiment_id"])["attempt_id"], first["attempt_id"])
            manager.approve_failed_retry(self.path, TASK["experiment_id"])
            self.assertEqual(manager.run_matrix("synthetic", Path("unused"), True), "FAILED")
            self.assertNotEqual(attempts.latest(self.path, TASK["experiment_id"])["attempt_id"], first["attempt_id"])
            self.assertTrue(list((self.path / "attempts" / TASK["experiment_id"]).glob("retry_used-*.json")))

    def test_09_manager_death_after_completed_worker_skips_new_launch(self):
        entry = attempts.start(self.path, "synthetic", TASK, CODE, PROPOSAL)
        with mock.patch.object(manager, "_task_status", return_value="COMPLETE"):
            status, reconciled = manager.reconcile_attempt(self.path, TASK)
        self.assertEqual((status, reconciled["status"]), ("COMPLETE", "COMPLETE"))
        self.assertEqual(reconciled["attempt_id"], entry["attempt_id"])

    def test_10_train_val_fixture_never_parses_or_opens_test(self):
        from PIL import Image
        sys.path.insert(0, str(ROOT / "18_independent_training_pipeline"))
        from pipeline import constants
        from engine.data_integrity import verify_train_val
        root = Path(self.temp.name)
        dataset_rel, protocol_rel = "dataset", "protocol.json"
        (root / protocol_rel).write_text('{"synthetic":true}', encoding="utf-8")
        rows = []
        for split in ("train", "val"):
            for name in constants.CLASS_ORDER:
                rel = f"images/{split}/{name}/{name}.png"
                target = root / dataset_rel / rel
                target.parent.mkdir(parents=True)
                Image.new("RGB", (9, 9), (1, 2, 3)).save(target)
                with Image.open(target) as image:
                    pixel_sha = hashlib.sha256(image.tobytes()).hexdigest()
                rows.append(json.dumps({"split": split, "class": name, "identity": f"{split}:{name}",
                                        "png_rel": rel, "png_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                                        "pixel_sha256": pixel_sha}).encode() + b"\n")
        rows.append(b'{"split":"test","class":"DO_NOT_PARSE"\n')
        manifest = root / dataset_rel / "manifest.jsonl"
        manifest.write_bytes(b"".join(rows))
        patches = (mock.patch.object(constants, "DATASET_REL", dataset_rel),
                   mock.patch.object(constants, "PROTOCOL_REL", protocol_rel),
                   mock.patch.object(constants, "PROTOCOL_SHA256", hashlib.sha256((root / protocol_rel).read_bytes()).hexdigest()),
                   mock.patch.object(constants, "MANIFEST_BYTES", manifest.stat().st_size),
                   mock.patch.object(constants, "MANIFEST_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest()),
                   mock.patch.object(constants, "EXPECTED_COUNTS", {split: (1, 1, 1, 1, 1) for split in ("train", "val")}))
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            result = verify_train_val(root)
            self.assertEqual(result["train_val_png_verified"], 10)
            self.assertEqual(result["test_lines_split_only_skipped"], 1)
            self.assertFalse(result["test_png_opened"])
            (root / dataset_rel / "images/train/normal/normal.png").write_bytes(b"CORRUPT")
            with self.assertRaisesRegex(ValueError, "PNG SHA mismatch"):
                verify_train_val(root)

    def test_11_resume_environment_rejects_without_state_mutation(self):
        run = self.path / "runs" / TASK["experiment_id"]
        identity = {"experiment_id": TASK["experiment_id"], "model": "synthetic"}
        cfg = {"synthetic_only": True}
        tx.prepare_run(run, identity, cfg, env())
        before = (run / "run_state.json").read_bytes()
        tx.verify_committed_state(run, identity, cfg, expected_environment=env())
        with self.assertRaises(environment.EnvironmentDriftError):
            tx.verify_committed_state(run, identity, cfg,
                                      expected_environment=dict(env(), torch="changed"))
        self.assertEqual((run / "run_state.json").read_bytes(), before)
        from engine.worker import record_failure
        record_failure(run, environment.EnvironmentDriftError("synthetic drift"))
        self.assertEqual((run / "run_state.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
