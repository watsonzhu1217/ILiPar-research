"""Round 25-A.1 synthetic-only real-process and immutable-checkpoint tests."""
import hashlib
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "24_formal_training_engine"), str(ROOT / "19_training_chain_validation")]
from engine import attempts, checkpoints as tx, environment, matrix_manager as manager  # noqa: E402
from engine.common import ProcessLock, digest, read_json, sha  # noqa: E402
from r19.early_stopping import EarlyStopping  # noqa: E402

TASK = {"experiment_id": "SYNTH-20261128", "model": "SyntheticTinyNet", "seed": 20261128}
CODE = {"commit": "a" * 40}
PROPOSAL = "b" * 64
HERE = Path(__file__).resolve().parent


def wait_for(path, timeout=12):
    deadline = time.monotonic() + timeout
    while not path.exists():
        stale = Path(str(path).replace(".acquired", ".stale"))
        if path.name.endswith(".acquired") and stale.exists():
            diagnostic = Path(str(path).replace(".acquired", ".diagnostic.json"))
            raise AssertionError(diagnostic.read_text(encoding="utf-8") if diagnostic.exists() else "stale")
        if time.monotonic() >= deadline:
            raise TimeoutError(path)
        time.sleep(0.01)


class AttemptProcessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "matrix"
        self.children = []
        self.addCleanup(self.stop_children)

    def stop_children(self):
        for child in self.children:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    def spawn(self, prefix, attempt_id):
        cmd = [sys.executable, "-B", str(HERE / "synthetic_attempt_worker.py"),
               "--matrix", str(self.directory), "--experiment", TASK["experiment_id"],
               "--attempt", attempt_id, "--code", CODE["commit"],
               "--proposal", PROPOSAL, "--prefix", str(prefix)]
        child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.children.append(child)
        wait_for(Path(str(prefix) + ".ready"))
        return child

    @staticmethod
    def signal(prefix, phase):
        Path(str(prefix) + "." + phase).touch(exist_ok=False)

    def start(self):
        return attempts.start(self.directory, "synthetic", TASK, CODE, PROPOSAL)

    def assert_exit(self, child, expected):
        out, err = child.communicate(timeout=15)
        self.assertEqual(child.returncode, expected, (out, err))

    def test_A_live_worker_owns_lock_and_manager_must_not_fail_it(self):
        entry = self.start()
        prefix = self.directory / "A"
        child = self.spawn(prefix, entry["attempt_id"])
        attempts.update(self.directory, TASK["experiment_id"], entry["attempt_id"],
                        pid=child.pid, launch_committed=True)
        self.signal(prefix, "go")
        wait_for(Path(str(prefix) + ".acquired"))
        with self.assertRaisesRegex(RuntimeError, "still holds task lock"):
            manager.reconcile_attempt(self.directory, TASK)
        self.assertEqual(attempts.latest(self.directory, TASK["experiment_id"])["status"], "RUNNING")
        self.signal(prefix, "release")
        self.assert_exit(child, 0)

    def test_B_stale_worker_cannot_execute_after_failed_mark(self):
        with ProcessLock(manager._task_lock(self.directory, TASK)):
            entry = self.start()
            prefix = self.directory / "B"
            child = self.spawn(prefix, entry["attempt_id"])
            attempts.update(self.directory, TASK["experiment_id"], entry["attempt_id"],
                            pid=child.pid, launch_committed=True)
            attempts.update(self.directory, TASK["experiment_id"], entry["attempt_id"], status="FAILED")
            self.signal(prefix, "go")
        self.assert_exit(child, 12)
        self.assertTrue(Path(str(prefix) + ".stale").is_file())
        self.assertFalse(Path(str(prefix) + ".executed").exists())

    def _crash_phase(self, phase):
        prefix = self.directory / phase
        command = [sys.executable, "-B", str(HERE / "synthetic_attempt_launcher.py"),
                   "--matrix", str(self.directory), "--prefix", str(prefix), "--phase", phase]
        launcher = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.children.append(launcher)
        out, err = launcher.communicate(timeout=15)
        self.assertEqual(launcher.returncode, 77, (out, err))
        self.assertTrue(Path(str(prefix) + ".launcher_crash").is_file())
        status, entry = manager.reconcile_attempt(self.directory, TASK)
        self.assertEqual((status, entry["status"]), ("FAILED", "FAILED"))
        self.signal(prefix, "go")
        wait_for(Path(str(prefix) + ".stale"))
        if os.name == "nt":
            pid = int((self.directory / "child.pid").read_text(encoding="ascii"))
            handle = ctypes.windll.kernel32.OpenProcess(0x00100000, False, pid)
            if handle:
                try:
                    self.assertEqual(ctypes.windll.kernel32.WaitForSingleObject(handle, 15000), 0)
                finally:
                    ctypes.windll.kernel32.CloseHandle(handle)
        self.assertFalse(Path(str(prefix) + ".executed").exists())
        self.assertEqual(entry["pid"] is None, phase == "before_pid")

    def test_C_crash_after_popen_before_pid_publication(self):
        self._crash_phase("before_pid")

    def test_D_crash_after_pid_before_lock_release(self):
        self._crash_phase("after_pid")

    def test_C_uncommitted_launch_exits_even_without_manager_recovery(self):
        prefix = self.directory / "C_uncommitted"
        launcher = subprocess.Popen([sys.executable, "-B", str(HERE / "synthetic_attempt_launcher.py"),
                                     "--matrix", str(self.directory), "--prefix", str(prefix),
                                     "--phase", "before_pid"],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.children.append(launcher)
        out, err = launcher.communicate(timeout=15)
        self.assertEqual(launcher.returncode, 77, (out, err))
        self.signal(prefix, "go")
        wait_for(Path(str(prefix) + ".stale"))
        self.assertFalse(Path(str(prefix) + ".executed").exists())
        if os.name == "nt":
            pid = int((self.directory / "child.pid").read_text(encoding="ascii"))
            handle = ctypes.windll.kernel32.OpenProcess(0x00100000, False, pid)
            if handle:
                try:
                    self.assertEqual(ctypes.windll.kernel32.WaitForSingleObject(handle, 15000), 0)
                finally:
                    ctypes.windll.kernel32.CloseHandle(handle)

    def test_E_normal_handoff_runs_only_valid_worker(self):
        with ProcessLock(manager._task_lock(self.directory, TASK)):
            entry = self.start()
            prefix = self.directory / "E"
            child = self.spawn(prefix, entry["attempt_id"])
            attempts.update(self.directory, TASK["experiment_id"], entry["attempt_id"],
                            pid=child.pid, launch_committed=True)
            self.signal(prefix, "go")
        wait_for(Path(str(prefix) + ".acquired"))
        self.signal(prefix, "release")
        self.assert_exit(child, 0)
        self.assertTrue(Path(str(prefix) + ".executed").is_file())

    def test_F_old_and_new_waiters_only_latest_executes(self):
        with ProcessLock(manager._task_lock(self.directory, TASK)):
            old = self.start()
            old_prefix = self.directory / "F_old"
            old_child = self.spawn(old_prefix, old["attempt_id"])
            attempts.update(self.directory, TASK["experiment_id"], old["attempt_id"],
                            pid=old_child.pid, launch_committed=True)
            attempts.update(self.directory, TASK["experiment_id"], old["attempt_id"], status="FAILED")
            new = self.start()
            new_prefix = self.directory / "F_new"
            new_child = self.spawn(new_prefix, new["attempt_id"])
            attempts.update(self.directory, TASK["experiment_id"], new["attempt_id"],
                            pid=new_child.pid, launch_committed=True)
            self.signal(old_prefix, "go")
            self.signal(new_prefix, "go")
        wait_for(Path(str(new_prefix) + ".acquired"))
        self.signal(new_prefix, "release")
        self.assert_exit(new_child, 0)
        self.assert_exit(old_child, 12)
        self.assertFalse(Path(str(old_prefix) + ".executed").exists())
        self.assertTrue(Path(str(new_prefix) + ".executed").is_file())

    def test_worker_identity_rejects_code_proposal_and_experiment_mismatch(self):
        entry = self.start()
        attempts.update(self.directory, TASK["experiment_id"], entry["attempt_id"],
                        pid=os.getpid(), launch_committed=True)
        for exp, code, proposal in ((TASK["experiment_id"], "c" * 40, PROPOSAL),
                                    (TASK["experiment_id"], CODE["commit"], "d" * 64),
                                    ("OTHER", CODE["commit"], PROPOSAL)):
            with self.subTest(experiment=exp, code=code, proposal=proposal):
                with self.assertRaises(attempts.StaleAttemptError):
                    attempts.worker_lock(self.directory, exp, entry["attempt_id"], code, proposal, timeout=1)


class StateAndCheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "matrix"
        self.run = self.directory / "runs" / TASK["experiment_id"]
        self.identity = {"experiment_id": TASK["experiment_id"], "model": "synthetic"}
        self.config = {"synthetic_only": True}
        self.env = {key: "stable" for key in environment.REQUIRED} | {
            "seed": TASK["seed"], "PYTHONHASHSEED": str(TASK["seed"]),
            "torch": "2.7.1+cu128", "cuda_runtime": "12.8", "gpu": "synthetic GPU",
            "driver_version": "synthetic driver"}

    def prepare_epoch(self, scores):
        import torch
        state = tx.prepare_run(self.run, self.identity, self.config, self.env)
        stopping = EarlyStopping(6, min_delta=0.01)
        for epoch, score in enumerate(scores, 1):
            result = stopping.update(score, epoch)
            best = state["best_metric"] is None or score > state["best_metric"]
            best_epoch = epoch if best else state["best_epoch"]
            best_metric = score if best else state["best_metric"]
            common = {"format": tx.FORMAT, "identity": self.identity,
                      "training_config": self.config, "training_config_sha256": digest(self.config),
                      "environment": self.env, "model_state_dict": {"weight": torch.tensor([float(epoch)])},
                      "completed_epoch": epoch, "best_epoch": best_epoch, "best_metric": best_metric}
            last = dict(common, kind="last", optimizer_state_dict={}, scheduler_state_dict={},
                        early_stopping={"best_score": result["best_score"], "best_epoch": result["best_epoch"],
                                        "bad_epochs": result["bad_epochs"], "min_delta": stopping.min_delta},
                        rng_state={"python": None, "numpy": None, "torch_cpu": torch.get_rng_state(),
                                   "torch_cuda": [], "dataloader_generator": torch.get_rng_state()})
            best_payload = dict(common, kind="best") if best else None
            state = tx.commit_epoch(self.run, self.identity, self.config, state, last,
                                    {"epoch": epoch, "val_macro_f1": score}, best_payload=best_payload)
        return state

    def test_effective_failed_over_historical_interrupted_and_paused(self):
        for historical in ("INTERRUPTED", "PAUSED"):
            with self.subTest(historical=historical):
                run = self.directory / historical / "runs" / TASK["experiment_id"]
                tx.prepare_run(run, self.identity, self.config, self.env)
                tx.set_status(run, historical)
                directory = run.parents[1]
                entry = attempts.start(directory, "synthetic", TASK, CODE, PROPOSAL)
                attempts.update(directory, TASK["experiment_id"], entry["attempt_id"],
                                status="FAILED", error_type="EnvironmentDriftError")
                self.assertEqual(manager._historical_run_status(directory, TASK), historical)
                self.assertEqual(manager._task_status(directory, TASK), "FAILED")
                with mock.patch.object(manager, "matrix", return_value=[TASK]):
                    self.assertEqual(manager.status(directory)["failed"], 1)

    def test_historical_pause_and_failure_visible_before_attempt_finalization(self):
        tx.prepare_run(self.run, self.identity, self.config, self.env)
        entry = attempts.start(self.directory, "synthetic", TASK, CODE, PROPOSAL)
        tx.set_status(self.run, "PAUSED")
        self.assertEqual(manager._task_status(self.directory, TASK), "PAUSED")
        tx.set_status(self.run, "FAILED")
        self.assertEqual(manager._task_status(self.directory, TASK), "FAILED")
        self.assertEqual(attempts.latest(self.directory, TASK["experiment_id"])["attempt_id"], entry["attempt_id"])

    def test_last_checkpoint_environment_drift_preserves_artifacts(self):
        state = self.prepare_epoch([0.5])
        run_state_bytes = (self.run / "run_state.json").read_bytes()
        head_path = self.run / state["head_commit"]["path"]
        last_path = self.run / state["last_refs"][-1]["path"]
        immutable = {str(p): sha(p) for p in (head_path, last_path)}
        tx.verify_committed_state(self.run, self.identity, self.config, expected_environment=self.env)
        for key, changed in (("torch", "2.8"), ("cuda_runtime", "13.0"),
                             ("gpu", "different GPU"), ("driver_version", "different driver")):
            with self.subTest(key=key), self.assertRaises(environment.EnvironmentDriftError):
                tx.verify_committed_state(self.run, self.identity, self.config,
                                          expected_environment=dict(self.env, **{key: changed}))
            self.assertEqual((self.run / "run_state.json").read_bytes(), run_state_bytes)
            self.assertEqual({str(p): sha(p) for p in (head_path, last_path)}, immutable)

    def test_bound_approval_and_matching_environment_allow_synthetic_resume(self):
        state = self.prepare_epoch([0.5])
        tx.set_status(self.run, "INTERRUPTED")
        original_last = sha(self.run / state["last_refs"][-1]["path"])
        entry = attempts.start(self.directory, "synthetic", TASK, CODE, PROPOSAL)
        attempts.update(self.directory, TASK["experiment_id"], entry["attempt_id"],
                        status="FAILED", error_type="EnvironmentDriftError")
        attempts.approve_retry(self.directory, TASK, CODE["commit"], PROPOSAL)
        self.assertTrue(attempts.consume_retry(self.directory, TASK, CODE["commit"], PROPOSAL).is_file())
        restored, payload = tx.verify_committed_state(self.run, self.identity, self.config,
                                                        expected_environment=self.env)
        self.assertEqual((restored["completed_epoch"], payload["completed_epoch"]), (1, 1))
        self.assertEqual(sha(self.run / state["last_refs"][-1]["path"]), original_last)

    def test_best_and_early_stopping_independent_real_commits(self):
        state = self.prepare_epoch([0.5, 0.52, 0.525, 0.525, 0.51])
        verified, payload = tx.verify_committed_state(self.run, self.identity, self.config,
                                                        expected_environment=self.env)
        self.assertEqual(verified["completed_epoch"], 5)
        self.assertEqual((verified["best_epoch"], verified["best_metric"]), (3, 0.525))
        self.assertEqual((payload["early_stopping"]["best_epoch"],
                          payload["early_stopping"]["bad_epochs"]), (2, 3))
        self.assertEqual(len(list((self.run / "checkpoints").glob("best-*.pt"))), 1)
        self.assertEqual(len(list((self.run / "checkpoints").glob("last-*.pt"))), 2)

    def test_environment_failure_requires_bound_approval_without_run_mutation(self):
        tx.prepare_run(self.run, self.identity, self.config, self.env)
        tx.set_status(self.run, "INTERRUPTED")
        before = (self.run / "run_state.json").read_bytes()
        entry = attempts.start(self.directory, "synthetic", TASK, CODE, PROPOSAL)
        attempts.update(self.directory, TASK["experiment_id"], entry["attempt_id"],
                        status="FAILED", error_type="EnvironmentDriftError")
        gates = (mock.patch.object(manager, "git_identity", return_value=CODE),
                 mock.patch.object(manager, "authorization_gate", return_value={}),
                 mock.patch.object(manager, "matrix", return_value=[TASK]),
                 mock.patch.object(manager, "disk_budget", return_value={"sufficient": True}),
                 mock.patch.object(manager, "matrix_path", return_value=self.directory),
                 mock.patch("engine.data_integrity.verify_train_val", return_value={"synthetic": True}))
        with gates[0], gates[1], gates[2], gates[3], gates[4], gates[5]:
            self.assertEqual(manager.run_matrix("synthetic", Path("unused"), True), "FAILED")
            self.assertEqual((self.run / "run_state.json").read_bytes(), before)
            attempts.approve_retry(self.directory, TASK, "wrong-code", PROPOSAL)
            with self.assertRaises(PermissionError):
                manager.run_matrix("synthetic", Path("unused"), True)
            self.assertEqual((self.run / "run_state.json").read_bytes(), before)

    def test_reconcile_preserves_run_until_environment_checked(self):
        tx.prepare_run(self.run, self.identity, self.config, self.env)
        tx.set_status(self.run, "RUNNING")
        before = (self.run / "run_state.json").read_bytes()
        attempts.start(self.directory, "synthetic", TASK, CODE, PROPOSAL)
        status, entry = manager.reconcile_attempt(self.directory, TASK)
        self.assertEqual((status, entry["status"]), ("INTERRUPTED", "INTERRUPTED"))
        self.assertEqual((self.run / "run_state.json").read_bytes(), before)


class DirectoryIntegrityTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        sys.path.insert(0, str(ROOT / "18_independent_training_pipeline"))
        from pipeline import constants
        self.constants = constants
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "dataset"
        protocol = self.root / "protocol.json"
        protocol.write_text('{"synthetic":true}', encoding="utf-8")
        rows = []
        for split in ("train", "val"):
            for name in constants.CLASS_ORDER:
                rel = f"images/{split}/{name}/{name}.png"
                png = self.dataset / rel
                png.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (9, 9), (1, 2, 3)).save(png)
                with Image.open(png) as image:
                    pixel_sha = hashlib.sha256(image.tobytes()).hexdigest()
                rows.append(json.dumps({"split": split, "class": name, "identity": f"{split}:{name}",
                                        "png_rel": rel, "png_sha256": sha(png),
                                        "pixel_sha256": pixel_sha}).encode() + b"\n")
        rows.append(b'{"split":"test","class":"DO_NOT_PARSE"\n')
        manifest = self.dataset / "manifest.jsonl"
        manifest.write_bytes(b"".join(rows))
        patches = (mock.patch.object(constants, "DATASET_REL", "dataset"),
                   mock.patch.object(constants, "PROTOCOL_REL", "protocol.json"),
                   mock.patch.object(constants, "PROTOCOL_SHA256", sha(protocol)),
                   mock.patch.object(constants, "MANIFEST_BYTES", manifest.stat().st_size),
                   mock.patch.object(constants, "MANIFEST_SHA256", sha(manifest)),
                   mock.patch.object(constants, "EXPECTED_COUNTS", {split: (1, 1, 1, 1, 1)
                                                                  for split in ("train", "val")}))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def verify(self):
        from engine.data_integrity import verify_train_val
        return verify_train_val(self.root)

    def test_exact_five_classes(self):
        self.assertEqual(self.verify()["train_val_png_verified"], 10)

    def test_extra_unknown_class_directory_rejected(self):
        (self.dataset / "images/train/unknown").mkdir()
        with self.assertRaisesRegex(ValueError, "Wrong Train/Val class directories"):
            self.verify()

    def test_missing_class_directory_rejected(self):
        (self.dataset / "images/train/normal").rename(self.dataset / "images/train/missing")
        with self.assertRaisesRegex(ValueError, "Wrong Train/Val class directories"):
            self.verify()

    def test_wrong_class_directory_rejected(self):
        (self.dataset / "images/val/dos").rename(self.dataset / "images/val/wrong")
        with self.assertRaisesRegex(ValueError, "Wrong Train/Val class directories"):
            self.verify()

    def test_extra_png_rejected(self):
        extra = self.dataset / "images/val/normal/extra.png"
        extra.write_bytes((self.dataset / "images/val/normal/normal.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "Extra Train/Val file"):
            self.verify()

    def test_manifest_wrong_directory_rejected(self):
        manifest = self.dataset / "manifest.jsonl"
        raw = manifest.read_bytes().replace(b'images/train/normal/normal.png',
                                            b'images/train/dos/normal.png')
        manifest.write_bytes(raw)
        with mock.patch.object(self.constants, "MANIFEST_BYTES", len(raw)), \
             mock.patch.object(self.constants, "MANIFEST_SHA256", sha(manifest)):
            with self.assertRaisesRegex(ValueError, "Missing or misplaced"):
                self.verify()


if __name__ == "__main__":
    unittest.main(verbosity=2)
