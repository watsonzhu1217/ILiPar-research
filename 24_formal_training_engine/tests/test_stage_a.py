"""CPU-only synthetic Stage A checks. No real loader, Test access or official optimizer."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

ROUND = Path(__file__).resolve().parents[1]
ROOT = ROUND.parent
sys.path.insert(0, str(ROUND))
sys.path.insert(0, str(ROOT / "20_training_protocol_hardening"))
from engine import checkpoints as tx  # noqa: E402
from engine import common  # noqa: E402
from engine import matrix_manager as manager  # noqa: E402
from r20.reproducibility import capture_rng, restore_rng  # noqa: E402


class StageATests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "synthetic-run"
        self.identity = {"experiment_id": "SYNTHETIC-TINY", "model": "SyntheticTinyNet",
                         "seed": 7, "git_commit": "0" * 40, "test_pixel_access": False}
        self.config = {"synthetic_only": True, "max_epochs": 3, "seed": 7}
        self.environment = {"device": "cpu", "torch": str(torch.__version__)}
        self.model = nn.Linear(3, 5)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="max")
        self.generator = torch.Generator().manual_seed(7)

    def payload(self, epoch=1, score=0.5, best_epoch=None, bad_epochs=0):
        best_epoch = epoch if best_epoch is None else best_epoch
        x = torch.randn((2, 3), generator=self.generator)
        y = torch.tensor([0, 1])
        self.optimizer.zero_grad(set_to_none=True)
        nn.CrossEntropyLoss()(self.model(x), y).backward()
        self.optimizer.step()  # Tiny CPU synthetic model only.
        self.scheduler.step(score)
        return {"format": tx.FORMAT, "kind": "last", "identity": self.identity,
                "training_config": self.config, "training_config_sha256": common.digest(self.config),
                "environment": self.environment,
                "model_state_dict": copy.deepcopy(self.model.state_dict()),
                "optimizer_state_dict": copy.deepcopy(self.optimizer.state_dict()),
                "scheduler_state_dict": copy.deepcopy(self.scheduler.state_dict()),
                "early_stopping": {"best_epoch": best_epoch, "best_score": score,
                                   "bad_epochs": bad_epochs, "patience": 8, "min_delta": 0.0001},
                "rng_state": capture_rng(self.generator), "completed_epoch": epoch,
                "best_epoch": best_epoch, "best_metric": score}

    @staticmethod
    def best(last):
        return {key: last[key] for key in ("format", "identity", "training_config", "training_config_sha256",
                                           "environment", "model_state_dict", "completed_epoch", "best_epoch",
                                           "best_metric")} | {"kind": "best"}

    def start(self):
        return tx.prepare_run(self.directory, self.identity, self.config, self.environment)

    def commit(self, state, epoch, score, *, best=True, fail_after=None, best_epoch=None, bad_epochs=0):
        last = self.payload(epoch, score if best else state["best_metric"], best_epoch, bad_epochs)
        row = {"epoch": epoch, "val_macro_f1": score, "train": {"samples": 2}, "val": {"samples": 2}}
        return tx.commit_epoch(self.directory, self.identity, self.config, state, last, row,
                               best_payload=self.best(last) if best else None, fail_after=fail_after)

    def test_policy_remains_unauthorized(self):
        cfg, proposal = common.policy()
        self.assertFalse(cfg["training_authorized"])
        self.assertFalse(proposal["training_authorized"])
        self.assertEqual(proposal["status"], "PROPOSAL_ONLY")

    def test_matrix_has_39_unique_serial_tasks(self):
        tasks = common.matrix()
        self.assertEqual(len(tasks), 39)
        self.assertEqual(len({x["experiment_id"] for x in tasks}), 39)
        self.assertEqual({x["seed"] for x in tasks}, {20261128, 20261129, 20261130})
        self.assertEqual(len({x["model"] for x in tasks}), 13)
        self.assertEqual(sum(x["model"] == "IDWPar_100" for x in tasks), 3)

    def test_c2_c4_pairing_direct_initialization_for_three_seeds(self):
        from engine.worker import _make_model
        tasks = common.matrix()
        for name in ("IDWPar_100", "IDWPar_100_SB", "ISTPar_100", "ISTPar_100_LSTM"):
            for task in (x for x in tasks if x["model"] == name):
                _, initial_sha, pair = _make_model(task)
                self.assertEqual(pair["direct_treatment_state_sha256"], pair["paired_treatment_state_sha256"])
                self.assertEqual(pair["data_order_seed"], task["seed"])
                self.assertEqual(pair["training_config_sha256"], task["training_config_sha256"])
                if name.endswith(("_SB", "_LSTM")):
                    self.assertEqual(initial_sha, pair["control_state_sha256"])
                else:
                    self.assertEqual(initial_sha, pair["paired_treatment_state_sha256"])

    def test_authorization_missing_or_confirmation_missing_rejected(self):
        with self.assertRaises(PermissionError):
            common.authorization_gate(None, False)
        with self.assertRaises(PermissionError):
            common.authorization_gate(None, True, code={"clean": True, "branch": common.BRANCH, "commit": "a" * 40})

    def test_direct_worker_function_cannot_bypass_authorization(self):
        from engine import worker
        fake_code = {"clean": True, "branch": common.BRANCH, "commit": "a" * 40}
        with mock.patch.object(worker, "git_identity", return_value=fake_code):
            with self.assertRaises(PermissionError):
                worker.run_task(common.matrix()[0], fake_code, Path(self.temp.name),
                                authorization_path=None, confirmation=False)

    def test_forged_authorization_sha_rejected(self):
        path = Path(self.temp.name) / "authorization.json"
        common.write_new_json(path, {"scope": "ROUND24_FORMAL_TRAINING", "status": "APPROVED",
                                     "training_authorized": True, "training_config_sha256": "0" * 64,
                                     "code_commit": "a" * 40, "branch": common.BRANCH, "authorized_by": "synthetic"})
        with self.assertRaises(PermissionError):
            common.authorization_gate(path, True, code={"clean": True, "branch": common.BRANCH, "commit": "a" * 40})

    def test_authorization_code_sha_mismatch_rejected(self):
        path = Path(self.temp.name) / "authorization.json"
        common.write_new_json(path, {"scope": "ROUND24_FORMAL_TRAINING", "status": "APPROVED",
                                     "training_authorized": True,
                                     "training_config_sha256": common.policy()[0]["proposal_sha256"],
                                     "code_commit": "b" * 40, "branch": common.BRANCH,
                                     "authorized_by": "synthetic"})
        with self.assertRaises(PermissionError):
            common.authorization_gate(path, True, code={"clean": True, "branch": common.BRANCH, "commit": "a" * 40})

    def test_policy_mutation_rejected(self):
        path = Path(self.temp.name) / "mutated_policy.json"
        cfg = common.read_json(common.POLICY_PATH)
        cfg["training_authorized"] = True
        common.write_new_json(path, cfg)
        with mock.patch.object(common, "POLICY_PATH", path):
            with self.assertRaises(PermissionError):
                common.policy()

    def test_atomic_checkpoint_and_safe_sha_load(self):
        payload = self.payload()
        path = Path(self.temp.name) / "last.pt"
        saved = tx.save_checkpoint(path, payload, self.identity, "last")
        loaded = tx.load_checkpoint(path, saved["sha256"], self.identity, "last")
        self.assertEqual(loaded["completed_epoch"], 1)
        self.assertEqual(saved["bytes"], path.stat().st_size)
        with self.assertRaises(FileExistsError):
            tx.save_checkpoint(path, payload, self.identity, "last")
        with self.assertRaises(ValueError):
            tx.load_checkpoint(path, "0" * 64, self.identity, "last")

    def test_checkpoint_identity_and_config_rejection(self):
        payload = self.payload()
        path = Path(self.temp.name) / "last.pt"
        saved = tx.save_checkpoint(path, payload, self.identity, "last")
        with self.assertRaises(ValueError):
            tx.load_checkpoint(path, saved["sha256"], {"experiment_id": "wrong"}, "last")
        payload["training_config"]["seed"] = 8
        with self.assertRaises(ValueError):
            tx.save_checkpoint(Path(self.temp.name) / "bad.pt", payload, self.identity, "last")

    def test_adam_scheduler_rng_and_early_stop_restore(self):
        payload = self.payload()
        path = Path(self.temp.name) / "last.pt"
        saved = tx.save_checkpoint(path, payload, self.identity, "last")
        loaded = tx.load_checkpoint(path, saved["sha256"], self.identity, "last")
        new_model = nn.Linear(3, 5)
        new_model.load_state_dict(loaded["model_state_dict"], strict=True)
        new_optimizer = torch.optim.Adam(new_model.parameters(), lr=0.01)
        new_optimizer.load_state_dict(loaded["optimizer_state_dict"])
        new_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(new_optimizer, mode="max")
        new_scheduler.load_state_dict(loaded["scheduler_state_dict"])
        self.assertTrue(new_optimizer.state)
        self.assertEqual(new_scheduler.state_dict(), self.scheduler.state_dict())
        self.assertEqual(loaded["early_stopping"]["best_epoch"], 1)
        self.assertEqual(loaded["early_stopping"]["bad_epochs"], 0)
        new_generator = torch.Generator().manual_seed(999)
        restore_rng(loaded["rng_state"], new_generator)
        self.assertTrue(torch.equal(new_generator.get_state(), loaded["rng_state"]["dataloader_generator"]))
        self.assertTrue(torch.equal(torch.get_rng_state(), loaded["rng_state"]["torch_cpu"]))

    def test_cross_process_safe_load_cpu_synthetic(self):
        payload = self.payload()
        path = Path(self.temp.name) / "last.pt"
        saved = tx.save_checkpoint(path, payload, self.identity, "last")
        script = ("import sys,json,torch; from pathlib import Path; "
                  "sys.path.insert(0,sys.argv[3]); from engine.checkpoints import load_checkpoint; "
                  "p=load_checkpoint(Path(sys.argv[1]),sys.argv[2],json.loads(sys.argv[4]),'last'); "
                  "m=torch.nn.Linear(3,5); m.load_state_dict(p['model_state_dict'],strict=True); "
                  "o=torch.optim.Adam(m.parameters()); o.load_state_dict(p['optimizer_state_dict']); "
                  "assert o.state and p['completed_epoch']==1; print('CROSS_PROCESS_PASS')")
        child = subprocess.run([sys.executable, "-B", "-c", script, str(path), saved["sha256"],
                                str(ROUND), json.dumps(self.identity)], capture_output=True, text=True, timeout=30)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertIn("CROSS_PROCESS_PASS", child.stdout)

    def test_epoch_transaction_recovery_ignores_orphan_last(self):
        state = self.start()
        with self.assertRaises(RuntimeError):
            self.commit(state, 1, 0.5, fail_after="last")
        observed, last = tx.verify_committed_state(self.directory, self.identity, self.config)
        self.assertEqual(observed["completed_epoch"], 0)
        self.assertIsNone(last)
        self.assertTrue(list((self.directory / "checkpoints").glob("last-*.pt")))
        state = self.commit(state, 1, 0.5)
        self.assertEqual(tx.verify_committed_state(self.directory, self.identity, self.config)[0]["completed_epoch"], 1)

    def test_epoch_commit_file_without_state_is_uncommitted(self):
        state = self.start()
        with self.assertRaises(RuntimeError):
            self.commit(state, 1, 0.5, fail_after="commit_record")
        self.assertTrue(list(self.directory.glob("*.commit.json")))
        self.assertEqual(tx.verify_committed_state(self.directory, self.identity, self.config)[0]["completed_epoch"], 0)

    def test_two_last_current_best_and_strict_improvement(self):
        state = self.start()
        state = self.commit(state, 1, 0.5)
        old_best = state["best_ref"]
        state = self.commit(state, 2, 0.4, best=False, best_epoch=1, bad_epochs=1)
        self.assertEqual(state["best_ref"], old_best)
        state = self.commit(state, 3, 0.6)
        self.assertEqual(len(state["last_refs"]), 2)
        self.assertEqual(len(list((self.directory / "checkpoints").glob("last-*.pt"))), 2)
        self.assertEqual(len(list((self.directory / "checkpoints").glob("best-*.pt"))), 1)
        self.assertEqual(state["best_epoch"], 3)
        self.assertEqual(tx.verify_committed_state(self.directory, self.identity, self.config)[0]["completed_epoch"], 3)

    def test_incomplete_removed_only_after_verified_complete(self):
        state = self.start()
        self.assertTrue((self.directory / "INCOMPLETE").exists())
        state = self.commit(state, 1, 0.5)
        marker = tx.mark_complete(self.directory, self.identity, self.config)
        self.assertEqual(marker["status"], "COMPLETE")
        self.assertFalse((self.directory / "INCOMPLETE").exists())
        self.assertTrue(tx.reconcile_complete(self.directory, self.identity, self.config))

    def test_corrupt_last_rejects_completion(self):
        state = self.start()
        state = self.commit(state, 1, 0.5)
        with (self.directory / state["last_refs"][-1]["path"]).open("ab") as stream:
            stream.write(b"corruption")
        with self.assertRaises(ValueError):
            tx.mark_complete(self.directory, self.identity, self.config)
        self.assertTrue((self.directory / "INCOMPLETE").exists())

    def test_run_meta_mutation_rejects_resume(self):
        state = self.start()
        state = self.commit(state, 1, 0.5)
        path = self.directory / "run_meta.json"
        meta = common.read_json(path)
        meta["environment"]["torch"] = "different"
        common.replace_json(path, meta)
        with self.assertRaises(ValueError):
            tx.verify_committed_state(self.directory, self.identity, self.config)

    def test_pause_request_and_status(self):
        matrix_dir = Path(self.temp.name) / "matrix"
        manager.request_pause(matrix_dir)
        self.assertTrue((matrix_dir / "PAUSE.request").is_file())
        self.assertTrue(manager.status(matrix_dir)["pause_requested"])

    def test_resume_request_requires_idle_locks_and_clears_pause(self):
        matrix_dir = Path(self.temp.name) / "matrix"
        manager.request_pause(matrix_dir)
        with mock.patch.object(manager, "git_identity", return_value={"clean": True, "branch": common.BRANCH, "commit": "a" * 40}), (
             mock.patch.object(manager, "authorization_gate", return_value={"status": "APPROVED"})):
            self.assertEqual(manager.resume_request(matrix_dir, None, True), "READY_TO_RELAUNCH")
        self.assertFalse((matrix_dir / "PAUSE.request").exists())

    def test_matrix_meta_config_change_rejected(self):
        matrix_dir = Path(self.temp.name) / "matrix"
        matrix_dir.mkdir()
        tasks = common.matrix()
        code = {"branch": common.BRANCH, "commit": "a" * 40, "clean": True}
        manager._validate_matrix_meta(matrix_dir, tasks, code, common.policy()[0]["proposal_sha256"])
        with self.assertRaises(ValueError):
            manager._validate_matrix_meta(matrix_dir, tasks[:-1], code, common.policy()[0]["proposal_sha256"])

    def test_duplicate_process_lock_rejected(self):
        path = Path(self.temp.name) / "process.lock"
        with common.ProcessLock(path):
            with self.assertRaises(RuntimeError):
                with common.ProcessLock(path):
                    pass
        with common.ProcessLock(path):
            pass

    def test_stale_running_becomes_interrupted(self):
        task = common.matrix()[0]
        matrix_dir = Path(self.temp.name) / "matrix"
        run_dir = matrix_dir / "runs" / task["experiment_id"]
        run_dir.mkdir(parents=True)
        common.write_new_json(run_dir / "run_state.json", {"status": "RUNNING", "completed_epoch": 0})
        self.assertTrue(manager.recover_stale_running(matrix_dir, task))
        self.assertEqual(common.read_json(run_dir / "run_state.json")["status"], "INTERRUPTED")

    def test_complete_task_recognized_for_skip(self):
        task = common.matrix()[0]
        matrix_dir = Path(self.temp.name) / "matrix"
        run_dir = matrix_dir / "runs" / task["experiment_id"]
        state = tx.prepare_run(run_dir, self.identity, self.config, self.environment)
        self.directory = run_dir
        state = self.commit(state, 1, 0.5)
        tx.mark_complete(run_dir, self.identity, self.config)
        self.assertEqual(manager._task_status(matrix_dir, task), "COMPLETE")

    def test_completion_marker_crash_window_reconciles(self):
        task = common.matrix()[0]
        matrix_dir = Path(self.temp.name) / "matrix"
        run_dir = matrix_dir / "runs" / task["experiment_id"]
        state = tx.prepare_run(run_dir, self.identity, self.config, self.environment)
        self.directory = run_dir
        self.commit(state, 1, 0.5)
        tx.mark_complete(run_dir, self.identity, self.config)
        (run_dir / "INCOMPLETE").write_bytes(b"interrupted cleanup\n")
        self.assertEqual(manager._task_status(matrix_dir, task), "INTERRUPTED")
        self.assertTrue(tx.reconcile_complete(run_dir, self.identity, self.config))
        self.assertEqual(manager._task_status(matrix_dir, task), "COMPLETE")

    def test_failed_requires_explicit_retry(self):
        task = common.matrix()[0]
        matrix_dir = Path(self.temp.name) / "matrix"
        run_dir = matrix_dir / "runs" / task["experiment_id"]
        run_dir.mkdir(parents=True)
        common.write_new_json(run_dir / "run_state.json", {"status": "FAILED", "completed_epoch": 0})
        self.assertEqual(manager._task_status(matrix_dir, task), "FAILED")
        self.assertFalse((run_dir / "retry_approval.json").exists())
        manager.approve_failed_retry(matrix_dir, task["experiment_id"])
        self.assertTrue((run_dir / "retry_approval.json").exists())

    def test_test_loader_rejected_before_data_access(self):
        from engine.worker import checked_loader
        with self.assertRaises(PermissionError):
            checked_loader("test", batch_size=1, shuffle=False)

    def test_disk_budget_has_safety_margin(self):
        result = common.disk_budget()
        self.assertGreaterEqual(result["required_free_bytes"], 6 * 1024**3)
        self.assertGreater(result["estimated_matrix_bytes_with_2x_margin"], 0)


if __name__ == "__main__":
    unittest.main()
