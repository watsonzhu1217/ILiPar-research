"""Run only Round 24-B tiny synthetic CUDA/Windows engineering checks."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

ROUND = Path(__file__).resolve().parents[1]
ROOT = ROUND.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROUND))
from engine import checkpoints as tx, matrix_manager as mgr  # noqa: E402
from engine.common import ProcessLock, lock_available, read_json, sha  # noqa: E402

ENV = os.environ.copy()
ENV.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED="20261128", PYTHONDONTWRITEBYTECODE="1")
WORKER = HERE / "synthetic_cuda_worker.py"
ID = "SYNTH-CUDA"


def now():
    return datetime.now(timezone.utc).isoformat()


def wait_for(predicate, seconds=90):
    limit = time.monotonic() + seconds
    while time.monotonic() < limit:
        value = predicate()
        if value:
            return value
        time.sleep(0.1)
    raise TimeoutError("Synthetic process did not reach expected state")


def spawn_worker(directory, label, experiment_id=ID, *extra):
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-B", str(WORKER), "--matrix-dir", str(directory),
               "--experiment-id", experiment_id, "--result", str(directory / f"{label}.result.json"), *extra]
    stdout = (directory / f"{label}.stdout.log").open("wb")
    stderr = (directory / f"{label}.stderr.log").open("wb")
    proc = subprocess.Popen(command, cwd=ROOT, env=ENV, stdout=stdout, stderr=stderr, shell=False)
    return proc, stdout, stderr, command


def finish(proc, stdout, stderr, command, timeout=120):
    try:
        code = proc.wait(timeout=timeout)
    finally:
        stdout.close()
        stderr.close()
    return {"command": command, "native_exit_code": code, "pid": proc.pid}


def run_worker(directory, label, *extra, experiment_id=ID, expect=0):
    proc, out, err, cmd = spawn_worker(directory, label, experiment_id, *extra)
    result = finish(proc, out, err, cmd)
    if (result["native_exit_code"] == 0) != (expect == 0):
        raise AssertionError(f"Unexpected native exit: {result}")
    return result


def rows(directory, experiment_id=ID):
    run = directory / "runs" / experiment_id
    return [{key: value for key, value in read_json(path).items()
             if key not in ("identity", "last_checkpoint", "best_checkpoint")}
            for path in sorted(run.glob("epoch-*.json")) if not path.name.endswith(".commit.json")]


def state(directory, experiment_id=ID):
    return read_json(directory / "runs" / experiment_id / "run_state.json")


def run_all(base):
    base.mkdir(parents=True, exist_ok=False)
    results = {"scope": "ROUND24_STAGE_B_SYNTHETIC_ONLY", "started_utc": now(),
               "base": str(base), "environment": {"python": sys.version.split()[0],
               "platform": sys.platform, "CUBLAS_WORKSPACE_CONFIG": ENV["CUBLAS_WORKSPACE_CONFIG"],
               "PYTHONHASHSEED": ENV["PYTHONHASHSEED"]}, "checks": {}}

    def save(name, value):
        results["checks"][name] = value
        (base / "stage_b_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    continuous = base / "continuous"
    first = run_worker(continuous, "continuous")
    assert state(continuous)["status"] == "COMPLETE"
    assert len(rows(continuous)) == 3
    save("continuous_cuda", {"pass": True, "execution": first, "result": read_json(continuous / "continuous.result.json")})

    interrupted = base / "interrupted"
    stop = run_worker(interrupted, "stop_after_epoch_1", "--stop-after", "1")
    task = {"experiment_id": ID}
    assert state(interrupted)["completed_epoch"] == 1
    assert mgr.recover_stale_running(interrupted, task)
    resume = run_worker(interrupted, "resume_after_epoch_1")
    saved = read_json(interrupted / "resume_after_epoch_1.result.json")
    assert saved["restored_rng_exact"] is True
    assert state(interrupted)["status"] == "COMPLETE"
    assert rows(continuous) == rows(interrupted), "Continuous/resumed epoch trajectories differ"
    import torch  # only after the child environment is fixed; no project data imported
    from stage_b.synthetic_cuda_worker import CONFIG, identity  # noqa: E402
    last_state = state(interrupted)
    checkpoint = last_state["last_refs"][-1]
    payload = tx.load_checkpoint(interrupted / "runs" / ID / checkpoint["path"], checkpoint["sha256"], identity(ID), "last")
    assert len(payload["rng_state"]["torch_cuda"]) == torch.cuda.device_count()
    assert all(key in payload for key in ("optimizer_state_dict", "scheduler_state_dict", "early_stopping", "rng_state"))
    save("cuda_checkpoint_and_resume", {"pass": True, "stop": stop, "resume": resume,
         "exact_rng_restore": saved["restored_rng_exact"], "cuda_rng_devices": len(payload["rng_state"]["torch_cuda"]),
         "trajectory_equal": True, "epoch_rows": rows(continuous), "checkpoint_sha256": checkpoint["sha256"]})

    # A genuinely killed worker leaves RUNNING; only the committed epoch is replay-safe.
    killed = base / "killed_mid_epoch"
    run_worker(killed, "initial", "--stop-after", "1")
    proc, out, err, cmd = spawn_worker(killed, "kill_during_epoch_2", ID, "--batch-delay", "0.35")
    wait_for(lambda: (killed / "heartbeat.json").is_file() and
             (lambda h: h.get("epoch") == 2 and h.get("batch", 0) >= 1 and h.get("phase") == "train")(
                 read_json(killed / "heartbeat.json")), 60)
    proc.kill()
    kill_result = finish(proc, out, err, cmd)
    assert kill_result["native_exit_code"] != 0
    assert state(killed)["status"] == "RUNNING" and state(killed)["completed_epoch"] == 1
    wait_for(lambda: lock_available(killed / "locks" / f"{ID}.lock"), 15)
    assert mgr.recover_stale_running(killed, task)
    resumed = run_worker(killed, "resume_after_kill")
    assert rows(killed) == rows(continuous)
    save("abrupt_kill_and_recovery", {"pass": True, "kill": kill_result, "resume": resumed,
         "committed_epoch_at_kill": 1, "trajectory_equal": True})

    # Corruption checks operate on copies of the synthetic output, never historical outputs.
    integrity = base / "integrity_cases"
    shutil.copytree(interrupted / "runs" / ID, integrity / "sha_mismatch")
    wrong = integrity / "sha_mismatch"
    with (wrong / checkpoint["path"]).open("ab") as stream:
        stream.write(b"CORRUPT")
    rejected = {}
    for name, path, ident, config in (
            ("corrupt_last", wrong, identity(ID), CONFIG),
            ("identity_mismatch", interrupted / "runs" / ID, identity("WRONG-ID"), CONFIG),
            ("config_mismatch", interrupted / "runs" / ID, identity(ID), {**CONFIG, "epochs": 4})):
        try:
            tx.verify_committed_state(path, ident, config)
        except (ValueError, RuntimeError, OSError) as error:
            rejected[name] = type(error).__name__ + ": " + str(error)
        else:
            raise AssertionError(f"Expected refusal: {name}")
    try:
        tx.load_checkpoint(interrupted / "runs" / ID / checkpoint["path"], "0" * 64, identity(ID), "last")
    except ValueError as error:
        rejected["wrong_expected_sha"] = str(error)
    else:
        raise AssertionError("Wrong SHA accepted")
    save("checkpoint_integrity", {"pass": True, "rejections": rejected})

    # Cross-process lock: the first owner is this orchestrator, the second is a child.
    lock_dir = base / "lock_case"
    lock = ProcessLock(lock_dir / "contested.lock")
    with lock:
        probe = subprocess.run([sys.executable, "-B", "-c",
             "import sys; from pathlib import Path; sys.path.insert(0,sys.argv[2]); from engine.common import ProcessLock; ProcessLock(Path(sys.argv[1])).acquire()",
             str(lock_dir / "contested.lock"), str(ROUND)], cwd=ROOT, env=ENV,
             capture_output=True, text=True, timeout=20)
    assert probe.returncode != 0
    save("cross_process_lock", {"pass": True, "native_exit_code": probe.returncode,
         "stderr_tail": probe.stderr[-500:]})

    failure = base / "failure_retry"
    fail = run_worker(failure, "injected_python_failure", "--fail-after", "1", expect=1)
    assert state(failure)["status"] == "FAILED"
    assert (failure / "runs" / ID / "failure.json").is_file()
    denied = run_worker(failure, "resume_without_retry", expect=1)
    assert state(failure)["completed_epoch"] == 1
    with mock.patch.object(mgr, "matrix", return_value=[{"experiment_id": ID}]):
        approval_ref = mgr.approve_failed_retry(failure, ID)
    approved = run_worker(failure, "resume_with_explicit_retry")
    assert state(failure)["status"] == "COMPLETE"
    assert rows(failure) == rows(continuous)
    assert not (failure / "runs" / ID / "retry_approval.json").exists()
    save("python_failure_and_explicit_retry", {"pass": True, "failure": fail, "denied": denied,
         "approved": approved, "approval": approval_ref, "failure_json_sha256": sha(failure / "runs" / ID / "failure.json")})

    pause_dir = base / "pause_at_transaction_boundary"
    proc, out, err, cmd = spawn_worker(pause_dir, "pause_worker", ID, "--batch-delay", "0.2")
    wait_for(lambda: (pause_dir / "heartbeat.json").is_file() and
             (lambda h: h.get("epoch") == 1 and h.get("phase") == "train" and h.get("batch", 0) >= 1)(
                 read_json(pause_dir / "heartbeat.json")), 60)
    mgr.request_pause(pause_dir)
    paused_process = finish(proc, out, err, cmd)
    assert paused_process["native_exit_code"] == 0
    paused_state = state(pause_dir)
    paused_marker = read_json(pause_dir / "runs" / ID / "PAUSED.json")
    assert paused_state["status"] == "PAUSED" and paused_state["completed_epoch"] == 1
    assert paused_marker["head_commit"] == paused_state["head_commit"]
    assert len(rows(pause_dir)) == 1
    with mock.patch.object(mgr, "git_identity", return_value={"branch": "synthetic", "commit": "0" * 40, "clean": True}), \
         mock.patch.object(mgr, "authorization_gate", return_value={"scope": "synthetic"}), \
         mock.patch.object(mgr, "matrix", return_value=[{"experiment_id": ID}]):
        assert mgr.resume_request(pause_dir, None, True) == "READY_TO_RELAUNCH"
    resumed_pause = run_worker(pause_dir, "resume_after_pause")
    assert rows(pause_dir) == rows(continuous)
    save("pause_and_resume", {"pass": True, "paused_worker": paused_process,
         "resume": resumed_pause, "paused_completed_epoch": 1,
         "pause_after_commit": True, "trajectory_equal": True,
         "authorization_gate_mocked_for_synthetic_control_only": True})

    if sys.platform == "win32":
        background = base / "windows_background"
        launcher = HERE / "start_synthetic_background.ps1"
        launch_command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(launcher),
                          "-MatrixDir", str(background), "-BatchDelay", "0.35"]
        def launch(label):
            background.mkdir(parents=True, exist_ok=True)
            stdout_path, stderr_path = background / f"{label}.launcher.stdout.log", background / f"{label}.launcher.stderr.log"
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                parent = subprocess.Popen(launch_command, cwd=ROOT, stdout=stdout, stderr=stderr, shell=False)
                code = parent.wait(timeout=30)
            if code != 0:
                raise AssertionError(stderr_path.read_text(encoding="utf-8", errors="replace"))
            return code, int(stdout_path.read_text(encoding="utf-8").strip().splitlines()[-1])
        launch_code, manager_pid = launch("initial")
        # Avoid a tight reader loop against Windows os.replace on heartbeat.json.
        # A previous synthetic attempt caught a transient WinError 5 here; its
        # failure artifacts are retained for Stage B risk reporting.
        time.sleep(2.0)
        query = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             f"$p=Get-Process -Id {manager_pid} -ErrorAction Stop; $s=Get-Content -Raw -LiteralPath '{str(background / 'matrix_state.json').replace(chr(39), chr(39)+chr(39))}' | ConvertFrom-Json; Write-Output ($p.Id.ToString()+'|'+$s.status+'|'+$s.current_experiment)"],
             cwd=ROOT, capture_output=True, text=True, timeout=30)
        assert query.returncode == 0 and str(manager_pid) in query.stdout, query.stderr
        mgr.request_pause(background)
        wait_for(lambda: (background / "matrix_state.json").is_file() and
                 read_json(background / "matrix_state.json").get("status") == "PAUSED", 120)
        assert not (background / "runs" / "SYNTH-BG-B").exists()
        first_state = state(background, "SYNTH-BG-A")
        assert first_state["status"] == "PAUSED" and first_state["completed_epoch"] == 1
        with mock.patch.object(mgr, "git_identity", return_value={"branch": "synthetic", "commit": "0" * 40, "clean": True}), \
             mock.patch.object(mgr, "authorization_gate", return_value={"scope": "synthetic"}), \
             mock.patch.object(mgr, "matrix", return_value=[{"experiment_id": task} for task in ("SYNTH-BG-A", "SYNTH-BG-B")]):
            assert mgr.resume_request(background, None, True) == "READY_TO_RELAUNCH"
        resume_launch_code, resume_manager_pid = launch("resume")
        wait_for(lambda: read_json(background / "matrix_state.json").get("status") == "COMPLETE", 180)
        assert all(state(background, name)["status"] == "COMPLETE" for name in ("SYNTH-BG-A", "SYNTH-BG-B"))
        assert all(len(rows(background, name)) == 3 for name in ("SYNTH-BG-A", "SYNTH-BG-B"))
        exit_records = {name: [read_json(path) for path in (background / "logs").glob(f"{name}-*.exit.json")]
                        for name in ("SYNTH-BG-A", "SYNTH-BG-B")}
        assert all(records and all(item["native_returncode"] == 0 for item in records)
                   for records in exit_records.values())
        save("windows_background_lifetime", {"pass": True, "first_launcher_native_exit": launch_code,
             "manager_pid_after_parent_exit": manager_pid, "new_terminal_query_native_exit": query.returncode,
             "new_terminal_query": query.stdout.strip(), "paused_first_epoch": 1,
             "second_task_not_started_before_resume": True, "resume_launcher_native_exit": resume_launch_code,
             "resume_manager_pid": resume_manager_pid,
             "native_worker_exit_records": exit_records,
             "serial_task_epochs": {name: len(rows(background, name)) for name in ("SYNTH-BG-A", "SYNTH-BG-B")}})
    else:
        save("windows_background_lifetime", {"pass": False, "reason": "Host is not Windows"})

    results["finished_utc"] = now()
    results["all_passed"] = all(item.get("pass") for item in results["checks"].values())
    (base / "stage_b_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output-root", type=Path, default=ROUND / "outputs")
    options = cli.parse_args()
    stamp = datetime.now().strftime("stage-b-%Y%m%d-%H%M%S")
    result = run_all(options.output_root / stamp)
    print(json.dumps({"all_passed": result["all_passed"], "base": result["base"],
                      "checks": list(result["checks"])}, ensure_ascii=False, indent=2))
