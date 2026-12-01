"""Real-process synthetic manager/worker integration; never uses formal authorization or images."""
import hashlib
import json
import os
import signal
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "24_formal_training_engine"
OUTPUTS = ENGINE / "outputs"
MANAGER = Path(__file__).with_name("synthetic_integrated_manager.py")
CONTROL = ENGINE / "scripts/matrix_control.py"
TASK = "DWPar-20261128"
sys.path.insert(0, str(ENGINE))
from engine import checkpoints as tx  # noqa: E402
from engine.common import read_json, sha  # noqa: E402


def wait(predicate, seconds=45):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise TimeoutError("Synthetic process condition not reached")


def command_run(directory, *args, asynchronous=False):
    directory.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:10]
    out_path, err_path = directory / f"operator-{tag}.stdout.log", directory / f"operator-{tag}.stderr.log"
    command = [sys.executable, "-B", str(MANAGER), "--matrix-id", directory.name, *args]
    out, err = out_path.open("wb"), err_path.open("wb")
    proc = subprocess.Popen(command, cwd=ROOT, stdout=out, stderr=err,
                            env={**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                                 "PYTHONHASHSEED": "20261128"})
    if asynchronous:
        return proc, out, err, command, out_path, err_path
    code = proc.wait(timeout=90)
    out.close(); err.close()
    return {"command": command, "native_exit_code": code, "pid": proc.pid,
            "stdout": out_path.relative_to(OUTPUTS).as_posix(),
            "stderr": err_path.relative_to(OUTPUTS).as_posix(),
            "stdout_tail": out_path.read_text(encoding="utf-8", errors="replace")[-800:],
            "stderr_tail": err_path.read_text(encoding="utf-8", errors="replace")[-1000:]}


def finish(proc_tuple):
    proc, out, err, command, out_path, err_path = proc_tuple
    code = proc.wait(timeout=90)
    out.close(); err.close()
    return {"command": command, "native_exit_code": code, "pid": proc.pid,
            "stdout": out_path.relative_to(OUTPUTS).as_posix(),
            "stderr": err_path.relative_to(OUTPUTS).as_posix(),
            "stderr_tail": err_path.read_text(encoding="utf-8", errors="replace")[-1000:]}


def status(directory):
    cmd = [sys.executable, "-B", str(CONTROL), "status", "--matrix-id", directory.name,
           "--synthetic-output-root"]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=30)
    if result.returncode:
        raise AssertionError(result.stderr.decode(errors="replace"))
    return json.loads(result.stdout.decode("gbk" if os.name == "nt" else "utf-8"))


def pause(directory):
    result = subprocess.run([sys.executable, "-B", str(CONTROL), "pause", "--matrix-id", directory.name,
                             "--synthetic-output-root"],
                            cwd=ROOT, capture_output=True, timeout=30)
    if result.returncode:
        raise AssertionError(result.stderr.decode(errors="replace"))
    return result.returncode


def state(directory):
    return read_json(directory / "runs" / TASK / "run_state.json")


def latest(directory):
    return read_json(directory / "attempts" / TASK / "latest.json")


def evidence(directory):
    run = directory / "runs" / TASK
    current = state(directory) if (run / "run_state.json").is_file() else None
    entry = latest(directory) if (directory / "attempts" / TASK / "latest.json").is_file() else None
    events = directory / "synthetic_events"
    starts = sorted(events.glob("*.started.json")) if events.exists() else []
    active = sorted(events.glob("*.active.json")) if events.exists() else []
    rows = sorted(p for p in run.glob("epoch-*.json") if not p.name.endswith(".commit.json")) if run.exists() else []
    return {"run_status": current["status"] if current else None,
            "completed_epoch": current["completed_epoch"] if current else None,
            "last_sha256": current["last_refs"][-1]["sha256"] if current and current["last_refs"] else None,
            "head_commit_sha256": current["head_commit"]["sha256"] if current and current["head_commit"] else None,
            "attempt": entry, "worker_starts": len(starts), "worker_activations": len(active),
            "worker_pids": [read_json(p)["pid"] for p in starts],
            "attempt_ids": [read_json(p)["attempt_id"] for p in starts],
            "epoch_rows": len(rows), "epoch_metrics": [{"epoch": read_json(p)["epoch"],
               "model": read_json(p).get("model_state_sha256"),
               "adam": read_json(p).get("adam_state_sha256"),
               "scheduler": read_json(p).get("scheduler_state_sha256"),
               "rng": read_json(p).get("rng_state_sha256"),
               "order": read_json(p).get("train_order"),
               "f1": read_json(p).get("val_macro_f1"),
               "train_loss": read_json(p).get("train_loss"),
               "val_loss": read_json(p).get("val_loss"),
               "confusion_matrix": read_json(p).get("confusion_matrix"),
               "early_stopping": read_json(p).get("early_stopping") } for p in rows]}


def assert_chain(directory):
    run = directory / "runs" / TASK
    meta = read_json(run / "run_meta.json")
    state_value, last = tx.verify_committed_state(run, meta["identity"], meta["training_config"])
    return {"epoch": state_value["completed_epoch"], "last_loaded": last is not None,
            "last_sha256": state_value["last_refs"][-1]["sha256"] if last else None}


def main():
    base = OUTPUTS / ("round25b-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
    base.mkdir(parents=True, exist_ok=False)
    def case_dir(name):
        return OUTPUTS / (base.name + "-" + name)
    results = {"scope": "SYNTHETIC_CUDA_REAL_PROCESSES_ONLY", "base": str(base),
               "started_utc": datetime.now(timezone.utc).isoformat(), "cases": {}}

    def case(name, fn):
        try:
            results["cases"][name] = fn()
            results["cases"][name]["pass"] = True
            print(name, "PASS", flush=True)
        except Exception as error:
            results["cases"][name] = {"pass": False, "error": repr(error)}
            print(name, "FAIL", repr(error), flush=True)
            raise
        finally:
            (base / "round25b_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    normal = case_dir("normal")

    def normal_case():
        result = command_run(normal, "--batch-delay", "0.02")
        assert result["native_exit_code"] == 0 and state(normal)["status"] == "COMPLETE"
        assert evidence(normal)["worker_activations"] == 1
        assert status(normal)["completed"] == 1
        return {"manager": result, "evidence": evidence(normal), "chain": assert_chain(normal),
                "control_status": status(normal)}
    case("normal_full_epoch_commit", normal_case)

    def crash_case(phase, expected):
        directory = case_dir(phase)
        first = command_run(directory, "--phase", phase)
        assert first["native_exit_code"] == expected
        if phase == "after_popen":
            wait(lambda: list((directory / "synthetic_events").glob("*.stale.json")))
        restarted = command_run(directory)
        assert restarted["native_exit_code"] == 0 and "FAILED" in restarted["stdout_tail"]
        assert evidence(directory)["worker_activations"] == 0
        return {"crash": first, "restart": restarted, "evidence": evidence(directory),
                "control_status": status(directory)}
    case("manager_before_popen", lambda: crash_case("before_popen", 71))
    case("manager_after_popen_before_pid", lambda: crash_case("after_popen", 72))

    def after_pid_case():
        directory = case_dir("after_pid")
        first = command_run(directory, "--phase", "after_pid", "--batch-delay", "0.1")
        assert first["native_exit_code"] == 73
        wait(lambda: (directory / "heartbeat.json").is_file())
        live = status(directory)
        assert live["current_experiment"] == TASK and live["completed"] == 0
        concurrent = command_run(directory)
        assert concurrent["native_exit_code"] != 0 and evidence(directory)["worker_activations"] == 1
        wait(lambda: (directory / "runs" / TASK / "COMPLETE.json").is_file(), 90)
        restarted = command_run(directory)
        assert restarted["native_exit_code"] == 0 and evidence(directory)["worker_activations"] == 1
        assert status(directory)["completed"] == 1
        return {"crash": first, "live_status": live, "concurrent_restart": concurrent,
                "after_worker_restart": restarted, "evidence": evidence(directory), "chain": assert_chain(directory)}
    case("manager_after_pid_live_worker_and_recovery", after_pid_case)

    def after_worker_case():
        directory = case_dir("after_worker")
        first = command_run(directory, "--phase", "after_worker")
        assert first["native_exit_code"] == 74 and state(directory)["status"] == "COMPLETE"
        assert latest(directory)["status"] == "RUNNING"
        restarted = command_run(directory)
        assert restarted["native_exit_code"] == 0 and latest(directory)["status"] == "COMPLETE"
        assert evidence(directory)["worker_activations"] == 1
        return {"crash": first, "restart": restarted, "evidence": evidence(directory), "chain": assert_chain(directory)}
    case("manager_after_last_before_attempt_final", after_worker_case)

    def pause_case():
        directory = case_dir("pause")
        process = command_run(directory, "--batch-delay", "0.12", asynchronous=True)
        wait(lambda: (directory / "heartbeat.json").is_file() and
             read_json(directory / "heartbeat.json").get("phase") == "train")
        before = status(directory)
        assert before["current_experiment"] == TASK and before["completed"] == 0
        pause(directory)
        stopped = finish(process)
        assert stopped["native_exit_code"] == 0 and state(directory)["status"] == "PAUSED"
        assert state(directory)["completed_epoch"] >= 1
        resumed = command_run(directory, "--resume")
        assert resumed["native_exit_code"] == 0 and state(directory)["status"] == "COMPLETE"
        return {"live_status": before, "paused": stopped, "resume": resumed,
                "evidence": evidence(directory), "chain": assert_chain(directory)}
    case("pause_commit_resume", pause_case)

    def mid_epoch_kill_case():
        directory = case_dir("mid_epoch_kill")
        process = command_run(directory, "--batch-delay", "0.16", asynchronous=True)
        beat = wait(lambda: read_json(directory / "heartbeat.json")
                    if (directory / "heartbeat.json").is_file()
                    and read_json(directory / "heartbeat.json").get("epoch") == 2
                    and read_json(directory / "heartbeat.json").get("phase") == "train"
                    and read_json(directory / "heartbeat.json").get("batch", 0) >= 1 else None, 50)
        checkpoint_before = state(directory)["last_refs"][-1]["sha256"]
        os.kill(beat["pid"], signal.SIGTERM)
        killed = finish(process)
        assert killed["native_exit_code"] == 0 and latest(directory)["status"] == "FAILED"
        assert state(directory)["completed_epoch"] == 1
        assert state(directory)["last_refs"][-1]["sha256"] == checkpoint_before
        denied = command_run(directory)
        assert "FAILED" in denied["stdout_tail"]
        approved = command_run(directory, "--approve")
        assert approved["native_exit_code"] == 0
        resumed = command_run(directory)
        assert resumed["native_exit_code"] == 0 and state(directory)["status"] == "COMPLETE"
        actual = evidence(directory)["epoch_metrics"]
        expected = evidence(normal)["epoch_metrics"]
        assert actual == expected, "Continuous vs mid-epoch restart trajectory differs"
        return {"kill_at": beat, "checkpoint_before_kill": checkpoint_before,
                "manager_after_kill": killed, "without_approval": denied, "approval": approved,
                "resumed": resumed, "evidence": evidence(directory), "chain": assert_chain(directory),
                "trajectory_exact": True}
    case("worker_mid_epoch_kill_resume_exact", mid_epoch_kill_case)

    def failure_case():
        directory = case_dir("failure")
        first = command_run(directory, "--fail-after", "1")
        assert first["native_exit_code"] == 0 and latest(directory)["status"] == "FAILED"
        denied = command_run(directory)
        assert "FAILED" in denied["stdout_tail"] and evidence(directory)["worker_activations"] == 1
        approve1 = command_run(directory, "--approve")
        assert approve1["native_exit_code"] == 0
        second = command_run(directory, "--fail-after", "2")
        assert latest(directory)["status"] == "FAILED" and second["native_exit_code"] == 0
        approve2 = command_run(directory, "--approve")
        assert approve2["native_exit_code"] == 0
        third = command_run(directory)
        assert third["native_exit_code"] == 0 and state(directory)["status"] == "COMPLETE"
        used = sorted((directory / "attempts" / TASK).glob("retry_used-*.json"))
        assert len(used) == 2 and len({read_json(p)["approval_id"] for p in used}) == 2
        assert evidence(directory)["worker_activations"] == 3
        return {"initial_failure": first, "without_approval": denied, "approval1": approve1,
                "second_failure": second, "approval2": approve2, "final": third,
                "consumed_approval_sha256": [sha(p) for p in used], "evidence": evidence(directory),
                "chain": assert_chain(directory)}
    case("failed_twice_two_bound_approvals", failure_case)

    def retry_boundaries():
        fixture = case_dir("retry_fixture")
        initial = command_run(fixture, "--fail-after", "1")
        assert initial["native_exit_code"] == 0 and latest(fixture)["status"] == "FAILED"
        rows = {}
        for phase, exitcode in (("after_consume", 68), ("after_run_approval", 69),
                                ("after_attempt_start", 70), ("before_popen", 71),
                                ("after_popen", 72), ("after_pid", 73)):
            directory = case_dir("retry_" + phase)
            shutil.copytree(fixture, directory)
            # A copied audit fixture must identify its own matrix directory.
            meta = directory / "matrix_meta.json"
            saved = read_json(meta)
            saved["tasks"] = [dict(saved["tasks"][0])]
            meta.write_text(json.dumps(saved), encoding="utf-8")
            approval = command_run(directory, "--approve")
            assert approval["native_exit_code"] == 0
            crashed = command_run(directory, "--phase", phase, "--batch-delay", "0.1")
            assert crashed["native_exit_code"] == exitcode
            if phase == "after_popen":
                wait(lambda: list((directory / "synthetic_events").glob("*.stale.json")))
            if phase == "after_pid":
                wait(lambda: state(directory)["status"] == "COMPLETE", 90)
                recovered = command_run(directory)
                assert latest(directory)["status"] == "COMPLETE"
            else:
                recovered = command_run(directory)
                assert latest(directory)["status"] == "FAILED"
                approved_again = command_run(directory, "--approve")
                assert approved_again["native_exit_code"] == 0
                completed = command_run(directory)
                assert completed["native_exit_code"] == 0 and state(directory)["status"] == "COMPLETE"
            rows[phase] = {"crash": crashed, "recovery": recovered, "evidence": evidence(directory),
                           "chain": assert_chain(directory)}
        return {"fixture": evidence(fixture), "phases": rows}
    case("retry_handoff_six_boundaries", retry_boundaries)

    for name, directory in (("pause", case_dir("pause")), ("manager_crash", case_dir("after_pid")),
                            ("failed_retry", case_dir("failure")),
                            ("mid_epoch_kill", case_dir("mid_epoch_kill"))):
        if evidence(directory)["epoch_metrics"] != evidence(normal)["epoch_metrics"]:
            raise AssertionError(f"Continuous trajectory mismatch: {name}")
    results["continuous_comparisons"] = {name: "EXACT" for name in
        ("pause", "manager_crash", "failed_retry", "mid_epoch_kill")}

    results["finished_utc"] = datetime.now(timezone.utc).isoformat()
    results["all_passed"] = all(item.get("pass") for item in results["cases"].values())
    (base / "round25b_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"base": str(base), "all_passed": results["all_passed"],
                      "cases": list(results["cases"])}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
