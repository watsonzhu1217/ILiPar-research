"""Exactly two authorized single-epoch real Train/Val pilots; never formal matrix execution."""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PILOT_ROOT = ROOT / "pilot_runs"
BRANCH = "audit/26-formal-training-readiness"
MODELS = ("IDWPar_100", "EfficientNetB0")
SEED = 20261128
SCOPE = "ROUND26C_PILOT_ONLY"
FROZEN = ROOT / "00_project_control/ROUND25C_SHA_MANIFEST.json"
PROPOSAL = ROOT / "20_training_protocol_hardening/configs/training_protocol_proposal.json"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def check_identity(auth_path, model, seed, epochs, run_id):
    """Run before Torch import and before creating any run directory."""
    if model not in MODELS or seed != SEED or epochs != 1:
        raise PermissionError("Pilot model/seed/epoch scope mismatch")
    if not run_id.startswith("round26c-") or not run_id.replace("-", "").isalnum():
        raise ValueError("Unsafe pilot run ID")
    if git("branch", "--show-current") != BRANCH or git("status", "--porcelain=v1", "--untracked-files=all"):
        raise PermissionError("Pilot requires clean reviewed audit branch")
    commit = git("rev-parse", "HEAD")
    record = json.loads(Path(auth_path).read_text(encoding="utf-8"))
    required = {"scope": SCOPE, "code_commit": commit, "models": list(MODELS),
                "seed": SEED, "max_epochs_per_model": 1,
                "proposal_sha256": sha(PROPOSAL), "run_id": run_id}
    if any(record.get(k) != v for k, v in required.items()) or record.get("authorized_by") != "user_round26c_instruction":
        raise PermissionError("Pilot-only authorization identity mismatch")
    auth_path = Path(auth_path).resolve()
    if not auth_path.is_relative_to(PILOT_ROOT.resolve()) or not auth_path.name.endswith(".json"):
        raise PermissionError("Authorization must be outside Git in pilot_runs")
    if subprocess.run(["git", "check-ignore", "-q", str(auth_path)], cwd=ROOT).returncode:
        raise PermissionError("Pilot authorization is not Git ignored")
    proposal = json.loads(PROPOSAL.read_text(encoding="utf-8"))
    if proposal.get("training_authorized") is not False or proposal.get("status") != "PROPOSAL_ONLY":
        raise PermissionError("Formal authorization state changed")
    protected = json.loads(FROZEN.read_text(encoding="utf-8"))["protected"]
    if any(sha(ROOT / rel) != v["research_sha256"] for rel, v in protected.items()):
        raise ValueError("Frozen file SHA drift")
    if proposal["protocol_sha256"] != protected["11_dataset_builder_pilot/frozen_protocol_v1.json"]["research_sha256"]:
        raise ValueError("Frozen protocol mismatch")
    registry = json.loads((ROOT / "18_independent_training_pipeline/configs/model_registry.json").read_text(encoding="utf-8"))["models"]
    spec = registry[model]
    if sha(ROOT / spec["source"]) != spec["source_sha256"]:
        raise ValueError("Historical model source SHA mismatch")
    dataset = ROOT / "data/15_full_build_integrity_gate/outputs" / proposal["dataset_run_id"]
    if sha(dataset / "manifest.jsonl") != proposal["manifest_sha256"]:
        raise ValueError("Frozen manifest SHA mismatch")
    if not (dataset / "COMPLETE.json").is_file():
        raise ValueError("Frozen dataset is not marked COMPLETE")
    if shutil.disk_usage(ROOT).free < 6 * 1024**3:
        raise OSError("Less than 6 GiB free on pilot output volume")
    if (PILOT_ROOT / run_id / model).exists():
        raise FileExistsError("Pilot task already exists; no repeat or resume")
    if (ROOT / "training_runs").exists() and any((ROOT / "training_runs").iterdir()):
        raise RuntimeError("Formal training_runs exists; inspect concurrent work before pilot")
    return {"commit": commit, "branch": BRANCH, "proposal_sha256": sha(PROPOSAL), "record": record}


def keep_awake():
    if os.name != "nt":
        raise RuntimeError("Windows pilot only")
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint]
    ctypes.windll.kernel32.SetThreadExecutionState.restype = ctypes.c_uint
    previous = ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    if previous == 0:
        raise RuntimeError("Windows temporary wake request failed")
    return previous


def release_awake():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def gpu_sample():
    p = subprocess.run(["nvidia-smi", "--query-gpu=timestamp,temperature.gpu,power.draw,memory.used,memory.free,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    return {"utc": datetime.now(timezone.utc).isoformat(), "returncode": p.returncode, "raw": p.stdout.strip()}


def power_status():
    class Status(ctypes.Structure):
        _fields_ = [("ac",ctypes.c_ubyte),("battery",ctypes.c_ubyte),("percent",ctypes.c_ubyte),
                    ("flag",ctypes.c_ubyte),("life",ctypes.c_ulong),("full",ctypes.c_ulong)]
    state=Status()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(state)):
        raise RuntimeError("Cannot verify AC power")
    return {"ac":int(state.ac),"battery_percent":int(state.percent)}


def process_memory():
    class Counters(ctypes.Structure):
        _fields_ = [("cb",ctypes.c_ulong),("faults",ctypes.c_ulong),
                    ("peak_working_set",ctypes.c_size_t),("working_set",ctypes.c_size_t),
                    ("peak_paged",ctypes.c_size_t),("paged",ctypes.c_size_t),
                    ("peak_nonpaged",ctypes.c_size_t),("nonpaged",ctypes.c_size_t),
                    ("pagefile",ctypes.c_size_t),("peak_pagefile",ctypes.c_size_t)]
    c=Counters();c.cb=ctypes.sizeof(c)
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(c),c.cb):
        return None
    return {"working_set_bytes":int(c.working_set),"peak_working_set_bytes":int(c.peak_working_set)}


def worker(auth, model_name, run_id):
    # Environment variables must be installed by the launcher before Torch import.
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8" or os.environ.get("PYTHONHASHSEED") != str(SEED):
        raise PermissionError("Strict CUDA process environment missing before Torch import")
    pre = check_identity(auth, model_name, SEED, 1, run_id)
    wake = keep_awake()
    sys.path[:0] = [str(ROOT / p) for p in ("24_formal_training_engine", "18_independent_training_pipeline",
                                        "20_training_protocol_hardening", "19_training_chain_validation", "22_core_ablation/models")]
    import torch
    from collections import Counter
    from engine import checkpoints as tx
    from engine.common import matrix, ProcessLock
    from engine.worker import _make_model, _identity, _run_epoch, _last_payload, _best_payload, checked_loader
    from pipeline.constants import EXPECTED_COUNTS
    from pipeline.data_io import inspect_frozen_dataset
    from r20.reproducibility import seed_strict, record_environment
    from r20.scheduler import make_scheduler, scheduler_step
    from r19.early_stopping import EarlyStopping
    proposal = json.loads(PROPOSAL.read_text(encoding="utf-8"))
    run_dir = PILOT_ROOT / run_id / model_name
    matrix_dir = PILOT_ROOT / run_id
    task = next(t for t in matrix() if t["model"] == model_name and t["seed"] == SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU fallback")
    dataset_id = inspect_frozen_dataset(hash_manifest=True)
    if dataset_id["manifest_sha256"] != proposal["manifest_sha256"]:
        raise ValueError("Dataset manifest identity mismatch")
    with ProcessLock(matrix_dir / "pilot.lock"):
        if run_dir.exists():
            raise FileExistsError("Pilot task already present")
        generator = seed_strict(SEED, device="cuda:0")
        started = time.perf_counter()
        model, init_sha, pairing = _make_model(task)
        init_seconds = time.perf_counter()-started
        identity = _identity(task, {"commit": pre["commit"], "branch": BRANCH}, proposal, init_sha, pairing)
        identity.update(pilot_scope=SCOPE, pilot_max_epochs=1, pilot_run_id=run_id,
                        authorization_sha256=sha(auth))
        model.to("cuda:0")
        optimizer = torch.optim.Adam(model.parameters(), lr=proposal["optimizer"]["learning_rate"],
                                     weight_decay=proposal["optimizer"]["weight_decay"])
        steps = [0]
        optimizer.register_step_post_hook(lambda *_: steps.__setitem__(0, steps[0]+1))
        scheduler = make_scheduler(optimizer, proposal["scheduler"])
        stopping = EarlyStopping(proposal["early_stopping"]["patience"], proposal["early_stopping"]["min_delta"])
        environment = record_environment(SEED, {"batch_size":16,"num_workers":0,"pin_memory":False}, "fp32")
        state = tx.prepare_run(run_dir, identity, proposal, environment)
        tx.set_status(run_dir, "RUNNING")
        t0 = time.perf_counter()
        train_loader = checked_loader("train", batch_size=16, shuffle=True, num_workers=0, pin_memory=False,
                                      generator=generator)
        val_loader = checked_loader("val", batch_size=16, shuffle=False, num_workers=0, pin_memory=False)
        loader_seconds = time.perf_counter()-t0
        for split, loader in (("train",train_loader),("val",val_loader)):
            observed = Counter(loader.dataset.targets)
            if [observed.get(i,0) for i in range(5)] != list(EXPECTED_COUNTS[split]):
                raise ValueError(f"{split} class counts drift")
        loss = torch.nn.CrossEntropyLoss()
        torch.cuda.reset_peak_memory_stats(0)
        start_epoch = time.perf_counter()
        before_gpu = gpu_sample()
        t0 = time.perf_counter()
        train = _run_epoch(model, train_loader, optimizer, loss, "cuda:0", train=True,
                           matrix_dir=matrix_dir, task=task, epoch=1, last_sha=None, interval=30)
        train_seconds = time.perf_counter()-t0
        if train["samples"] != 308995 or steps[0] != math.ceil(308995/16):
            raise ValueError("Train sample/Adam step count mismatch")
        t0 = time.perf_counter()
        val = _run_epoch(model, val_loader, optimizer, loss, "cuda:0", train=False,
                         matrix_dir=matrix_dir, task=task, epoch=1, last_sha=None, interval=30)
        val_seconds = time.perf_counter()-t0
        if val["samples"] != 99466:
            raise ValueError("Val sample count mismatch")
        metric = val["macro_f1"]
        scheduler_step(scheduler, metric)
        stop_info = stopping.update(metric, 1)
        last = _last_payload(identity, proposal, environment, model, optimizer, scheduler, stopping,
                             generator, 1, 1, metric)
        row = {"epoch":1,"train":train,"val":val,"val_macro_f1":metric,"early_stopping":stop_info,
               "duration_seconds":time.perf_counter()-start_epoch,
               "learning_rate_after_scheduler":optimizer.param_groups[0]["lr"]}
        t0 = time.perf_counter()
        state = tx.commit_epoch(run_dir, identity, proposal, state, last, row,
                                best_payload=_best_payload(last))
        checkpoint_seconds = time.perf_counter()-t0
        verified, payload = tx.verify_committed_state(run_dir, identity, proposal,
                                                       expected_environment=environment)
        if verified["completed_epoch"] != 1 or payload["completed_epoch"] != 1:
            raise ValueError("Pilot checkpoint transaction not verified")
        model.load_state_dict(payload["model_state_dict"], strict=True)
        tx.mark_complete(run_dir, identity, proposal)
        if not (run_dir / "COMPLETE.json").exists() or (run_dir / "INCOMPLETE").exists():
            raise ValueError("Pilot COMPLETE state invalid")
        after_gpu = gpu_sample()
        result = {"status":"COMPLETE","scope":SCOPE,"code_commit":pre["commit"],"model":model_name,
                  "seed":SEED,"completed_epochs":1,"train_samples":train["samples"],
                  "val_samples":val["samples"],"train_batches":math.ceil(train["samples"]/16),
                  "val_batches":math.ceil(val["samples"]/16),"adam_steps":steps[0],
                  "model_init_seconds":init_seconds,"loader_init_seconds":loader_seconds,
                  "train_seconds":train_seconds,"val_seconds":val_seconds,
                  "checkpoint_seconds":checkpoint_seconds,"epoch_wall_seconds":time.perf_counter()-start_epoch,
                  "train_loss":train["mean_loss"],"val_loss":val["mean_loss"],
                  "val_accuracy":val["accuracy"],"val_macro_f1":val["macro_f1"],
                  "peak_gpu_allocated_bytes":torch.cuda.max_memory_allocated(0),
                  "process_memory":process_memory(),
                  "gpu_before":before_gpu,"gpu_after":after_gpu,
                  "last_ref":state["last_refs"][-1],"best_ref":state["best_ref"],
                  "head_commit":state["head_commit"],"wake_request_previous":wake,
                  "test_png_reads":0}
        (run_dir / "pilot_result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps({"status":"COMPLETE","model":model_name,"epoch_wall_seconds":result["epoch_wall_seconds"]}),flush=True)
        release_awake()


def launcher(auth, run_id):
    for name in MODELS:
        check_identity(auth, name, SEED, 1, run_id)
    if (PILOT_ROOT / run_id).exists():
        raise FileExistsError("Pilot run ID already exists")
    if power_status()["ac"] != 1:
        raise RuntimeError("Pilot requires AC power")
    (PILOT_ROOT / run_id).mkdir(parents=True, exist_ok=False)
    for name in MODELS:
        env = os.environ.copy()
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        env["PYTHONHASHSEED"] = str(SEED)
        cmd = [sys.executable,"-B",str(Path(__file__).resolve()),"--child","--auth",str(auth),
               "--run-id",run_id,"--model",name]
        started = datetime.now(timezone.utc).isoformat()
        proc = subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        samples=[];reason=None;out=err=None
        while proc.poll() is None:
            try:
                out,err=proc.communicate(timeout=20)
                break
            except subprocess.TimeoutExpired:
                sample=gpu_sample();sample["power"]=power_status();samples.append(sample)
                try:
                    temperature=float(sample["raw"].split(",")[1].strip())
                except (ValueError,IndexError):
                    temperature=None
                if sample["power"]["ac"] != 1 or (temperature is not None and temperature >= 90):
                    reason="AC loss or GPU temperature >=90C";proc.terminate();break
                if (datetime.now(timezone.utc)-datetime.fromisoformat(started)).total_seconds() >= 5400:
                    reason="90-minute per-model timeout";proc.terminate();break
        if out is None or err is None:
            out,err=proc.communicate()
        result = {"command":cmd,"started_utc":started,"ended_utc":datetime.now(timezone.utc).isoformat(),
                  "returncode":proc.returncode,"stdout":out,"stderr":err,"stop_reason":reason,
                  "monitor_samples":samples}
        path = PILOT_ROOT / run_id / f"{name}.process.json"
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps({"model":name,"returncode":result["returncode"],"run_id":run_id}),flush=True)
        if result["returncode"] != 0:
            break


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--auth",required=True,type=Path)
    p.add_argument("--run-id",required=True)
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--child",action="store_true")
    args=p.parse_args()
    if args.child:
        if args.model is None:
            raise ValueError("Child model required")
        try:
            worker(args.auth,args.model,args.run_id)
        except BaseException as e:
            print(traceback.format_exc(),file=sys.stderr,flush=True)
            raise
    else:
        launcher(args.auth,args.run_id)


if __name__ == "__main__":
    main()
