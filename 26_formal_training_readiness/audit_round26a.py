"""Read-only Round 26-A inventory; never imports a model or opens dataset images."""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "24_formal_training_engine"))
from engine.common import disk_budget, matrix  # noqa: E402

FREEZE = "2d36a9ae6f8b1de06ec22e3f3593b0b510575f75"
PROTECTED = ROOT / "00_project_control/ROUND25C_SHA_MANIFEST.json"
PROPOSAL = ROOT / "20_training_protocol_hardening/configs/training_protocol_proposal.json"
DATA = ROOT / "11_dataset_builder_pilot/frozen_protocol_v1.json"
ABLATION = ROOT / "22_core_ablation/configs/ablation_registry.json"
PURPOSE = {
    "DWPar": ("original spatial baseline", "spatial original-vs-improved"),
    "STPar": ("original spatial-temporal baseline", "combined ST-vs-IST package"),
    "IDWPar_100": ("improved spatial treatment for C2", "multi-branch package and C2"),
    "IDWPar_075": ("75% registered spatial width", "width-package comparison"),
    "IDWPar_050": ("50% registered spatial width", "width-package comparison"),
    "ISTPar_100": ("improved temporal treatment for C4", "combined package and C4"),
    "ISTPar_075": ("75% registered temporal width", "width-package comparison"),
    "ISTPar_050": ("50% registered temporal width", "width-package comparison"),
    "CANet": ("external comparison baseline", "same-data model comparison"),
    "EfficientNetB0": ("external comparison baseline", "same-data model comparison"),
    "MobileNetV3Small": ("external comparison baseline", "same-data model comparison"),
    "IDWPar_100_SB": ("C2 single-branch control", "C2 multi-vs-single branch"),
    "ISTPar_100_LSTM": ("C4 same-backbone LSTM control", "C4 GRU-vs-LSTM"),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def power_status():
    if sys.platform != "win32":
        return {"available": False, "reason": "non-Windows"}
    class Status(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
    state = Status()
    ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(state))
    return {"available": bool(ok), "ac_line_status": int(state.ACLineStatus) if ok else None,
            "battery_percent": int(state.BatteryLifePercent) if ok and state.BatteryLifePercent <= 100 else None}


def main():
    import torch  # Environment identity only; no model or tensor is constructed.
    proposal = json.loads(PROPOSAL.read_text(encoding="utf-8"))
    data = json.loads(DATA.read_text(encoding="utf-8"))
    controls = json.loads(ABLATION.read_text(encoding="utf-8"))["ablations"]
    frozen = json.loads(PROTECTED.read_text(encoding="utf-8"))["protected"]
    protected = {path: {"sha256": sha(ROOT / path),
                        "matches_frozen": sha(ROOT / path) == value["research_sha256"]}
                 for path, value in frozen.items()}
    assert all(row["matches_frozen"] for row in protected.values())
    tasks = matrix()
    assert len(tasks) == 39 and len({task["experiment_id"] for task in tasks}) == 39
    counts = data["expected_total_counts"]
    train = sum(counts["train"].values())
    val = sum(counts["val"].values())
    batch = proposal["batch_size"]
    epochs = proposal["max_epochs"]
    train_batches, val_batches = math.ceil(train / batch), math.ceil(val / batch)
    pairs = {"C2": controls["C2"], "C4": controls["C4"]}
    for spec in pairs.values():
        for seed in proposal["seed_set"]:
            assert sum(row["model"] == spec["treatment_model_id"] and row["seed"] == seed for row in tasks) == 1
            assert sum(row["model"] == spec["control_model_id"] and row["seed"] == seed for row in tasks) == 1
    budget = disk_budget(tasks)
    free = shutil.disk_usage(ROOT).free
    scenarios = {}
    for name, train_seconds, val_seconds, epoch_overhead in (
        ("optimistic_conditional", 0.025, 0.008, 20),
        ("baseline_conditional", 0.08, 0.03, 60),
        ("conservative_conditional", 0.25, 0.10, 180),
    ):
        hours = 39 * epochs * (train_batches * train_seconds + val_batches * val_seconds + epoch_overhead) / 3600
        scenarios[name] = {"train_batch_wall_seconds_assumed": train_seconds,
                           "val_batch_wall_seconds_assumed": val_seconds,
                           "epoch_overhead_seconds_assumed": epoch_overhead,
                           "all_39_at_30_epochs_hours_conditional": round(hours, 1)}
    rows = []
    for task in tasks:
        purpose, paper = PURPOSE[task["model"]]
        rows.append({"experiment_id": task["experiment_id"], "model": task["model"],
                     "seed": task["seed"], "purpose": purpose, "paper_use": paper,
                     "comparison": task["treatment_model"], "data_order_seed": task["data_order_seed"],
                     "source_sha256": task["source_sha256"], "training_config_sha256": task["training_config_sha256"],
                     "selection_metric": proposal["selection_metric"]})
    runner = ROOT / "24_formal_training_engine/scripts/run_matrix.py"
    planned = subprocess.run([sys.executable, "-B", str(runner)], cwd=ROOT,
                             capture_output=True, text=True, check=True)
    planned_json = json.loads(planned.stdout)
    assert planned_json["status"] == "PLAN_ONLY" and not planned_json["training_authorized"]
    assert len(planned_json["tasks"]) == 39
    denied = subprocess.run([sys.executable, "-B", str(runner), "--check-authorization",
                             "--matrix-id", "round26a-probe", "--confirm-formal-training"],
                            cwd=ROOT, capture_output=True, text=True)
    assert denied.returncode != 0
    payload = {"scope": "ROUND26A_READ_ONLY_NO_IMAGES", "freeze_commit": FREEZE,
               "current_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "protocol_version": proposal["protocol_version"], "manifest_sha256": proposal["manifest_sha256"],
               "proposal_status": proposal["status"], "training_authorized": proposal["training_authorized"],
               "model_count": len(set(row["model"] for row in rows)), "task_count": len(rows),
               "entrypoint_checks": {"plan_exit_code": planned.returncode,
                                     "plan_task_count": len(planned_json["tasks"]),
                                     "plan_status": planned_json["status"],
                                     "unauthorized_exit_code": denied.returncode,
                                     "unauthorized_error_tail": denied.stderr.strip().splitlines()[-1]},
               "seeds": proposal["seed_set"], "pairs_reuse_treatment": True,
               "train_count": train, "val_count": val, "batch_size": batch, "max_epochs": epochs,
               "train_batches_per_epoch_task": train_batches, "val_batches_per_epoch_task": val_batches,
               "train_batches_max_39": train_batches * 39 * epochs,
               "val_batches_max_39": val_batches * 39 * epochs,
               "storage_budget": budget, "disk_free_bytes": free, "power_status": power_status(),
               "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                               "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                               "gpu_query": subprocess.check_output(
                                   ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
                                    "--format=csv,noheader"], text=True).strip(),
                               "powercfg_sleep_query": subprocess.check_output(
                                   ["powercfg", "/query", "SCHEME_CURRENT", "SUB_SLEEP"], text=True,
                                   errors="replace")},
               "time_scenarios_not_measurements": scenarios, "protected": protected, "tasks": rows}
    (HERE / "reports").mkdir(exist_ok=True)
    with (HERE / "reports/round26a_results.json").open("w", encoding="utf-8", newline="\n") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")
    lines = ["# Round 26-A: 39-task final matrix", "",
             "Derived by `audit_round26a.py` from `engine/common.py::matrix()`, the frozen registries and proposal. These are prospective tasks, not completed experiments.", "",
             "| Experiment ID | Model | Seed | Purpose | Comparison / treatment reuse | Val selector | Paper use |",
             "| --- | --- | ---: | --- | --- | --- | --- |"]
    for row in rows:
        comparison = row["comparison"] or "main model / shared protocol"
        lines.append(f"| `{row['experiment_id']}` | `{row['model']}` | {row['seed']} | {row['purpose']} | {comparison} | val macro-F1 | {row['paper_use']} |")
    lines += ["", "C2 reuses each seed's `IDWPar_100` main treatment run; C4 reuses each seed's `ISTPar_100` main treatment run. No treatment is trained twice. All 39 rows share the proposal SHA, frozen dataset/manifest identity, 30-epoch maximum and Val macro-F1 selector. Test remains sealed.", ""]
    with (HERE / "ROUND26A_39_TASK_FINAL_MATRIX.md").open("w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(lines))
    print(json.dumps({key: payload[key] for key in ("model_count", "task_count", "train_batches_per_epoch_task", "val_batches_per_epoch_task", "disk_free_bytes", "power_status", "time_scenarios_not_measurements")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
