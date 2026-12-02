"""Recompute bounded timing summaries and non-predictive 39-task scenarios."""
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_round26b import percentile, stats

ROUND = ROOT / "26_formal_training_readiness"
RAW = ROUND / "reports/round26b_model_timings.json"
VALID = ROUND / "reports/round26b_checkpoint_valid.json"
SUMMARY = ROUND / "reports/round26b_results.json"
BUDGET = ROUND / "reports/round26b_budget.json"


def collect(rows, key):
    return [row[key] for w in rows.values() for row in w["rows"]]


def scenario_batch(values, scenario):
    if scenario == "optimistic":
        return statistics.median(values)
    if scenario == "baseline":
        return statistics.mean(values) * 1.25
    if scenario == "conservative":
        return percentile(values, 95) * 2.0
    raise KeyError(scenario)


def calculate(raw, valid):
    train_batches = math.ceil(308995/16)
    val_batches = math.ceil(99466/16)
    assert (train_batches, val_batches) == (19313, 6217)
    if raw["actual_png_reads"]["test"] != 0 or raw["formal_optimizer_steps"] != 0:
        raise ValueError("Bounded benchmark safety invariant failed")
    if set(raw["models"]) != set(valid["models"]) or len(raw["models"]) != 13:
        raise ValueError("Incomplete 13-model results")
    model_summary = {}
    tasks = []
    for name, item in raw["models"].items():
        if item["status"] != "PASS" or not item["state_restored_exact"]:
            raise ValueError(f"Model {name} did not pass")
        windows = item["windows"]
        train = {key: collect({w: rows["train"] for w, rows in windows.items()}, key)
                 for key in ("read_seconds", "transfer_seconds", "forward_loss_seconds", "backward_seconds", "synchronized_total_seconds")}
        val = {key: collect({w: rows["val"] for w, rows in windows.items()}, key)
               for key in ("read_seconds", "transfer_seconds", "forward_loss_seconds", "synchronized_total_seconds")}
        synth = item["synthetic"]
        model_summary[name] = {"parameters": item["parameters"], "initial_state_sha256": item["initial_state_sha256"],
                               "source_sha256": item["source_sha256"], "initialization_seconds": item["init_seconds"],
                               "two_windows": {split: {str(w): {"read": stats([r["read_seconds"] for r in windows[str(w)][split]["rows"]]),
                                                               "synchronized_total": stats([r["synchronized_total_seconds"] for r in windows[str(w)][split]["rows"]])}
                                                      for w in (1, 2)} for split in ("train", "val")},
                               "train": {k: stats(v) for k, v in train.items()}, "val": {k: stats(v) for k, v in val.items()},
                               "synthetic_adam": {"first": synth["first_step_seconds"], "stable": stats(synth["stable_steps_seconds"]),
                                                  "optimizer_state_tensor_bytes": synth["optimizer_state_tensor_bytes"]},
                               "checkpoint_valid": valid["models"][name],
                               "gpu_peak_allocated_bytes": item["peak_gpu_allocated_bytes"],
                               "gpu_peak_reserved_bytes": item["peak_gpu_reserved_bytes"],
                               "state_restored_exact": item["state_restored_exact"]}
        for seed in (20261128, 20261129, 20261130):
            tasks.append({"model": name, "seed": seed})
    budgets = {}
    for scenario in ("optimistic", "baseline", "conservative"):
        factor = {"optimistic": 1.0, "baseline": 1.25, "conservative": 2.0}[scenario]
        epoch_extra = {"optimistic": 0.0, "baseline": 15.0, "conservative": 60.0}[scenario]
        per_model = {}
        for name, item in raw["models"].items():
            train_rows = [r["synchronized_total_seconds"] for w in item["windows"].values() for r in w["train"]["rows"]]
            val_rows = [r["synchronized_total_seconds"] for w in item["windows"].values() for r in w["val"]["rows"]]
            adam_rows = item["synthetic"]["stable_steps_seconds"]
            train_sec = scenario_batch(train_rows, scenario) + scenario_batch(adam_rows, scenario)
            val_sec = scenario_batch(val_rows, scenario)
            ckpt = valid["models"][name]
            ckpt_sec = ckpt["last"]["save_with_fsync_and_sha_seconds"] + ckpt["best"]["save_with_fsync_and_sha_seconds"]
            epoch_seconds = train_batches*train_sec + val_batches*val_sec + ckpt_sec + epoch_extra
            per_model[name] = {"train_batch_seconds": train_sec, "val_batch_seconds": val_sec,
                               "adam_part_seconds": scenario_batch(adam_rows, scenario),
                               "checkpoint_per_epoch_seconds_last_plus_best": ckpt_sec,
                               "unmeasured_epoch_extra_assumed_seconds": epoch_extra,
                               "epoch_seconds": epoch_seconds, "three_seed_30_epoch_hours": 3*30*epoch_seconds/3600,
                               "last_two_best_one_bytes": 2*ckpt["last"]["bytes"]+ckpt["best"]["bytes"]}
        startup = 3 * sum(item["init_seconds"] for item in raw["models"].values())
        startup += 39*sum(x["enumeration_seconds"] for x in raw["dataset_enumeration"].values())
        scenario_tasks = []
        for task in tasks:
            name = task["model"]
            scenario_tasks.append(task | {"epoch_seconds": per_model[name]["epoch_seconds"],
                                          "hours_10_epochs": 10*per_model[name]["epoch_seconds"]/3600,
                                          "hours_20_epochs": 20*per_model[name]["epoch_seconds"]/3600,
                                          "hours_30_epochs": 30*per_model[name]["epoch_seconds"]/3600})
        sensitivities = {}
        for epochs in (10, 20, 30):
            hours = (sum(x["epoch_seconds"]*epochs for x in scenario_tasks)+startup)/3600
            sensitivities[str(epochs)] = {"hours": hours, "days_24h": hours/24,
                                          "days_12h": hours/12, "days_8h": hours/8}
        budgets[scenario] = {"factor_on_measured_components": factor,
                             "epoch_extra_assumed_seconds": epoch_extra,
                             "startup_seconds_for_39_tasks": startup,
                             "per_model": per_model, "tasks_39": scenario_tasks,
                             "epoch_sensitivity": sensitivities}
    result = {"basis": {"train_images": 308995, "val_images": 99466, "batch_size": 16,
                         "train_batches_per_epoch": train_batches, "val_batches_per_epoch": val_batches,
                         "tasks": 39, "models": 13, "maximum_epochs": 30,
                         "old_round26a_30_epoch_hours": {"optimistic": 179.6, "baseline": 582.3, "conservative": 1829.7},
                         "scenario_warning": "Measured short synchronized batches plus synthetic Adam and checkpoint; not full-epoch measurements or predictive confidence intervals",
                         "determinism_gap": "Benchmark process did not invoke formal seed_strict(); CUDA algorithm settings are not proven equivalent to the formal Worker"},
              "scenarios": budgets,
              "matrix_checkpoint_retention_bytes": 3*sum(row["last_two_best_one_bytes"] for row in budgets["baseline"]["per_model"].values())}
    summary = {"identity": {k:v for k,v in raw["identity"].items() if k != "proposal"},
               "actual_png_reads": raw["actual_png_reads"], "formal_optimizer_steps": 0,
               "synthetic_adam_steps": sum(x["synthetic"]["synthetic_step_count"] for x in raw["models"].values())+13,
               "note_on_synthetic_steps": "4 per model in bounded benchmark plus 1 per model in schema-valid checkpoint probe",
               "formal_training_run": False, "models_completed": len(model_summary),
               "model_summary": model_summary, "dataset_enumeration": raw["dataset_enumeration"],
               "environment": raw["environment"],
               "method_limitations": ["Raw timing process did not capture CPU RSS due truncated Windows ctypes pseudo-handle; separate CPU-only supplement exists",
                                      "Formal seed_strict() was not invoked; exact CUDA algorithm equivalence to official Worker is unverified",
                                      "Per-stage CUDA synchronize and finite checks add overhead; no unsynchronized full-epoch throughput measured"],
               "started_utc": raw["started_utc"],
               "finished_utc": raw["finished_utc"], "resource_samples": raw["resource_samples"]}
    return summary, result


def main():
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    valid = json.loads(VALID.read_text(encoding="utf-8"))
    summary, budget = calculate(raw, valid)
    for path, obj in ((SUMMARY, summary), (BUDGET, budget)):
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({s: {e:v["hours"] for e,v in b["epoch_sensitivity"].items()}
                      for s,b in budget["scenarios"].items()}, indent=2))


if __name__ == "__main__":
    main()
