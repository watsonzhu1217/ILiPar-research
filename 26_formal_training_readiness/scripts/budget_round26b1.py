"""Recalculate 39-task scenarios from immutable Round 26-B data and B.1 probes."""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "26_formal_training_readiness/reports"
OLD = json.loads((R / "round26b_budget.json").read_text(encoding="utf-8"))
SUMMARY = json.loads((R / "round26b_results.json").read_text(encoding="utf-8"))
RAW = json.loads((R / "round26b_model_timings.json").read_text(encoding="utf-8"))
PROBE = json.loads((R / "round26b1_results.json").read_text(encoding="utf-8"))
OUT = R / "round26b1_budget.json"


def q(values, percentile):
    v = sorted(values)
    pos = (len(v)-1)*percentile/100
    lo = math.floor(pos)
    return v[lo] + (v[math.ceil(pos)]-v[lo])*(pos-lo)


def choose(values, scenario):
    if scenario == "optimistic":
        return statistics.median(values)
    if scenario == "baseline":
        return statistics.mean(values)
    if scenario == "conservative":
        return q(values, 95)
    raise KeyError(scenario)


def calculate():
    if len(PROBE["children"]["strict"]["models"]) != 13:
        raise ValueError("Incomplete strict probe")
    results = {"basis": {"round26b_budget_sha256": None, "old_budget_preserved": True,
                         "train_batches": OLD["basis"]["train_batches_per_epoch"],
                         "val_batches": OLD["basis"]["val_batches_per_epoch"],
                         "tasks": 39, "epochs_sensitivity": [10, 20, 30],
                         "interpretation": "Scenario arithmetic, not statistical confidence intervals or measured full epochs"},
               "scenarios": {}}
    import hashlib
    results["basis"]["round26b_budget_sha256"] = hashlib.sha256((R / "round26b_budget.json").read_bytes()).hexdigest()
    for scenario, old in OLD["scenarios"].items():
        factor = old["factor_on_measured_components"]
        models = {}
        for name, previous in old["per_model"].items():
            raw = SUMMARY["model_summary"][name]
            strict = PROBE["children"]["strict"]["models"][name]
            default = PROBE["children"]["default"]["models"][name]
            strict_train = choose([r["forward_loss_seconds"]+r["backward_seconds"] for r in strict["train"]], scenario)
            default_train = choose([r["forward_loss_seconds"]+r["backward_seconds"] for r in default["train"]], scenario)
            strict_val = choose([r["forward_loss_seconds"] for r in strict["val"]], scenario)
            default_val = choose([r["forward_loss_seconds"] for r in default["val"]], scenario)
            train_ratio = strict_train/default_train
            val_ratio = strict_val/default_val
            # Original raw synchronized full batches already include forward,
            # backward, image loading, transfer, loss finite checks and zero_grad.
            raw_train_compute = raw["train"]["forward_loss_seconds"][{"optimistic":"median","baseline":"mean","conservative":"p95"}[scenario]] + raw["train"]["backward_seconds"][{"optimistic":"median","baseline":"mean","conservative":"p95"}[scenario]]
            raw_val_compute = raw["val"]["forward_loss_seconds"][{"optimistic":"median","baseline":"mean","conservative":"p95"}[scenario]]
            strict_delta_train = max(0.0, train_ratio-1.0)*raw_train_compute
            strict_delta_val = max(0.0, val_ratio-1.0)*raw_val_compute
            grad = choose([r["gradient_check_seconds"] for r in strict["train"]], scenario)
            param = choose([r["synthetic_parameter_check_seconds"] for r in strict["train"]], scenario)
            train_float = choose([r["loss_float_seconds"] for r in strict["train"]], scenario)
            metric = choose([r["metric_update_seconds"] for r in strict["val"]], scenario)
            val_float = choose([r["loss_float_seconds"] for r in strict["val"]], scenario)
            skip = PROBE["children"]["strict"]["one_time"]["heartbeat_skip_seconds"]
            extra_train = factor*(strict_delta_train+grad+param+train_float+skip)
            extra_val = factor*(strict_delta_val+metric+val_float+skip)
            train_batch = previous["train_batch_seconds"]+extra_train
            val_batch = previous["val_batch_seconds"]+extra_val
            one_time = PROBE["children"]["strict"]["one_time"]
            # Two forced boundary heartbeats plus estimated 30-second interval
            # writes. Exact count needs a real full epoch.
            old_epoch = previous["epoch_seconds"]
            heartbeat_writes = 2+math.ceil(old_epoch/30)
            iterator_add = sum(statistics.mean([w[split]["iterator_construct_seconds"]
                                                for w in RAW["models"][name]["windows"].values()])
                               for split in ("train", "val"))
            # Round 26-B's schema-valid checkpoint save already validates the
            # training-config digest. Do not add the separate digest probe.
            epoch_add = one_time["rng_capture_seconds"] + iterator_add
            epoch_add += heartbeat_writes*one_time["heartbeat_forced_write_seconds"]
            epoch = OLD["basis"]["train_batches_per_epoch"]*train_batch + OLD["basis"]["val_batches_per_epoch"]*val_batch
            epoch += previous["checkpoint_per_epoch_seconds_last_plus_best"] + previous["unmeasured_epoch_extra_assumed_seconds"] + epoch_add
            models[name] = {"previous_epoch_seconds": old_epoch, "epoch_seconds": epoch,
                            "train_batch_seconds": train_batch, "val_batch_seconds": val_batch,
                            "add_per_train_batch_seconds": {"strict_compute_delta": factor*strict_delta_train,
                                                           "gradient_finite_check": factor*grad,
                                                           "independent_parameter_finite_check": factor*param,
                                                           "loss_float": factor*train_float,
                                                           "heartbeat_skip": factor*skip},
                            "add_per_val_batch_seconds": {"strict_compute_delta": factor*strict_delta_val,
                                                         "metric_update": factor*metric,
                                                         "loss_float": factor*val_float,
                                                         "heartbeat_skip": factor*skip},
                            "strict_to_default_synthetic_compute_ratio": {"train": train_ratio, "val": val_ratio},
                            "add_per_epoch_seconds": epoch_add,
                            "iterator_creation_seconds": iterator_add,
                            "checkpoint_metadata_digest_measured_but_not_added_seconds": one_time["checkpoint_metadata_digest_seconds"],
                            "assumed_forced_heartbeat_writes_per_epoch": heartbeat_writes,
                            "adam_already_in_previous_train_batch": True,
                            "checkpoint_already_in_previous_epoch": True}
        tasks = []
        for task in old["tasks_39"]:
            model = task["model"]
            tasks.append({"model": model, "seed": task["seed"], "epoch_seconds": models[model]["epoch_seconds"],
                          **{f"hours_{n}_epochs": n*models[model]["epoch_seconds"]/3600 for n in (10,20,30)}})
        scenarios = {}
        for n in (10,20,30):
            hours = (sum(t["epoch_seconds"]*n for t in tasks)+old["startup_seconds_for_39_tasks"])/3600
            scenarios[str(n)] = {"hours": hours, "days_24h": hours/24,
                                 "days_12h": hours/12, "days_8h": hours/8}
        results["scenarios"][scenario] = {"per_model": models, "tasks_39": tasks,
                                          "epoch_sensitivity": scenarios,
                                          "startup_seconds_for_39_tasks": old["startup_seconds_for_39_tasks"],
                                          "long_run_factor_from_round26b": factor,
                                          "unmeasured_epoch_extra_assumed_seconds": old["epoch_extra_assumed_seconds"]}
    return results


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    result = calculate()
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({s:{e:round(v["hours"],2) for e,v in row["epoch_sensitivity"].items()}
                      for s,row in result["scenarios"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
