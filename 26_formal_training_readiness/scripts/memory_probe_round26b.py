"""Supplemental CPU working-set sampling; enumerate names, decode zero PNG."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "26_formal_training_readiness/scripts"))
from benchmark_round26b import datasets_with_counter, process_rss, verify_identity
from engine.common import MODELS, matrix
from engine.worker import _make_model


def main():
    output = ROOT / "26_formal_training_readiness/reports/round26b_cpu_memory_supplement.json"
    if output.exists():
        raise FileExistsError(output)
    identity = verify_identity()
    counts = {"train": 0, "val": 0, "test": 0}
    samples = {"started_utc": datetime.now(timezone.utc).isoformat(),
               "before_enumeration": process_rss()}
    datasets, listing = datasets_with_counter(counts)
    samples["after_enumeration"] = process_rss()
    tasks = {t["model"]: t for t in matrix() if t["seed"] == 20261128}
    model_rows = {}
    for name in MODELS:
        model, _, _ = _make_model(tasks[name])
        model_rows[name] = process_rss()
        del model
    output.write_text(json.dumps({"kind": "supplemental_cpu_only_memory_probe",
                                  "note": "Original bounded timing process did not capture RSS because a Windows ctypes handle was truncated. This probe enumerates Train/Val filenames and constructs CPU models but decodes zero PNG; values are not synchronous with GPU timing.",
                                  "commit": identity["commit"], "actual_png_reads": counts,
                                  "dataset_enumeration": listing, "samples": samples,
                                  "model_cpu_construction_working_set": model_rows},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
