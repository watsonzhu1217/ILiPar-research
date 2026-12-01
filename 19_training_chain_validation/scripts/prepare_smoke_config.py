"""Create one ignored, run-specific config after the source commit is verified."""

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "18_independent_training_pipeline"))

from pipeline.data_io import sha256_stream  # noqa: E402
from r19.config_guard import git_guard  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("Unsafe run ID")
    git_guard(args.commit)
    run_dir = HERE / "outputs/runs" / args.run_id
    if run_dir.exists():
        raise FileExistsError(run_dir)
    sample = HERE / "outputs/fixed_sample_manifest.json"
    inventory = HERE / "outputs/dataset_inventory.json"
    if not sample.is_file() or not inventory.is_file():
        raise FileNotFoundError("Complete inventory and fixed sample manifest required")
    config = json.loads((HERE / "configs/gradient_smoke_template.json").read_text(encoding="utf-8"))
    if config["training_authorized"] is not False or config["gradient_smoke_authorized"] is not False:
        raise ValueError("Committed template must be unauthorized")
    config.update({"gradient_smoke_authorized": True, "training_authorized": False,
                   "run_id": args.run_id, "experiment_id": f"r19-{args.run_id}",
                   "git_commit": args.commit,
                   "sample_manifest_sha256": sha256_stream(sample),
                   "dataset_inventory_sha256": sha256_stream(inventory),
                   "checkpoint_dir": f"19_training_chain_validation/outputs/runs/{args.run_id}/checkpoints",
                   "log_dir": f"19_training_chain_validation/outputs/runs/{args.run_id}/logs"})
    target = HERE / "outputs/configs" / f"{args.run_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"config": str(target), "sha256": sha256_stream(target),
                      "run_id": args.run_id, "git_commit": args.commit,
                      "gradient_smoke_authorized": True, "training_authorized": False}))


if __name__ == "__main__":
    main()
