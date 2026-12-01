"""Future CLI, intentionally inert without two independent authorization gates."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.trainer import run_training  # noqa: E402
from run_preflight import run as run_preflight  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] /
                                                 "configs/training_config_template.json"))
    parser.add_argument("--execute-training", action="store_true", default=False)
    args = parser.parse_args()
    if not args.execute_training:
        report = run_preflight(output_path=None)
        print(json.dumps({"mode": "preflight_only", "status": report["status"],
                          "models": len(report["models"]), "training_executed": False}))
        return
    run_training(args.config, execute_training=True)


if __name__ == "__main__":
    main()
