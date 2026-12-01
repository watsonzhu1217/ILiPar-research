"""Run Round 25-B and prior synthetic-only regressions with exact evidence."""
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[1]
REPORTS = HERE / "reports"
REPORTS.mkdir(exist_ok=True)
GROUPS = {
    "round25b_retry": ["-m", "unittest", "discover", "-s", "25_formal_training_integration/tests",
                       "-p", "test_round25b_retry.py", "-v"],
    "round25a1": ["-m", "unittest", "discover", "-s", "25_formal_training_integration/tests",
                  "-p", "test_round25a1.py", "-v"],
    "round25a": ["-m", "unittest", "discover", "-s", "25_formal_training_integration/tests",
                 "-p", "test_round25a.py", "-v"],
    "round24a": ["-m", "unittest", "discover", "-s", "24_formal_training_engine/tests",
                 "-p", "test_stage_a.py", "-v"],
    "round24c": ["-m", "unittest", "discover", "-s", "24_formal_training_engine/stage_b",
                 "-p", "test_round24c_io.py", "-v"],
    "round24b": ["24_formal_training_engine/stage_b/run_stage_b.py"],
}
PROTECTED = [
    "20_training_protocol_hardening/configs/training_protocol_proposal.json",
    "22_core_ablation/configs/ablation_registry.json",
    "11_dataset_builder_pilot/frozen_protocol_v1.json",
    "18_independent_training_pipeline/pipeline/data_io.py",
    "19_training_chain_validation/r19/early_stopping.py",
    "20_training_protocol_hardening/r20/reproducibility.py",
    "21_formal_training_readiness/r21/cuda_resume.py",
    "24_formal_training_engine/configs/engine_policy.json",
]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8").strip()


def main():
    head = git("rev-parse", "HEAD")
    if head != "d1c7ddec0fc999d6b32880f446088e68085132e7":
        raise RuntimeError(f"Unexpected baseline: {head}")
    result = {"scope": "ROUND25B_SYNTHETIC_ONLY", "baseline_commit": head,
              "branch": git("branch", "--show-current"), "python": sys.executable,
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "groups": {}, "protected": {}}
    for name, args in GROUPS.items():
        command = [sys.executable, "-B", *args]
        start = time.monotonic()
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                   errors="replace", timeout=420)
        output = completed.stdout + completed.stderr
        log = REPORTS / f"round25b_{name}.log"
        log.write_text(output, encoding="utf-8")
        count = re.search(r"Ran (\d+) tests", output)
        row = {"command": command, "native_exit_code": completed.returncode,
               "duration_seconds": round(time.monotonic() - start, 3),
               "test_count": int(count.group(1)) if count else None,
               "log_path": str(log.relative_to(ROOT)).replace("\\", "/"),
               "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
        if name == "round24b" and completed.returncode == 0:
            stage = json.loads(completed.stdout)
            stage_result = json.loads((Path(stage["base"]) / "stage_b_results.json").read_text(encoding="utf-8"))
            row["checks"] = {key: value["pass"] for key, value in stage_result["checks"].items()}
            row["stage_result_sha256"] = hashlib.sha256(
                (Path(stage["base"]) / "stage_b_results.json").read_bytes()).hexdigest()
            row["ignored_output_dir"] = stage["base"]
        result["groups"][name] = row
        print(f"{name}: exit={completed.returncode} tests={row['test_count']} seconds={row['duration_seconds']}", flush=True)
        if completed.returncode != 0 or (name == "round24b" and not all(row["checks"].values())):
            break
    for rel in PROTECTED:
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        baseline = hashlib.sha256(subprocess.check_output(["git", "show", f"{head}:{rel}"], cwd=ROOT)).hexdigest()
        result["protected"][rel] = {"sha256": actual, "matches_baseline": actual == baseline}
    policy = json.loads((ROOT / "24_formal_training_engine/configs/engine_policy.json").read_text(encoding="utf-8"))
    result["training_authorized"] = policy["training_authorized"]
    result["formal_optimizer_steps"] = 0
    result["test_png_opened"] = False
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    result["all_passed"] = (len(result["groups"]) == len(GROUPS)
                            and all(row["native_exit_code"] == 0 for row in result["groups"].values())
                            and all(row["matches_baseline"] for row in result["protected"].values())
                            and policy["training_authorized"] is False)
    destination = REPORTS / "round25b_regression_results.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"all_passed={result['all_passed']} result={destination}", flush=True)
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
