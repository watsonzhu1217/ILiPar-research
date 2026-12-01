"""Copy only small synthetic summaries and console logs from an ignored run."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "24_formal_training_engine/outputs"
REPORTS = Path(__file__).resolve().parents[1] / "reports"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    args = p.parse_args()
    base = args.base.resolve()
    if not base.is_relative_to(OUTPUTS.resolve()) or not base.name.startswith("round25b-"):
        raise ValueError("Only a Round 25-B ignored synthetic output is allowed")
    summary = base / "round25b_results.json"
    value = json.loads(summary.read_text(encoding="utf-8"))
    if value.get("all_passed") is not True:
        raise ValueError("Cannot publish failed run as passed evidence")
    REPORTS.mkdir(exist_ok=True)
    destination = REPORTS / "round25b_results.json"
    shutil.copyfile(summary, destination)
    rows = []
    for directory in sorted(OUTPUTS.glob(base.name + "*")):
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.log")):
            content = path.read_bytes()
            rows.append({"relative_path": path.relative_to(ROOT).as_posix(),
                         "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
                         "text": content.decode("utf-8", errors="replace")})
    logs = REPORTS / "round25b_process_logs.jsonl"
    with logs.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"summary_sha256": hashlib.sha256(summary.read_bytes()).hexdigest(),
                      "copy_exact": summary.read_bytes() == destination.read_bytes(),
                      "log_files": len(rows), "log_bytes": sum(row["bytes"] for row in rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
