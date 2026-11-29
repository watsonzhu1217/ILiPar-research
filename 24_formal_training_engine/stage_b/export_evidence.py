"""Export a small review copy of an ignored synthetic run, without local usernames."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def scrub(value):
    if isinstance(value, str):
        return re.sub(r"[A-Za-z]:\\.*?\\ILiPar", "<PROJECT_ROOT>", value)
    if isinstance(value, list):
        return [scrub(item) for item in value]
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_result", type=Path)
    parser.add_argument("review_result", type=Path)
    args = parser.parse_args()
    raw = args.run_result.read_bytes()
    data = scrub(json.loads(raw.decode("utf-8")))
    data["retained_raw_result_sha256"] = hashlib.sha256(raw).hexdigest()
    args.review_result.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
