"""Freeze five groups of 100 equally spaced existing PNG names before inference.

Run from the workspace root with:
  & '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\06_targeted_validation\build_sample_manifest.py'
Only directory entries are enumerated; no image is decoded here.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "LiPar-main" / "DataProcessing" / "data_sequential_img"
OUTPUT = Path(__file__).with_name("sample_manifest.json")
GROUPS = (
    ("main_normal", "test/0"),
    ("dos_normal", "0_test/0_1"),
    ("fuzzy_normal", "0_test/0_2"),
    ("gear_normal", "0_test/0_3"),
    ("rpm_normal", "0_test/0_4"),
)


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    manifest = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\06_targeted_validation\build_sample_manifest.py'",
        "selection_rule": "Sort existing numeric PNG stems; select zero-based positions floor(i*(N-1)/99) for i=0..99.",
        "sampling_seed": None,
        "true_label": "normal (class 0)",
        "groups": [],
    }
    for group_name, relative in GROUPS:
        directory = DATA / relative
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        # Directory metadata only; the images are not opened during selection.
        with __import__("os").scandir(directory) as entries:
            numbered = sorted(
                int(entry.name[:-4]) for entry in entries
                if entry.is_file() and entry.name.lower().endswith(".png")
                and entry.name[:-4].isdigit()
            )
        if len(numbered) < 100 or len(numbered) != len(set(numbered)):
            raise ValueError(f"Expected at least 100 distinct numeric PNGs: {directory}")
        positions = [i * (len(numbered) - 1) // 99 for i in range(100)]
        chosen = [numbered[position] for position in positions]
        paths = [str((directory / f"{stem}.png").relative_to(ROOT)).replace("\\", "/")
                 for stem in chosen]
        if not all((ROOT / path).is_file() for path in paths):
            raise FileNotFoundError(f"Selected image disappeared in {directory}")
        manifest["groups"].append({
            "group": group_name, "directory": str(directory.relative_to(ROOT)).replace("\\", "/"),
            "available_numeric_png_count": len(numbered),
            "minimum_stem": numbered[0], "maximum_stem": numbered[-1],
            "sample_count": len(paths), "selected_stems": chosen, "paths": paths,
        })
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"output": str(OUTPUT.relative_to(ROOT)), "commit": commit,
                      "groups": [{"name": g["group"], "available": g["available_numeric_png_count"],
                                  "selected": g["sample_count"], "range": [g["minimum_stem"], g["maximum_stem"]]}
                                 for g in manifest["groups"]]}, indent=2))


if __name__ == "__main__":
    main()
