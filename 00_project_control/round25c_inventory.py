"""Read-only Git tree inventory and protected-source SHA audit for Round 25-C1."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = "49140e091ea8d7925ad79663067843584e35fca0"
RESEARCH = "54975853663c67f0b0a279b1e7df05afa6b41247"
MERGE = "0a52769845e29ec9f98e8200b21739dedfe7c65a"
PROTECTED = (
    "11_dataset_builder_pilot/frozen_protocol_v1.json",
    "18_independent_training_pipeline/configs/model_registry.json",
    "20_training_protocol_hardening/configs/training_protocol_proposal.json",
    "22_core_ablation/configs/ablation_registry.json",
    "24_formal_training_engine/configs/engine_policy.json",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def tree(commit):
    result = {}
    for item in git("ls-tree", "-r", "-z", commit).split(b"\0"):
        if item:
            metadata, path = item.split(b"\t", 1)
            result[path.decode("utf-8")] = metadata.decode("ascii").split()[-1]
    return result


def main():
    main_tree, research_tree, merge_tree = map(tree, (MAIN, RESEARCH, MERGE))
    main_changed = {path: oid for path, oid in main_tree.items()
                    if path not in research_tree or research_tree[path] != oid}
    research_changed = {path: oid for path, oid in research_tree.items()
                        if path not in main_tree or main_tree[path] != oid}
    main_mismatch = [path for path, oid in main_tree.items() if merge_tree.get(path) != oid]
    research_mismatch = [path for path, oid in research_tree.items() if merge_tree.get(path) != oid]
    main_only_mismatch = [path for path in main_mismatch if path not in research_tree]
    expected_shared = {"00_project_control/PROJECT_STATE.md"}
    if main_only_mismatch or set(main_mismatch) != expected_shared or research_mismatch:
        raise AssertionError({"main_mismatch": main_mismatch, "research_mismatch": research_mismatch})
    protected = {}
    for path in PROTECTED:
        actual = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        baseline = hashlib.sha256(git("show", f"{RESEARCH}:{path}")).hexdigest()
        protected[path] = {"working_sha256": actual, "research_sha256": baseline,
                           "unchanged": actual == baseline}
    if not all(row["unchanged"] for row in protected.values()):
        raise AssertionError("Protected research file changed")
    payload = {"main": MAIN, "research": RESEARCH, "merge": MERGE,
               "main_tracked": len(main_tree), "research_tracked": len(research_tree),
               "merge_tracked": len(merge_tree), "main_changed_from_research": main_changed,
               "research_changed_from_main": research_changed,
               "main_only_preserved_in_merge": not main_only_mismatch,
               "main_shared_superseded_by_research": {path: {"main_blob": main_tree[path],
                   "research_blob": research_tree[path], "merge_blob": merge_tree[path]}
                   for path in main_mismatch},
               "research_preserved_in_merge": not research_mismatch,
               "protected": protected}
    target = ROOT / "00_project_control/ROUND25C_SHA_MANIFEST.json"
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in ("main_tracked", "research_tracked", "merge_tracked",
                                                  "main_only_preserved_in_merge", "research_preserved_in_merge")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
