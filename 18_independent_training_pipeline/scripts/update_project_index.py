"""Append Round18 status after its audit commit exists, preserving old index bytes."""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "00_project_control"


def update(audit_sha):
    if not re.fullmatch(r"[0-9a-f]{40}", audit_sha):
        raise ValueError("Expected full lowercase audit commit SHA")
    state_path = CONTROL / "PROJECT_STATE.md"
    index_path = CONTROL / "ROUND_INDEX.md"
    state = state_path.read_bytes()
    index = index_path.read_bytes()
    if b"## 2026-11-28: Round 18 independent training pipeline" in state:
        raise FileExistsError("PROJECT_STATE already contains Round18")
    if b"| 18 " in index or b"## HISTORICAL PROJECT STATUS (ROUND 16 SNAPSHOT)" in index:
        raise FileExistsError("ROUND_INDEX already contains Round18")
    if state.count(b"2026-11-24") < 1:
        raise ValueError("Old PROJECT_STATE date not found")
    state = state.replace(b"2026-11-24", b"2026-11-28", 1)
    state += ("\n## 2026-11-28: Round 18 independent training pipeline\n\n"
              f"Round 18 is archived at `18_independent_training_pipeline/` on "
              f"`audit/18-independent-training-pipeline`, audit commit `{audit_sha}`. "
              "The frozen v1.0 dataset remains 509,835 PNGs. An explicit five-class loader, "
              "SHA-guarded 11-model factory, correct/historical temporal modes, CPU/CUDA "
              "forward and no-grad loss preflight, synthetic checkpoint test and 15 unit tests "
              "passed. Engineering status is CONDITIONAL GO because no gradient epoch was "
              "permitted and optional scheduler/resume are not implemented. Formal training "
              "is NOT AUTHORIZED / NOT EXECUTED; the configuration template keeps "
              "`training_authorized=false`. See `00_project_control/ROUND_INDEX.md` and "
              "`18_independent_training_pipeline/ROUND18_FINAL_SUMMARY.md` for the next "
              "research decision. Historical conclusions above are preserved.\n").encode("utf-8")

    old_header = b"## CURRENT PROJECT STATUS"
    if index.count(old_header) != 1:
        raise ValueError("Unexpected ROUND_INDEX status header count")
    current = ("## CURRENT PROJECT STATUS\n\n"
               "- Latest completed work: Round 18 independent training pipeline and bounded "
               "pre-training validation, `18_independent_training_pipeline/`.\n"
               "- Formal dataset: 509,835 RGB 9x9 PNGs, `ILiPar-B-C-v1.0`, at "
               "`../data/15_full_build_integrity_gate/outputs/"
               "ilipar-bc-v1-full-20261127-223453/`; source build archived in "
               "`../16_full_build_execution/`.\n"
               "- Eleven registered models passed CPU/CUDA no-grad forward/loss checks; "
               "15 unit tests passed. Engineering verdict: CONDITIONAL GO. "
               "Formal training: NOT AUTHORIZED / NOT EXECUTED.\n"
               "- Next decision: approve explicit research settings and a separate bounded "
               "training-chain test before formal model comparison.\n\n"
               "## HISTORICAL PROJECT STATUS (ROUND 16 SNAPSHOT)")
    index = index.replace(old_header, current.encode("utf-8"), 1)
    lines = index.splitlines(keepends=True)
    rows = [i for i, line in enumerate(lines) if line.startswith(b"| 17 ")]
    if len(rows) != 1:
        raise ValueError("Expected exactly one Round17 index row")
    row = ("| 18 Independent training pipeline | `18_independent_training_pipeline/` | "
           "Bind frozen data/labels, 11-model registry, temporal and device adapters, "
           "guarded trainer and bounded preflight | `ROUND18_FINAL_SUMMARY.md`, "
           "`ROUND18_PRETRAINING_VALIDATION_REPORT.md`, `reports/preflight_results.json` | "
           f"Archived; `audit/18-independent-training-pipeline` audit commit `{audit_sha}`; "
           "index update is a subsequent document commit | -> Separate research settings "
           "review and training authorization |\n")
    lines.insert(rows[0] + 1, row.encode("utf-8"))
    index = b"".join(lines)
    state_path.write_bytes(state)
    index_path.write_bytes(index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audit_sha")
    update(parser.parse_args().audit_sha)
