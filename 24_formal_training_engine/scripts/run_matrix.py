"""Plan by default. Formal execution requires a separate bound approval record."""
import argparse
import json
import sys
from pathlib import Path

ROUND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROUND))
from engine.common import authorization_gate, disk_budget, git_identity, matrix  # noqa: E402
from engine.matrix_manager import run_matrix  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-id")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--confirm-formal-training", action="store_true")
    parser.add_argument("--check-authorization", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.check_authorization or args.execute:
        authorization_gate(args.authorization, args.confirm_formal_training,
                           code=git_identity(require_clean=True))
        if not args.matrix_id:
            parser.error("--matrix-id required")
    if args.check_authorization:
        print(json.dumps({"authorization": "PASS", "disk_budget": disk_budget()}, indent=2))
        return 0
    if args.execute:
        print(run_matrix(args.matrix_id, args.authorization, args.confirm_formal_training))
        return 0
    print(json.dumps({"status": "PLAN_ONLY", "training_authorized": False,
                      "tasks": matrix(), "disk_budget": disk_budget()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
