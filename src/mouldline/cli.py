"""mouldline: fit the detector, report it, and simulate the line."""
from __future__ import annotations

import argparse
import json
import sys

from . import evaluate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mouldline", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="fit, report and simulate")
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--target-recall", type=float, default=0.95)

    args = parser.parse_args(argv)
    if args.command == "run":
        report = evaluate.run(limit=args.limit, target_recall=args.target_recall)
        print(json.dumps({k: v for k, v in report.items() if k != "importance"}, indent=2)[:3000])
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
