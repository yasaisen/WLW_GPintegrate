"""Exp-9: runtime cost and completion/failure accounting across experiment runs (manifest-based)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.common.runners import run_exp9


def _named(value: str) -> tuple[str, str]:
    name, sep, path = value.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError("expected NAME=RUN_ROOT")
    return name, path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WLW Exp-9 runtime cost and failure accounting")
    parser.add_argument("--run-root", action="append", type=_named, required=True,
                        help="NAME=RUN_ROOT containing run_manifest.json (repeatable)")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    roots = dict(args.run_root)
    if len(roots) != len(args.run_root):
        parser.error("duplicate --run-root names")
    run_exp9(run_roots=roots, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
