from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.common.runners import run_evidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WLW Exp-3 metrics F/H (CE direct)")
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--gt-bracs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-repetitions", type=int, default=1000)
    args = parser.parse_args()
    run_evidence(experiment_id="Exp-3", run_root=args.run_root, gt_bracs=args.gt_bracs, output_dir=args.output_dir, random_repetitions=args.random_repetitions)


if __name__ == "__main__":
    main()
