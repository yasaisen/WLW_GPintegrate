from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.common.runners import run_evidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WLW Exp-1 metrics E/F/G/H")
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--gt-bracs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-repetitions", type=int, default=1000)
    parser.add_argument("--exp2-evaluation-dir")
    parser.add_argument("--exp3-evaluation-dir")
    args = parser.parse_args()
    comparisons = {
        name: path
        for name, path in (("Exp-2", args.exp2_evaluation_dir), ("Exp-3", args.exp3_evaluation_dir))
        if path
    }
    run_evidence(
        experiment_id="Exp-1",
        run_root=args.run_root,
        gt_bracs=args.gt_bracs,
        output_dir=args.output_dir,
        random_repetitions=args.random_repetitions,
        comparison_dirs=comparisons or None,
    )


if __name__ == "__main__":
    main()
