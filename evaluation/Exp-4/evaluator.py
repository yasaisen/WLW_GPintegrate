from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.common.runners import run_exp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WLW Exp-4 metrics B/C")
    parser.add_argument("--run-root-k3", required=True)
    parser.add_argument("--run-root-k5", required=True)
    parser.add_argument("--run-root-k7", required=True)
    parser.add_argument("--mapping-table", required=True)
    parser.add_argument("--criteria-ref", required=True)
    parser.add_argument("--relevance-judgments", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--accept-unverified-judgments",
        action="store_true",
        help="release content Hit/MRR/nDCG from judgments that are not human verified (recorded in summary and config)",
    )
    args = parser.parse_args()
    run_exp4(
        run_roots={3: args.run_root_k3, 5: args.run_root_k5, 7: args.run_root_k7},
        mapping_table=args.mapping_table,
        criteria_reference=args.criteria_ref,
        judgments=args.relevance_judgments,
        output_dir=args.output_dir,
        accept_unverified_judgments=args.accept_unverified_judgments,
    )


if __name__ == "__main__":
    main()
