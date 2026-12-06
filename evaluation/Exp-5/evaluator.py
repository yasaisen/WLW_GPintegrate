from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.common.runners import run_exp5


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WLW Exp-5 metric A")
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--report-reference", required=True)
    parser.add_argument("--mapping-table", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run_exp5(run_root=args.run_root, report_reference=args.report_reference, mapping_table=args.mapping_table, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
