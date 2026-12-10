from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.common.runners import run_exp6


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WLW Exp-6 metrics D/I")
    parser.add_argument("--golden-run-root", required=True)
    parser.add_argument("--bracs-roi-run-root", required=True)
    parser.add_argument("--golden-ref", required=True)
    parser.add_argument("--bracs-ref", required=True)
    parser.add_argument("--label-map", default=None, help="deprecated legacy alias map; default: none (exact, then case-folded labels)")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run_exp6(
        golden_run_root=args.golden_run_root,
        bracs_run_root=args.bracs_roi_run_root,
        golden_reference=args.golden_ref,
        bracs_reference=args.bracs_ref,
        label_map=args.label_map,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
