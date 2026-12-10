"""Exp-8: Person D extraction reproducibility (repeat runs) and golden MPP robustness."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.common.runners import run_exp8


def _named(value: str) -> tuple[str, str]:
    name, sep, path = value.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WLW Exp-8 Person D reproducibility and MPP robustness")
    parser.add_argument("--replicate", action="append", type=_named, default=[],
                        help="NAME=ROOT of a D/pipeline run whose J should be identical to the others (>=2); "
                             "ROOT may hold namespaces (<ROOT>/<ns>/cases) or cases directly")
    parser.add_argument("--mpp-variant", action="append", type=_named, default=[],
                        help="NAME=GOLDEN_RUN_ROOT (<ROOT>/cases/golden-*/J_attributes.json) for one golden MPP setting")
    parser.add_argument("--baseline-variant", help="--mpp-variant NAME used as the paired baseline")
    parser.add_argument("--golden-ref", required=True)
    parser.add_argument("--bracs-ref", required=True)
    parser.add_argument("--bracs-roi-run-root", required=True, help="BRACS ROI run root required by the shared Exp-6 loader")
    parser.add_argument("--label-map", default=None, help="deprecated legacy alias map; default: none (exact, then case-folded labels)")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    replicates, variants = dict(args.replicate), dict(args.mpp_variant)
    if len(replicates) != len(args.replicate) or len(variants) != len(args.mpp_variant):
        parser.error("duplicate NAME")
    if len(replicates) == 1:
        parser.error("--replicate needs at least two runs")
    if not replicates and not variants:
        parser.error("give --replicate and/or --mpp-variant")
    run_exp8(
        replicates=replicates, mpp_variants=variants, baseline_variant=args.baseline_variant,
        golden_reference=args.golden_ref, bracs_reference=args.bracs_ref, bracs_run_root=args.bracs_roi_run_root,
        label_map=args.label_map, output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
