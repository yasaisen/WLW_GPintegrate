from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a Golden-D ablation input with fixed MPP")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mpp", type=float, required=True)
    args = parser.parse_args()
    if args.mpp <= 0:
        raise ValueError("--mpp must be positive")
    records = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Golden input must be a JSON array")
    output = [{**record, "MPP": args.mpp} for record in records]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(output)} records to {args.output}")


if __name__ == "__main__":
    main()
