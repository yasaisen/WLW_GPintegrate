"""Run only Person A's report-decomposition stage.

This runner keeps the first text stage of the full WLW DAG:

    CaseList -> D.DxPairs

The multi-case CaseList is fanned out into the single-case inputs required by
``components.person_a.report_decompose``.  Source ``structured_report`` values
are deliberately ignored: D is always produced by parsing
``report_raw_content``.  WSI paths are retained as metadata, but WSI files are
never opened or mounted.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.paths import RUN_ROOT, resolve_run_path, sibling_logical_path
from contracts.runtime import load_case_list_input, write_case_list_input
from pipeline import run_pipeline as full_pipeline


INPUTS = RUN_ROOT / "input" / "pipeline"
LOGS = RUN_ROOT / "logs"

PROFILES = {
    profile: settings["report_decompose"]
    for profile, settings in full_pipeline.PROFILES.items()
}


def _load_profile_config(profile: str) -> Path:
    """Load and validate the selected Report Decompose config."""

    config = PROFILES[profile]
    if not config.is_file():
        raise FileNotFoundError(
            f"{profile} config for report_decompose is missing: {config}"
        )
    document = json.loads(config.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(
            f"{profile} config for report_decompose must be a JSON object"
        )
    if profile == "production" and document.get("mode") == "example":
        raise ValueError(
            "Production A profile contains an example report_decompose config"
        )
    return config


def _materialize_report_case(
    source: dict[str, Any],
    raw_case: dict[str, Any],
    data_prefix_path: Path,
) -> dict[str, Any]:
    """Create one strict Report Decompose input without resolving WSI files.

    Local materialization preserves WSI paths as metadata and applies the full
    pipeline's normal rule of removing any source ``structured_report`` before
    the component handoff.
    """

    return full_pipeline._materialize_case(
        source,
        raw_case,
        data_prefix_path,
        executor="local",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run only Person A report decomposition for every selected "
            "CaseList case"
        )
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default="production",
        help="production uses the deterministic lab_19 rules; example is contract-test only",
    )
    parser.add_argument(
        "--executor",
        choices=("docker", "local"),
        help="default: docker for production, local for example",
    )
    parser.add_argument(
        "--case-list",
        type=Path,
        default=INPUTS / "cases.json",
        help="CaseList input below the sibling run directory",
    )
    parser.add_argument(
        "--data-prefix-path",
        type=Path,
        required=True,
        help=(
            "dataset directory that CaseList WSI paths are relative to; "
            "Report Decompose records but does not open those WSI files"
        ),
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=RUN_ROOT / "output" / "Apipeline",
        help="Output directory below sibling run/",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help="Run only this case_id; repeat to select multiple cases",
    )
    args = parser.parse_args()

    executor = args.executor or (
        "docker" if args.profile == "production" else "local"
    )
    if args.profile == "production" and executor != "docker":
        raise ValueError("The production A profile requires --executor docker")

    config = _load_profile_config(args.profile)
    case_list_path = resolve_run_path(args.case_list)
    data_prefix_path = full_pipeline._resolve_data_prefix_path(
        args.data_prefix_path
    )
    artifacts = resolve_run_path(args.artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)
    source = load_case_list_input(case_list_path)

    requested = set(args.case_ids or [])
    known = {case["case_id"] for case in source["case_list"]}
    unknown = requested - known
    if unknown:
        raise ValueError(f"Unknown --case-id values: {sorted(unknown)}")

    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = LOGS / f"Apipeline-{args.profile}-{stamp}.log"
    completed_cases: list[dict[str, Any]] = []
    execution_records: list[dict[str, Any]] = []
    used_directories: set[str] = set()

    with log_path.open("w", encoding="utf-8") as log:
        log.write(
            json.dumps(
                {
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                    "pipeline": "a-report-decompose",
                    "profile": args.profile,
                    "executor": executor,
                    "case_list": sibling_logical_path(case_list_path),
                    "data_prefix_path": str(data_prefix_path),
                    "structured_report_input_used": False,
                    "wsi_files_used": False,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

        for raw_case in source["case_list"]:
            case_id = raw_case["case_id"]
            if requested and case_id not in requested:
                continue
            directory_name = full_pipeline._case_directory_name(case_id)
            if directory_name in used_directories:
                raise ValueError(
                    f"Case directory collision after normalization: {case_id!r}"
                )
            used_directories.add(directory_name)

            case_artifacts = artifacts / "cases" / directory_name
            case_input = case_artifacts / "case_input.json"
            d_path = case_artifacts / "D_dx_pairs.json"
            materialized_source = _materialize_report_case(
                source,
                raw_case,
                data_prefix_path,
            )
            write_case_list_input(materialized_source, case_input)

            print(f"\n##### case {case_id} #####", flush=True)
            record = full_pipeline.run_component(
                "report_decompose",
                [case_input],
                d_path,
                config,
                executor=executor,
                log=log,
                external_wsi_mounts=[],
            )
            record["case_id"] = case_id
            execution_records.append(record)
            completed_cases.append(
                {
                    "case_id": case_id,
                    "case_input_path": case_input.relative_to(
                        artifacts
                    ).as_posix(),
                    "dx_pairs_path": d_path.relative_to(artifacts).as_posix(),
                    "elapsed_seconds": record["elapsed_seconds"],
                }
            )

    run_manifest = {
        "pipeline": "a-report-decompose",
        "profile": args.profile,
        "executor": executor,
        "data_prefix_path": str(data_prefix_path),
        "structured_report_input_used": False,
        "wsi_files_used": False,
        "case_list": sibling_logical_path(case_list_path),
        "log_path": sibling_logical_path(log_path),
        "completed_cases": completed_cases,
        "skipped_cases": [],
        "component_executions": execution_records,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    run_manifest_path = artifacts / "run_manifest.json"
    run_manifest_path.write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"\nA pipeline complete: {len(completed_cases)} completed. "
        f"Run manifest: {run_manifest_path}\nLog: {log_path}"
    )


if __name__ == "__main__":
    main()
