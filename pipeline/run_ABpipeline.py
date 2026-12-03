"""Run the Person A -> Person B -> Person A visual-condition pipeline.

This reduced runner keeps only the text branch of the full WLW DAG:

    CaseList -> D.DxPairs -> F.Chunks -> G.VisualAttributeQueries

Person A creates D (or D is adapted from an explicitly supplied structured
report), Person B retrieves literature chunks, and Person A generates visual
attribute conditions.  Persons C, D, and E are not invoked.  Consequently,
WSI paths are retained as metadata but WSI files are never opened or mounted.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.paths import RUN_ROOT, resolve_run_path, sibling_logical_path
from contracts.runtime import (
    load_case_list_input,
    write_artifact,
    write_case_list_input,
)
from pipeline import run_pipeline as full_pipeline


INPUTS = RUN_ROOT / "input" / "pipeline"
LOGS = RUN_ROOT / "logs"

PROFILES = {
    profile: {
        stage: full_pipeline.PROFILES[profile][stage]
        for stage in (
            "report_decompose",
            "knowledge_retrieval",
            "query_generation",
        )
    }
    for profile in full_pipeline.PROFILES
}


def _load_profile_configs(profile: str) -> tuple[dict[str, Path], dict[str, dict]]:
    """Load only A/B configs and reject production bypasses or count drift."""

    configs = PROFILES[profile]
    documents: dict[str, dict] = {}
    for stage, path in configs.items():
        if not path.is_file():
            raise FileNotFoundError(f"{profile} config for {stage} is missing: {path}")
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError(f"{profile} config for {stage} must be a JSON object")
        documents[stage] = document

    if profile == "production":
        knowledge_retrieval = documents["knowledge_retrieval"]
        query_backend = documents["query_generation"].get("backend", {})
        invalid = []
        if documents["report_decompose"].get("mode") == "example":
            invalid.append("report_decompose")
        if knowledge_retrieval.get("mode") != "dense":
            invalid.append("knowledge_retrieval")
        if (
            query_backend.get("mode") != "learnable_soft_prompt"
            or query_backend.get("device_map_strategy") != "single_device"
            or query_backend.get("retry_with_canonical_dx") is not True
        ):
            invalid.append("query_generation")
        if invalid:
            raise ValueError(
                "Production AB profile contains a non-production or bypass "
                "config for: " + ", ".join(invalid)
            )
        full_pipeline._validate_production_chunk_counts(documents)

    return configs, documents


def _materialize_text_case(
    source: dict[str, Any],
    raw_case: dict[str, Any],
    data_prefix_path: Path,
) -> dict[str, Any]:
    """Create a component input without resolving or mounting WSI files.

    The A/B branch only preserves WSI identity as metadata.  Passing the local
    materialization mode deliberately avoids the full pipeline's Docker WSI
    path resolution, which exists solely for image-processing components.
    """

    return full_pipeline._materialize_case(
        source,
        raw_case,
        data_prefix_path,
        executor="local",
    )


def _generation_model_output_present(g_path: Path) -> bool:
    """Return whether G contains provenance from learned model generation."""

    artifact = json.loads(g_path.read_text(encoding="utf-8"))
    reference_versions = artifact["payload"].get("reference_versions", {})
    return "learnable_query_generation" in reference_versions


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run report decomposition, literature retrieval, and learned "
            "visual-attribute condition generation without Persons C/D/E"
        )
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default="production",
        help="production uses dense retrieval and learned generation; example is contract-test only",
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
        help="dataset directory used to resolve relative CaseList WSI paths",
    )
    parser.add_argument(
        "--literature",
        type=Path,
        default=INPUTS / "A_literature.json",
        help="Shared A.Literature artifact used for every case",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=RUN_ROOT / "output" / "ABpipeline",
        help="Output directory below sibling run/",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help="Run only this case_id; repeat to select multiple cases",
    )
    parser.add_argument(
        "--chunk_num",
        "--chunk-num",
        dest="chunk_num",
        type=full_pipeline._positive_chunk_num,
        help=(
            "override the shared Person B retrieval and Person A generation "
            "chunk count; default: read the production configs"
        ),
    )
    parser.add_argument(
        "--has-structured-report",
        action="store_true",
        help=(
            "skip report_decompose and build D.DxPairs from each case's "
            "structured_report.DxItems"
        ),
    )
    args = parser.parse_args()

    executor = args.executor or ("docker" if args.profile == "production" else "local")
    if args.profile == "production" and executor != "docker":
        raise ValueError("The production AB profile requires --executor docker")

    configs, _ = _load_profile_configs(args.profile)
    case_list_path = resolve_run_path(args.case_list)
    data_prefix_path = full_pipeline._resolve_data_prefix_path(
        args.data_prefix_path
    )
    literature = resolve_run_path(args.literature)
    artifacts = resolve_run_path(args.artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)
    runtime_configs, chunk_configuration = (
        full_pipeline._prepare_chunk_runtime_configs(
            args.profile,
            configs,
            args.chunk_num,
            artifacts,
        )
    )
    if args.profile == "production":
        full_pipeline._assert_production_literature(literature)
    source = (
        full_pipeline._load_structured_case_list_input(case_list_path)
        if args.has_structured_report
        else load_case_list_input(case_list_path)
    )

    requested = set(args.case_ids or [])
    known = {case["case_id"] for case in source["case_list"]}
    unknown = requested - known
    if unknown:
        raise ValueError(f"Unknown --case-id values: {sorted(unknown)}")

    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = LOGS / f"ABpipeline-{args.profile}-{stamp}.log"
    completed_cases: list[dict[str, Any]] = []
    skipped_cases: list[dict[str, Any]] = []
    execution_records: list[dict[str, Any]] = []
    adapter_records: list[dict[str, Any]] = []
    used_directories: set[str] = set()

    with log_path.open("w", encoding="utf-8") as log:
        log.write(
            json.dumps(
                {
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                    "pipeline": "ab-visual-condition-generation",
                    "profile": args.profile,
                    "executor": executor,
                    "case_list": sibling_logical_path(case_list_path),
                    "data_prefix_path": str(data_prefix_path),
                    "literature": sibling_logical_path(literature),
                    "has_structured_report": args.has_structured_report,
                    "chunk_configuration": chunk_configuration,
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
            f_path = case_artifacts / "F_chunks.json"
            g_path = case_artifacts / "G_queries.json"
            materialized_source = _materialize_text_case(
                source,
                raw_case,
                data_prefix_path,
            )
            write_case_list_input(materialized_source, case_input)

            print(f"\n##### case {case_id} #####", flush=True)
            case_execution: list[dict[str, Any]] = []
            adapter_record: dict[str, Any] | None = None
            if args.has_structured_report:
                print(
                    "\n=== structured report -> D.DxPairs "
                    "(report_decompose skipped) ===",
                    flush=True,
                )
                adapter_started = time.monotonic()
                write_artifact(
                    full_pipeline._build_structured_report_artifact(
                        materialized_source,
                        raw_case["structured_report"],
                        case_list_path,
                    ),
                    d_path,
                    "D.DxPairs",
                )
                adapter_record = {
                    "case_id": case_id,
                    "producer": full_pipeline.STRUCTURED_REPORT_PRODUCER,
                    "source_case_list": sibling_logical_path(case_list_path),
                    "materialized_case_input": case_input.relative_to(
                        artifacts
                    ).as_posix(),
                    "output_artifact": d_path.relative_to(artifacts).as_posix(),
                    "elapsed_seconds": round(
                        time.monotonic() - adapter_started,
                        3,
                    ),
                }
                adapter_records.append(adapter_record)
                log.write(
                    f"case {case_id}: built D.DxPairs from structured_report; "
                    "report_decompose skipped\n"
                )
                log.flush()

            stages = [
                ("knowledge_retrieval", [literature, d_path], f_path),
                ("query_generation", [d_path, f_path], g_path),
            ]
            if not args.has_structured_report:
                stages.insert(0, ("report_decompose", [case_input], d_path))

            case_skipped = False
            for stage, inputs, output in stages:
                try:
                    record = full_pipeline.run_component(
                        stage,
                        inputs,
                        output,
                        configs[stage],
                        executor=executor,
                        log=log,
                        external_wsi_mounts=[],
                        runtime_config=runtime_configs.get(stage),
                        chunk_num=(
                            chunk_configuration["effective_chunk_num"]
                            if stage in runtime_configs
                            else None
                        ),
                    )
                except subprocess.CalledProcessError as exc:
                    skip_error = full_pipeline._skippable_case_error(stage, exc)
                    if skip_error is None:
                        raise
                    error_type, reason = skip_error
                    skipped_record = {
                        "case_id": case_id,
                        "failed_stage": stage,
                        "error_type": error_type,
                        "reason": reason,
                        "case_input_path": case_input.relative_to(artifacts).as_posix(),
                        "elapsed_seconds_before_skip": round(
                            sum(item["elapsed_seconds"] for item in case_execution)
                            + (
                                adapter_record["elapsed_seconds"]
                                if adapter_record is not None
                                else 0.0
                            ),
                            3,
                        ),
                    }
                    skipped_cases.append(skipped_record)
                    skip_message = (
                        f"Skipping case {case_id}: {stage} raised "
                        f"{error_type}: {reason}"
                    )
                    print(f"\n{skip_message}", flush=True)
                    log.write(skip_message + "\n")
                    log.flush()
                    case_skipped = True
                    break
                record["case_id"] = case_id
                case_execution.append(record)
                execution_records.append(record)

            if case_skipped:
                continue

            model_output_present = _generation_model_output_present(g_path)
            completed_cases.append(
                {
                    "case_id": case_id,
                    "case_input_path": case_input.relative_to(artifacts).as_posix(),
                    "dx_pairs_path": d_path.relative_to(artifacts).as_posix(),
                    "chunks_path": f_path.relative_to(artifacts).as_posix(),
                    "visual_attribute_queries_path": g_path.relative_to(
                        artifacts
                    ).as_posix(),
                    "condition_generation_model_used": model_output_present,
                    "elapsed_seconds": round(
                        sum(item["elapsed_seconds"] for item in case_execution)
                        + (
                            adapter_record["elapsed_seconds"]
                            if adapter_record is not None
                            else 0.0
                        ),
                        3,
                    ),
                }
            )

    run_manifest = {
        "pipeline": "ab-visual-condition-generation",
        "profile": args.profile,
        "executor": executor,
        "data_prefix_path": str(data_prefix_path),
        "has_structured_report": args.has_structured_report,
        "chunk_configuration": chunk_configuration,
        "condition_generation_model_used": any(
            item["condition_generation_model_used"] for item in completed_cases
        ),
        "wsi_files_used": False,
        "case_list": sibling_logical_path(case_list_path),
        "literature_artifact": sibling_logical_path(literature),
        "log_path": sibling_logical_path(log_path),
        "completed_cases": completed_cases,
        "skipped_cases": skipped_cases,
        "component_executions": execution_records,
        "structured_report_adapters": adapter_records,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    run_manifest_path = artifacts / "run_manifest.json"
    run_manifest_path.write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"\nAB pipeline complete: {len(completed_cases)} completed, "
        f"{len(skipped_cases)} skipped. "
        f"Run manifest: {run_manifest_path}\nLog: {log_path}"
    )


if __name__ == "__main__":
    main()
