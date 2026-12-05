"""Run the report/structured-report -> Person C -> Person E WLW pipeline.

This runner deliberately omits literature retrieval, visual-query generation,
and Person D.  The current Person E CLI still consumes ``H.MatchedROIs``, so a
small in-runner compatibility bridge turns Person C's ``E.ROIs`` into an H
artifact without extracting or matching visual attributes.  Every ROI on a
diagnostic pair's reference WSI is forwarded to CLEE unchanged.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from components.person_a.reference_data import load_histologic_mapping
from contracts.metadata import ensure_same_case, single_case
from contracts.paths import (
    RUN_ROOT,
    resolve_person_reference_path,
    resolve_run_path,
    sibling_logical_path,
)
from contracts.runtime import (
    load_case_list_input,
    validate_artifact,
    write_artifact,
    write_case_list_input,
)
from pipeline import run_pipeline as full_pipeline


INPUTS = RUN_ROOT / "input" / "pipeline"
LOGS = RUN_ROOT / "logs"

PROFILES = {
    profile: {
        stage: full_pipeline.PROFILES[profile][stage]
        for stage in ("report_decompose", "interest_pattern", "clee")
    }
    for profile in full_pipeline.PROFILES
}

HISTOLOGIC_MAPPING_PATH = (
    "../reference/person_a/template_ref/Histologic_Type_mappingTable.json"
)
BRIDGE_PRODUCER = "pipeline/ce-direct-bridge:1.0.0"
BRIDGE_REASON_SELECTED = "ce_direct_visual_attributes_bypassed"
BRIDGE_REASON_NONREFERENCE = "stain_not_in_reference_wsi"
BRIDGE_REASON_NO_PAIR = "no_diagnostic_pair"


def _load_profile_configs(profile: str) -> tuple[dict[str, Path], dict[str, dict]]:
    """Load the three selected configs and reject an unsafe production setup."""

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
        invalid = []
        if documents["interest_pattern"].get("mode") != "region_proposal":
            invalid.append("interest_pattern")
        if documents["clee"].get("backend", {}).get("mode") != "native":
            invalid.append("clee")
        if invalid:
            raise ValueError(
                "Production CE profile contains a non-production config for: "
                + ", ".join(invalid)
            )
        _assert_native_clee_ignores_visual_attributes(documents["clee"])

    return configs, documents


def _assert_native_clee_ignores_visual_attributes(config: Mapping[str, Any]) -> None:
    """Fail closed unless the deployed checkpoint was trained with no attrs."""

    raw_checkpoint_dir = config.get("checkpoint_dir")
    if not isinstance(raw_checkpoint_dir, str) or not raw_checkpoint_dir:
        raise ValueError("Production CE pipeline requires a CLEE checkpoint_dir")
    checkpoint_dir = resolve_person_reference_path(
        "person_e", raw_checkpoint_dir
    )
    checkpoint_config_path = checkpoint_dir / "config.json"
    if not checkpoint_config_path.is_file():
        raise FileNotFoundError(
            f"CLEE checkpoint config does not exist: {checkpoint_config_path}"
        )
    checkpoint_config = json.loads(
        checkpoint_config_path.read_text(encoding="utf-8")
    )
    if checkpoint_config.get("input_attr") is not False:
        raise ValueError(
            "CE-direct requires a CLEE checkpoint with input_attr=false; "
            f"got {checkpoint_config.get('input_attr')!r} in "
            f"{checkpoint_config_path}"
        )


def _stain_ids(case: Mapping[str, Any]) -> list[str]:
    return [
        str(stain["stain_id"])
        for block in case["tissue_blocks"]
        for stain in block["stains"]
    ]


def _normalize_clee_results(
    records: dict[str, dict[str, Any]],
    histologic_mapping: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Map Person A's histologic abbreviations to checkpoint label strings."""

    normalizations: list[dict[str, str]] = []
    record = records.get("Histologic_Type")
    if record is None:
        return normalizations
    source_result = record.get("DxResultCls")
    if not isinstance(source_result, str):
        return normalizations
    mapping_entry = histologic_mapping.get(source_result)
    if not isinstance(mapping_entry, Mapping):
        return normalizations
    target_result = mapping_entry.get("DxResult")
    if not isinstance(target_result, str) or not target_result:
        raise ValueError(
            f"Histologic mapping for {source_result!r} has no usable DxResult"
        )
    if target_result == source_result:
        return normalizations
    record["DxResultCls"] = target_result
    normalizations.append(
        {
            "DxItem": "Histologic_Type",
            "dx_pair_id": str(record["dx_pair_id"]),
            "source_DxResultCls": source_result,
            "clee_DxResultCls": target_result,
        }
    )
    return normalizations


def _bridge_event(
    *,
    status: str,
    reason: str,
    dx_pair_id: str | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        # H/I contracts currently require this stage name even though this
        # runner does not execute Person D or inspect visual attributes.
        "stage": "visual_attributes_matching_filter",
        "owner": "pipeline",
        "artifact_contract": "H.MatchedROIs",
        "action": "legality_evaluated",
        "status": status,
        "selected": status == "selected",
        "reason": reason,
        "producer": BRIDGE_PRODUCER,
    }
    if dx_pair_id is not None:
        event["dx_pair_id"] = dx_pair_id
    return event


def build_ce_bridge_artifact(
    d_artifact: dict[str, Any],
    e_artifact: dict[str, Any],
    *,
    histologic_mapping: Mapping[str, Mapping[str, Any]],
    mapping_provenance: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build a contract-compatible H without visual-attribute processing."""

    validate_artifact(d_artifact, "D.DxPairs")
    validate_artifact(e_artifact, "E.ROIs")
    case_id = ensure_same_case(d_artifact, e_artifact)
    d_payload = d_artifact["payload"]
    e_payload = e_artifact["payload"]
    if d_payload["data_mode"] != e_payload["data_mode"]:
        raise ValueError(
            "D/E data_mode values differ: "
            f"D={d_payload['data_mode']!r}, E={e_payload['data_mode']!r}"
        )
    if d_payload["DxItem_list"] != e_payload["DxItem_list"]:
        raise ValueError("D/E DxItem_list values do not match")

    d_case = single_case(d_artifact)
    e_case = single_case(e_artifact)
    d_stains = _stain_ids(d_case)
    e_stains = _stain_ids(e_case)
    if len(e_stains) != len(set(e_stains)):
        raise ValueError("E contains duplicate stain_id values")
    if set(d_stains) != set(e_stains):
        raise ValueError(
            f"D/E stain_id sets differ: D={sorted(d_stains)}, E={sorted(e_stains)}"
        )

    case = deepcopy(e_case)
    case["structured_report"] = deepcopy(d_case["structured_report"])
    records = case["structured_report"]["DxItems"]
    dx_pair_ids = [str(record["dx_pair_id"]) for record in records.values()]
    if len(dx_pair_ids) != len(set(dx_pair_ids)):
        raise ValueError("D contains duplicate dx_pair_id values")

    known_stains = set(e_stains)
    for DxItem, record in records.items():
        unknown = set(record.get("referenceWSI", [])) - known_stains
        if unknown:
            raise ValueError(
                f"{DxItem} referenceWSI names unknown stains: {sorted(unknown)}"
            )

    normalizations = _normalize_clee_results(records, histologic_mapping)
    seen_roi_ids: set[str] = set()
    selected_event_count = 0
    skipped_event_count = 0
    for block in case["tissue_blocks"]:
        for stain in block["stains"]:
            stain_id = str(stain["stain_id"])
            for roi in stain["roi_list"]:
                roi_id = str(roi["roi_id"])
                if roi_id in seen_roi_ids:
                    raise ValueError(f"E contains duplicate roi_id {roi_id!r}")
                seen_roi_ids.add(roi_id)

                if not records:
                    roi["selection_history"].append(
                        _bridge_event(
                            status="skipped",
                            reason=BRIDGE_REASON_NO_PAIR,
                        )
                    )
                    skipped_event_count += 1
                    continue

                for record in records.values():
                    dx_pair_id = str(record["dx_pair_id"])
                    reference_stains = {
                        str(value) for value in record.get("referenceWSI", [])
                    }
                    is_reference = (
                        not reference_stains or stain_id in reference_stains
                    )
                    roi["selection_history"].append(
                        _bridge_event(
                            status="selected" if is_reference else "skipped",
                            reason=(
                                BRIDGE_REASON_SELECTED
                                if is_reference
                                else BRIDGE_REASON_NONREFERENCE
                            ),
                            dx_pair_id=dx_pair_id,
                        )
                    )
                    if is_reference:
                        selected_event_count += 1
                    else:
                        skipped_event_count += 1
            stain["roi_num"] = len(stain["roi_list"])

    reference_versions = {
        "visual_attribute_template": {
            "condition_free": True,
            "visual_attributes_used": False,
            "mode": "ce_direct_bypass",
        },
        "dx_source": {
            "artifact_id": d_artifact["artifact_id"],
            "producer": d_artifact["producer"],
            "reference_versions": deepcopy(
                d_payload.get("reference_versions", {})
            ),
        },
        "roi_source": {
            "artifact_id": e_artifact["artifact_id"],
            "producer": e_artifact["producer"],
            "reference_versions": deepcopy(
                e_payload.get("reference_versions", {})
            ),
        },
        "ce_direct_bridge": {
            "producer": BRIDGE_PRODUCER,
            "visual_attribute_extraction": False,
            "visual_attribute_matching": False,
            "eligibility_policy": "all_rois_on_dx_pair_reference_wsi",
            "empty_reference_wsi_policy": "all_person_c_rois",
            "histologic_mapping": (
                deepcopy(dict(mapping_provenance))
                if mapping_provenance is not None
                else {"loaded": False}
            ),
            "DxResultCls_normalizations": normalizations,
            "roi_count": len(seen_roi_ids),
            "selected_event_count": selected_event_count,
            "skipped_event_count": skipped_event_count,
        },
    }
    payload = {
        "data_mode": d_payload["data_mode"],
        "DxItem_list": list(d_payload["DxItem_list"]),
        "reference_versions": reference_versions,
        "case_list": [case],
    }
    artifact = {
        "contract": "H.MatchedROIs",
        "schema_version": "2.0",
        "artifact_id": f"H-ce-direct-{case_id}",
        "case_id": case_id,
        "producer": BRIDGE_PRODUCER,
        "payload": payload,
    }
    validate_artifact(artifact, "H.MatchedROIs")
    return artifact


def _read_artifact(path: Path, expected_contract: str) -> dict[str, Any]:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    validate_artifact(artifact, expected_contract)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run report decomposition, Person C ROI proposal, and Person E CLEE "
            "without visual-attribute extraction or matching"
        )
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default="production",
        help="production uses native configs; example is contract-test only",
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
        "--artifacts",
        type=Path,
        default=RUN_ROOT / "output" / "CEpipeline",
        help="Output directory below sibling run/",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help="Run only this case_id; repeat to select multiple cases",
    )
    parser.add_argument(
        "--has-structured-report",
        action="store_true",
        help=(
            "skip report_decompose and build D.DxPairs from each case's "
            "structured_report.DxItems"
        ),
    )
    parser.add_argument(
        "--load-interest-pattern-path",
        type=Path,
        help=(
            "load validated Person C E_rois.json files from a prior result "
            "directory instead of running Person C"
        ),
    )
    parser.add_argument(
        "--max_roi_dxitem_inputs_per_forward",
        "--max-roi-dxitem-inputs-per-forward",
        dest="max_roi_dxitem_inputs_per_forward",
        type=full_pipeline._positive_max_roi_dxitem_inputs_per_forward,
        help="override Person E's forward-input limit; default: read config",
    )
    parser.add_argument(
        "--person-e-pp-num-gpus",
        type=full_pipeline._positive_person_e_pp_num_gpus,
        help=(
            "override Person E's CUDA device count; production defaults to "
            "PP4, while 1 explicitly selects the low-context single-GPU mode"
        ),
    )
    parser.add_argument(
        "--person-e-attention-implementation",
        choices=("flash_attention_3", "sdpa"),
        help=(
            "override Person E attention; production roi_context=500 "
            "requires flash_attention_3"
        ),
    )
    parser.add_argument(
        "--pass-to-hpc-clee",
        action="store_true",
        help="stop after H and emit an explicit handoff for HPC Person E",
    )
    args = parser.parse_args()

    load_interest_pattern_root = None
    if args.load_interest_pattern_path is not None:
        load_interest_pattern_root = (
            args.load_interest_pattern_path.expanduser().resolve()
        )
        if not load_interest_pattern_root.is_dir():
            raise ValueError(
                "--load-interest-pattern-path must be an existing directory: "
                f"{load_interest_pattern_root}"
            )

    executor = args.executor or (
        "docker" if args.profile == "production" else "local"
    )
    if args.profile == "production" and executor != "docker":
        raise ValueError("The production CE profile requires --executor docker")
    if args.pass_to_hpc_clee and args.profile != "production":
        raise ValueError("--pass-to-hpc-clee requires --profile production")
    if (
        executor == "local"
        and (
            args.max_roi_dxitem_inputs_per_forward is not None
            or args.person_e_pp_num_gpus is not None
            or args.person_e_attention_implementation is not None
        )
    ):
        raise ValueError(
            "Person E runtime overrides require docker"
        )
    if (
        args.pass_to_hpc_clee
        and (
            args.max_roi_dxitem_inputs_per_forward is not None
            or args.person_e_pp_num_gpus is not None
            or args.person_e_attention_implementation is not None
        )
    ):
        raise ValueError(
            "--pass-to-hpc-clee cannot be combined with local Person E "
            "overrides; the HPC handoff is fixed at roi_context=500 and PP4"
        )

    configs, _ = _load_profile_configs(args.profile)
    interest_pattern_settings = full_pipeline._load_interest_pattern_settings(
        configs["interest_pattern"]
    )
    if args.profile == "production":
        histologic_mapping, mapping_provenance = load_histologic_mapping(
            HISTOLOGIC_MAPPING_PATH,
            integrity_mode="enforce",
        )
    else:
        histologic_mapping, mapping_provenance = {}, None

    case_list_path = resolve_run_path(args.case_list)
    data_prefix_path = full_pipeline._resolve_data_prefix_path(
        args.data_prefix_path
    )
    artifacts = resolve_run_path(args.artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)
    clee_runtime_config, clee_configuration = (
        full_pipeline._prepare_clee_runtime_config(
            configs["clee"],
            args.max_roi_dxitem_inputs_per_forward,
            artifacts,
            requested_pp_num_gpus=args.person_e_pp_num_gpus,
            requested_attention_implementation=(
                args.person_e_attention_implementation
            ),
            materialize=executor == "docker" or args.pass_to_hpc_clee,
        )
    )
    if args.pass_to_hpc_clee:
        assert clee_runtime_config is not None
        if clee_configuration[
            "effective_max_roi_dxitem_inputs_per_forward"
        ] != 500:
            raise ValueError(
                "--pass-to-hpc-clee requires the Person E config default to be 500"
            )
        if clee_configuration["effective_pp_num_gpus"] != 4:
            raise ValueError(
                "--pass-to-hpc-clee requires the Person E config default to PP4"
            )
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
    selected_case_count = sum(
        not requested or case["case_id"] in requested
        for case in source["case_list"]
    )
    if args.pass_to_hpc_clee:
        for raw_case in source["case_list"]:
            if requested and raw_case["case_id"] not in requested:
                continue
            pending_i = (
                artifacts
                / "cases"
                / full_pipeline._case_directory_name(raw_case["case_id"])
                / "I_selected_rois.json"
            )
            if pending_i.exists():
                raise FileExistsError(
                    "Refusing to create a CLEE handoff over an existing Person E "
                    f"artifact: {pending_i}. Use a fresh --artifacts directory."
                )

    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = LOGS / f"CEpipeline-{args.profile}-{stamp}.log"
    completed_cases: list[dict[str, Any]] = []
    passed_cases: list[dict[str, Any]] = []
    skipped_cases: list[dict[str, Any]] = []
    execution_records: list[dict[str, Any]] = []
    bridge_records: list[dict[str, Any]] = []
    used_directories: set[str] = set()

    with log_path.open("w", encoding="utf-8") as log:
        log.write(
            json.dumps(
                {
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                    "pipeline": "ce-direct",
                    "profile": args.profile,
                    "executor": executor,
                    "case_list": sibling_logical_path(case_list_path),
                    "data_prefix_path": str(data_prefix_path),
                    "has_structured_report": args.has_structured_report,
                    "clee_configuration": clee_configuration,
                    "pass_to_hpc_clee": args.pass_to_hpc_clee,
                    "visual_attributes_used": False,
                    "load_interest_pattern_path": (
                        str(load_interest_pattern_root)
                        if load_interest_pattern_root is not None
                        else None
                    ),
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
            e_path = case_artifacts / "E_rois.json"
            h_path = case_artifacts / "H_ce_direct.json"
            i_path = case_artifacts / "I_selected_rois.json"
            external_wsi_mounts = (
                full_pipeline._external_wsi_mounts(
                    raw_case, data_prefix_path
                )
                if executor == "docker"
                else []
            )
            materialized_source = full_pipeline._materialize_case(
                source,
                raw_case,
                data_prefix_path,
                executor=executor,
            )
            write_case_list_input(materialized_source, case_input)

            print(f"\n##### case {case_id} #####", flush=True)
            if args.has_structured_report:
                print(
                    "\n=== structured report -> D.DxPairs "
                    "(report_decompose skipped) ===",
                    flush=True,
                )
                write_artifact(
                    full_pipeline._build_structured_report_artifact(
                        materialized_source,
                        raw_case["structured_report"],
                        case_list_path,
                    ),
                    d_path,
                    "D.DxPairs",
                )
                log.write(
                    f"case {case_id}: built D.DxPairs from structured_report; "
                    "report_decompose skipped\n"
                )
                log.flush()

            case_execution: list[dict[str, Any]] = []
            case_skipped = False
            initial_stages = [("interest_pattern", [case_input], e_path)]
            if not args.has_structured_report:
                initial_stages.insert(
                    0, ("report_decompose", [case_input], d_path)
                )
            for stage, inputs, output in initial_stages:
                record = None
                if (
                    stage == "interest_pattern"
                    and load_interest_pattern_root is not None
                ):
                    source_e = full_pipeline._resolve_loaded_interest_pattern_path(
                        load_interest_pattern_root,
                        directory_name,
                        allow_direct_artifact=selected_case_count == 1,
                    )
                    record = full_pipeline.load_interest_pattern_artifact(
                        source_e,
                        output,
                        materialized_source,
                        raw_case,
                        data_prefix_path,
                        configs[stage],
                        interest_pattern_settings,
                        log=log,
                    )
                try:
                    if record is None:
                        record = full_pipeline.run_component(
                            stage,
                            inputs,
                            output,
                            configs[stage],
                            executor=executor,
                            log=log,
                            external_wsi_mounts=external_wsi_mounts,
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
                        "case_input_path": case_input.relative_to(
                            artifacts
                        ).as_posix(),
                        "elapsed_seconds_before_skip": round(
                            sum(
                                item["elapsed_seconds"]
                                for item in case_execution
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

            print(
                "\n=== E.ROIs -> H.MatchedROIs "
                "(CE direct; visual attributes bypassed) ===",
                flush=True,
            )
            bridge_started = time.monotonic()
            h_artifact = build_ce_bridge_artifact(
                _read_artifact(d_path, "D.DxPairs"),
                _read_artifact(e_path, "E.ROIs"),
                histologic_mapping=histologic_mapping,
                mapping_provenance=mapping_provenance,
            )
            write_artifact(h_artifact, h_path, "H.MatchedROIs")
            bridge_record = {
                "case_id": case_id,
                "producer": BRIDGE_PRODUCER,
                "input_artifacts": [
                    d_path.relative_to(artifacts).as_posix(),
                    e_path.relative_to(artifacts).as_posix(),
                ],
                "output_artifact": h_path.relative_to(artifacts).as_posix(),
                "visual_attributes_used": False,
                "elapsed_seconds": round(
                    time.monotonic() - bridge_started, 3
                ),
            }
            bridge_records.append(bridge_record)
            log.write(
                f"case {case_id}: built H.MatchedROIs through "
                f"{BRIDGE_PRODUCER}; visual attributes bypassed\n"
            )
            log.flush()

            if not args.pass_to_hpc_clee:
                clee_record = full_pipeline.run_component(
                    "clee",
                    [d_path, h_path],
                    i_path,
                    configs["clee"],
                    executor=executor,
                    log=log,
                    external_wsi_mounts=external_wsi_mounts,
                    runtime_config=clee_runtime_config,
                    max_roi_dxitem_inputs_per_forward=clee_configuration[
                        "effective_max_roi_dxitem_inputs_per_forward"
                    ],
                )
                clee_record["case_id"] = case_id
                case_execution.append(clee_record)
                execution_records.append(clee_record)

            case_result = {
                "case_id": case_id,
                "case_input_path": case_input.relative_to(
                    artifacts
                ).as_posix(),
                "dx_pairs_path": d_path.relative_to(artifacts).as_posix(),
                "rois_path": e_path.relative_to(artifacts).as_posix(),
                "ce_bridge_path": h_path.relative_to(artifacts).as_posix(),
                "elapsed_seconds": round(
                    sum(
                        item["elapsed_seconds"]
                        for item in case_execution
                    )
                    + bridge_record["elapsed_seconds"],
                    3,
                ),
            }
            if args.pass_to_hpc_clee:
                passed_case = full_pipeline.build_clee_handoff_case(
                    artifacts=artifacts,
                    case_id=case_id,
                    d_path=d_path,
                    h_path=h_path,
                    i_path=i_path,
                    external_wsi_mounts=external_wsi_mounts,
                    data_prefix_path=data_prefix_path,
                )
                passed_case.update(case_result)
                passed_cases.append(passed_case)
            else:
                case_result["selected_rois_path"] = i_path.relative_to(
                    artifacts
                ).as_posix()
                completed_cases.append(case_result)

    clee_handoff_path = None
    if args.pass_to_hpc_clee:
        assert clee_runtime_config is not None
        clee_handoff_path = full_pipeline.write_clee_handoff(
            artifacts=artifacts,
            source_pipeline="ce-direct",
            cases=passed_cases,
            clee_configuration=clee_configuration,
            clee_runtime_config=clee_runtime_config,
        )

    run_manifest = {
        "pipeline": "ce-direct",
        "profile": args.profile,
        "executor": executor,
        "data_prefix_path": str(data_prefix_path),
        "has_structured_report": args.has_structured_report,
        "clee_configuration": clee_configuration,
        "pass_to_hpc_clee": args.pass_to_hpc_clee,
        "clee_handoff": (
            clee_handoff_path.relative_to(artifacts).as_posix()
            if clee_handoff_path is not None
            else None
        ),
        "load_interest_pattern_path": (
            str(load_interest_pattern_root)
            if load_interest_pattern_root is not None
            else None
        ),
        "visual_attributes_used": False,
        "case_list": sibling_logical_path(case_list_path),
        "log_path": sibling_logical_path(log_path),
        "completed_cases": completed_cases,
        "passed_cases": passed_cases,
        "skipped_cases": skipped_cases,
        "component_executions": execution_records,
        "compatibility_bridges": bridge_records,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    run_manifest_path = artifacts / "run_manifest.json"
    run_manifest_path.write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"\nCE pipeline complete: {len(completed_cases)} completed, "
        f"{len(passed_cases)} passed to HPC CLEE, "
        f"{len(skipped_cases)} skipped. "
        f"Run manifest: {run_manifest_path}\nLog: {log_path}"
    )


if __name__ == "__main__":
    main()
