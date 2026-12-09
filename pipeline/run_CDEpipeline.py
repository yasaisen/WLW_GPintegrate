"""Run the report/structured-report -> Person C -> Person D -> Person E pipeline.

Literature retrieval and learned visual-condition generation are deliberately
omitted.  Instead, this runner adapts the fixed type-level diagnostic criteria
from the file supplied through ``--visualattr-condition-path`` into a canonical
``G.VisualAttributeQueries`` artifact.  Person D still performs real visual-
attribute extraction and matching before Person E evaluates evidence.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from components.person_d.mapping import load_acceptance
from contracts.histologic_type import require_canonical_histologic_type
from contracts.metadata import single_case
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
        for stage in (
            "report_decompose",
            "interest_pattern",
            "visual_attribute_extraction",
            "visual_filter",
            "clee",
        )
    }
    for profile in full_pipeline.PROFILES
}

STATIC_QUERY_PRODUCER = "pipeline/static-type-level-query-adapter:1.0.0"
CONDITION_LABELS = {
    "Must_True",
    "Must_False",
    "High_Possibly_True",
    "Low_Possibly_True",
    "Negligible",
    "Not_Mentioned",
}


def _load_profile_configs(profile: str) -> tuple[dict[str, Path], dict[str, dict]]:
    """Load the selected configs and reject bypasses in production."""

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
        if documents["visual_attribute_extraction"].get("mode") != "native":
            invalid.append("visual_attribute_extraction")
        visual_filter = documents["visual_filter"]
        if (
            visual_filter.get("mode") != "native"
            or visual_filter.get("matching", {}).get("enable") is not True
        ):
            invalid.append("visual_filter")
        if documents["clee"].get("backend", {}).get("mode") != "native":
            invalid.append("clee")
        if invalid:
            raise ValueError(
                "Production CDE profile contains a non-production or bypass "
                "config for: " + ", ".join(invalid)
            )
        _assert_native_clee_ignores_visual_attributes(documents["clee"])

    return configs, documents


def _assert_native_clee_ignores_visual_attributes(config: Mapping[str, Any]) -> None:
    """Fail closed unless the deployed CLEE checkpoint has input_attr=false."""

    raw_checkpoint_dir = config.get("checkpoint_dir")
    if not isinstance(raw_checkpoint_dir, str) or not raw_checkpoint_dir:
        raise ValueError("Production CDE pipeline requires a CLEE checkpoint_dir")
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
            "CDE pipeline requires a CLEE checkpoint with input_attr=false; "
            f"got {checkpoint_config.get('input_attr')!r} in "
            f"{checkpoint_config_path}"
        )


def _validate_static_criterion(
    criterion: Mapping[str, Any],
    *,
    index: int,
    target_version: str,
) -> None:
    context = f"static criteria[{index}]"
    if criterion.get("type") != "diagnosticCriteria":
        raise ValueError(f"{context} must have type='diagnosticCriteria'")
    if criterion.get("DxItem") != "Histologic_Type":
        raise ValueError(f"{context} must target Histologic_Type")
    type_level = criterion.get("typeLevel_idx")
    if not isinstance(type_level, int) or isinstance(type_level, bool) or type_level < 0:
        raise ValueError(f"{context} requires a non-negative typeLevel_idx")
    dx_result = criterion.get("DxResult")
    if not isinstance(dx_result, str) or not dx_result:
        raise ValueError(f"{context} requires a non-empty DxResult")
    source_version = criterion.get("version")
    if source_version not in {"1.2.0", target_version}:
        raise ValueError(
            f"{context} declares unsupported version {source_version!r}; "
            f"expected '1.2.0' or {target_version!r}"
        )
    attr_conditions = criterion.get("attrConditions")
    if (
        not isinstance(attr_conditions, list)
        or set(attr_conditions) != CONDITION_LABELS
        or len(attr_conditions) != len(CONDITION_LABELS)
    ):
        raise ValueError(f"{context} has an invalid attrConditions vocabulary")
    option_types = criterion.get("optionTypes")
    if (
        not isinstance(option_types, list)
        or not option_types
        or any(not isinstance(value, str) or not value for value in option_types)
    ):
        raise ValueError(f"{context} has an invalid optionTypes list")

    visual_attrs = criterion.get("visualAttrs")
    if not isinstance(visual_attrs, Mapping) or not visual_attrs:
        raise ValueError(f"{context} requires visualAttrs")
    for category, attributes in visual_attrs.items():
        if not isinstance(category, str) or not category:
            raise ValueError(f"{context} contains an invalid category name")
        if not isinstance(attributes, Mapping) or not attributes:
            raise ValueError(f"{context}.{category} requires attributes")
        for attribute, spec in attributes.items():
            attribute_context = f"{context}.{category}.{attribute}"
            if not isinstance(attribute, str) or not attribute:
                raise ValueError(f"{context}.{category} has an invalid attribute")
            if not isinstance(spec, Mapping):
                raise ValueError(f"{attribute_context} must be an object")
            options = spec.get("options")
            conditions = spec.get("conditions")
            option_type = spec.get("type")
            if (
                not isinstance(options, list)
                or not options
                or len(options) != len(set(options))
                or any(not isinstance(value, str) or not value for value in options)
            ):
                raise ValueError(f"{attribute_context} has invalid options")
            if not isinstance(option_type, str) or not option_type:
                raise ValueError(f"{attribute_context} requires a type")
            if not isinstance(conditions, Mapping) or set(conditions) != set(options):
                raise ValueError(
                    f"{attribute_context} conditions must cover every option"
                )
            illegal = sorted(
                {
                    repr(value)
                    for value in conditions.values()
                    if not isinstance(value, str) or value not in CONDITION_LABELS
                }
            )
            if illegal:
                raise ValueError(
                    f"{attribute_context} has illegal conditions: {illegal}"
                )


def load_static_criteria(
    raw_path: str | Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load, validate, and version-normalize the fixed type-level criteria."""

    path = Path(raw_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Static type-level criteria do not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Static type-level criteria must be a file: {path}")
    raw = path.read_bytes()
    document = json.loads(raw.decode("utf-8"))
    if not isinstance(document, list) or not document:
        raise ValueError("Static type-level criteria must be a non-empty array")

    acceptance = load_acceptance()
    target_version = acceptance.get("criteria_version")
    if not isinstance(target_version, str) or not target_version:
        raise ValueError("Person D mapping acceptance has no criteria_version")

    by_result: dict[str, dict[str, Any]] = {}
    seen_levels: set[int] = set()
    source_versions: set[str] = set()
    normalized_count = 0
    for index, raw_criterion in enumerate(document):
        if not isinstance(raw_criterion, Mapping):
            raise ValueError(f"static criteria[{index}] must be an object")
        _validate_static_criterion(
            raw_criterion,
            index=index,
            target_version=target_version,
        )
        criterion = deepcopy(dict(raw_criterion))
        source_version = str(criterion["version"])
        source_versions.add(source_version)
        if source_version != target_version:
            criterion["version"] = target_version
            normalized_count += 1

        dx_result = str(criterion["DxResult"])
        require_canonical_histologic_type(
            dx_result,
            context=f"static criteria[{index}].DxResult",
        )
        type_level = int(criterion["typeLevel_idx"])
        if dx_result in by_result:
            raise ValueError(f"Duplicate static DxResult: {dx_result!r}")
        if type_level in seen_levels:
            raise ValueError(f"Duplicate static typeLevel_idx: {type_level}")
        by_result[dx_result] = criterion
        seen_levels.add(type_level)

    expected_levels = set(range(len(document)))
    if seen_levels != expected_levels:
        raise ValueError(
            "Static typeLevel_idx values must be contiguous from zero; "
            f"expected={sorted(expected_levels)}, actual={sorted(seen_levels)}"
        )

    try:
        source_path = sibling_logical_path(path)
    except ValueError:
        source_path = str(path)

    provenance = {
        "source_name": path.name,
        "source_path": source_path,
        "sha256": sha256(raw).hexdigest(),
        "source_declared_versions": sorted(source_versions),
        "emitted_criteria_version": target_version,
        "version_normalization": {
            "applied": normalized_count > 0,
            "normalized_record_count": normalized_count,
            "preserved_fields": ["visualAttrs", "typeLevel_idx", "DxResult"],
        },
        "criteria_count": len(by_result),
        "condition_source": "fixed_type_level_reference",
    }
    return by_result, provenance


def _mapped_static_result(
    dx_result: object,
    criteria_by_result: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """Canonical DxResultCls values index the type-level criteria directly."""

    if not isinstance(dx_result, str) or not dx_result:
        return None
    return dx_result if dx_result in criteria_by_result else None


def build_static_query_artifact(
    d_artifact: dict[str, Any],
    *,
    criteria_by_result: Mapping[str, Mapping[str, Any]],
    criteria_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Build G from D using fixed criteria and no literature/model generation."""

    validate_artifact(d_artifact, "D.DxPairs")
    case_id = d_artifact["case_id"]
    payload = deepcopy(d_artifact["payload"])
    case = single_case(d_artifact)
    output_case = payload["case_list"][0]
    records = output_case["structured_report"]["DxItems"]
    source_records = case["structured_report"]["DxItems"]
    mapping_source = (
        f"{criteria_provenance['source_path']}#sha256="
        f"{criteria_provenance['sha256']}"
    )
    mappings: list[dict[str, Any]] = []
    query_index = 1

    for DxItem, record in records.items():
        record["visualAttrQueries"] = []
        if DxItem != "Histologic_Type":
            continue
        source_result = source_records[DxItem].get("DxResultCls")
        mapped_result = _mapped_static_result(source_result, criteria_by_result)
        criterion = (
            deepcopy(dict(criteria_by_result[mapped_result]))
            if mapped_result is not None
            else None
        )
        status = "mapped" if criterion is not None else "unmapped"
        query_id = f"{case_id}-static-query-{query_index:03d}"
        query_index += 1
        record["visualAttrQueries"].append(
            {
                "query_id": query_id,
                "dx_pair_id": record["dx_pair_id"],
                "text": (
                    f"Apply fixed visual-attribute criteria for {mapped_result}."
                    if mapped_result is not None
                    else "No fixed visual-attribute criteria are available."
                ),
                "criteria_status": status,
                "diagnosticCriteria": criterion,
                "mapping_source": mapping_source,
                "chunk_ids": [],
            }
        )
        mappings.append(
            {
                "dx_pair_id": str(record["dx_pair_id"]),
                "source_DxResultCls": deepcopy(source_result),
                "mapped_DxResult": mapped_result,
                "criteria_status": status,
                "typeLevel_idx": (
                    int(criterion["typeLevel_idx"])
                    if criterion is not None
                    else None
                ),
            }
        )

    references = payload.setdefault("reference_versions", {})
    own_references = {
        # Person D/E use this key as the current-provenance gate.  This source
        # is intentionally condition-full and fixed, not model-generated.
        "visual_attribute_template": {
            **deepcopy(dict(criteria_provenance)),
            "condition_free": False,
        },
        "static_type_level_query_adapter": {
            "producer": STATIC_QUERY_PRODUCER,
            "literature_retrieval_used": False,
            "condition_generation_model_used": False,
            "mappings": mappings,
        },
    }
    collisions = set(own_references) & set(references)
    if collisions:
        raise ValueError(
            f"D reference_versions already defines {sorted(collisions)}"
        )
    references.update(own_references)

    artifact = {
        "contract": "G.VisualAttributeQueries",
        "schema_version": "2.0",
        "artifact_id": f"G-static-{case_id}",
        "case_id": case_id,
        "producer": STATIC_QUERY_PRODUCER,
        "payload": payload,
    }
    validate_artifact(artifact, "G.VisualAttributeQueries")
    return artifact


def _read_artifact(path: Path, expected_contract: str) -> dict[str, Any]:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    validate_artifact(artifact, expected_contract)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run report decomposition and Persons C/D/E using fixed type-level "
            "visual-attribute criteria instead of generated conditions"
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
        "--visualattr-condition-path",
        type=Path,
        required=True,
        help=(
            "required JSON file containing fixed type-level visual-attribute "
            "conditions"
        ),
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=RUN_ROOT / "output" / "CDEpipeline",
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
        "--load-visual-attribute-path",
        type=Path,
        help=(
            "load validated Person D J_attributes.json files from a prior "
            "pipeline result directory instead of running extraction"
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
    load_visual_attribute_root = None
    if args.load_visual_attribute_path is not None:
        load_visual_attribute_root = (
            args.load_visual_attribute_path.expanduser().resolve()
        )
        if not load_visual_attribute_root.is_dir():
            raise ValueError(
                "--load-visual-attribute-path must be an existing directory: "
                f"{load_visual_attribute_root}"
            )

    executor = args.executor or (
        "docker" if args.profile == "production" else "local"
    )
    if args.profile == "production" and executor != "docker":
        raise ValueError("The production CDE profile requires --executor docker")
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
    visual_attribute_settings = (
        full_pipeline._load_visual_attribute_settings(
            configs["visual_attribute_extraction"]
        )
        if load_visual_attribute_root is not None
        else None
    )
    criteria_by_result, criteria_provenance = load_static_criteria(
        args.visualattr_condition_path
    )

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
    preflighted_visual_attributes: dict[str, dict[str, Any]] = {}
    if load_visual_attribute_root is not None:
        assert visual_attribute_settings is not None
        preflighted_visual_attributes = (
            full_pipeline.preflight_visual_attribute_artifacts(
                load_visual_attribute_root,
                source,
                requested,
                selected_case_count=selected_case_count,
                loaded_interest_pattern_root=load_interest_pattern_root,
                data_prefix_path=data_prefix_path,
                executor=executor,
                interest_pattern_settings=interest_pattern_settings,
                visual_attribute_settings=visual_attribute_settings,
            )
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
    log_path = LOGS / f"CDEpipeline-{args.profile}-{stamp}.log"
    completed_cases: list[dict[str, Any]] = []
    passed_cases: list[dict[str, Any]] = []
    skipped_cases: list[dict[str, Any]] = []
    execution_records: list[dict[str, Any]] = []
    adapter_records: list[dict[str, Any]] = []
    used_directories: set[str] = set()

    with log_path.open("w", encoding="utf-8") as log:
        log.write(
            json.dumps(
                {
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                    "pipeline": "cde-static-criteria",
                    "profile": args.profile,
                    "executor": executor,
                    "case_list": sibling_logical_path(case_list_path),
                    "data_prefix_path": str(data_prefix_path),
                    "has_structured_report": args.has_structured_report,
                    "clee_configuration": clee_configuration,
                    "pass_to_hpc_clee": args.pass_to_hpc_clee,
                    "condition_generation_model_used": False,
                    "static_criteria": criteria_provenance,
                    "load_interest_pattern_path": (
                        str(load_interest_pattern_root)
                        if load_interest_pattern_root is not None
                        else None
                    ),
                    "load_visual_attribute_path": (
                        str(load_visual_attribute_root)
                        if load_visual_attribute_root is not None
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
            g_path = case_artifacts / "G_static_queries.json"
            j_path = case_artifacts / "J_attributes.json"
            h_path = case_artifacts / "H_matches.json"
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
                "\n=== D.DxPairs -> G.VisualAttributeQueries "
                "(fixed type-level criteria; generation skipped) ===",
                flush=True,
            )
            adapter_started = time.monotonic()
            g_artifact = build_static_query_artifact(
                _read_artifact(d_path, "D.DxPairs"),
                criteria_by_result=criteria_by_result,
                criteria_provenance=criteria_provenance,
            )
            write_artifact(g_artifact, g_path, "G.VisualAttributeQueries")
            adapter_record = {
                "case_id": case_id,
                "producer": STATIC_QUERY_PRODUCER,
                "input_artifact": d_path.relative_to(artifacts).as_posix(),
                "output_artifact": g_path.relative_to(artifacts).as_posix(),
                "condition_generation_model_used": False,
                "criteria_source": criteria_provenance["source_path"],
                "criteria_sha256": criteria_provenance["sha256"],
                "elapsed_seconds": round(
                    time.monotonic() - adapter_started, 3
                ),
            }
            adapter_records.append(adapter_record)
            log.write(
                f"case {case_id}: built G.VisualAttributeQueries through "
                f"{STATIC_QUERY_PRODUCER}; condition generation skipped\n"
            )
            log.flush()

            remaining_stages = [
                ("visual_attribute_extraction", [e_path], j_path),
                ("visual_filter", [j_path, g_path], h_path),
            ]
            if not args.pass_to_hpc_clee:
                remaining_stages.append(("clee", [d_path, h_path], i_path))
            for stage, inputs, output in remaining_stages:
                if (
                    stage == "visual_attribute_extraction"
                    and load_visual_attribute_root is not None
                ):
                    record = full_pipeline.load_visual_attribute_artifact(
                        preflighted_visual_attributes[case_id],
                        e_path,
                        output,
                        configs[stage],
                        log=log,
                    )
                else:
                    record = full_pipeline.run_component(
                        stage,
                        inputs,
                        output,
                        configs[stage],
                        executor=executor,
                        log=log,
                        external_wsi_mounts=external_wsi_mounts,
                        runtime_config=(
                            clee_runtime_config if stage == "clee" else None
                        ),
                        max_roi_dxitem_inputs_per_forward=(
                            clee_configuration[
                                "effective_max_roi_dxitem_inputs_per_forward"
                            ]
                            if stage == "clee"
                            else None
                        ),
                    )
                record["case_id"] = case_id
                case_execution.append(record)
                execution_records.append(record)

            case_result = {
                "case_id": case_id,
                "case_input_path": case_input.relative_to(
                    artifacts
                ).as_posix(),
                "dx_pairs_path": d_path.relative_to(artifacts).as_posix(),
                "rois_path": e_path.relative_to(artifacts).as_posix(),
                "visual_attributes_path": j_path.relative_to(
                    artifacts
                ).as_posix(),
                "static_queries_path": g_path.relative_to(
                    artifacts
                ).as_posix(),
                "matched_rois_path": h_path.relative_to(
                    artifacts
                ).as_posix(),
                "elapsed_seconds": round(
                    sum(
                        item["elapsed_seconds"]
                        for item in case_execution
                    )
                    + adapter_record["elapsed_seconds"],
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
            source_pipeline="cde-static-criteria",
            cases=passed_cases,
            clee_configuration=clee_configuration,
            clee_runtime_config=clee_runtime_config,
        )

    run_manifest = {
        "pipeline": "cde-static-criteria",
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
        "load_visual_attribute_path": (
            str(load_visual_attribute_root)
            if load_visual_attribute_root is not None
            else None
        ),
        "condition_generation_model_used": False,
        "static_criteria": criteria_provenance,
        "case_list": sibling_logical_path(case_list_path),
        "log_path": sibling_logical_path(log_path),
        "completed_cases": completed_cases,
        "passed_cases": passed_cases,
        "skipped_cases": skipped_cases,
        "component_executions": execution_records,
        "static_query_adapters": adapter_records,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    run_manifest_path = artifacts / "run_manifest.json"
    run_manifest_path.write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"\nCDE pipeline complete: {len(completed_cases)} completed, "
        f"{len(passed_cases)} passed to HPC CLEE, "
        f"{len(skipped_cases)} skipped. "
        f"Run manifest: {run_manifest_path}\nLog: {log_path}"
    )


if __name__ == "__main__":
    main()
