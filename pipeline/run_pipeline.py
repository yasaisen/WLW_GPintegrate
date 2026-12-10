"""Multi-case runner for the contract-first WLW DAG.

The default production profile executes every component in its own pinned
Docker image and mounts only the sibling reference/ and run/ trees.
The example profile remains available for the repository's dependency-free
contract test and runs with the current Python interpreter.
"""

from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, TextIO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.paths import (
    REFERENCE_ROOT,
    RUN_ROOT,
    resolve_run_path,
    sibling_logical_path,
)
from contracts.histologic_type import (
    canonicalize_histologic_type,
    is_recognized_histologic_type_input,
    canonicalize_label_text,
)
from contracts.metadata import iter_stains
from contracts.runtime import (
    load_case_list_input,
    normalize_case_list_input,
    validate_artifact,
    validate_case_list_input,
    write_artifact,
    write_case_list_input,
)


INPUTS = RUN_ROOT / "input" / "pipeline"
LOGS = RUN_ROOT / "logs"

PROFILES = {
    "production": {
        "report_decompose": ROOT / "components/person_a/configs/report_decompose.default.json",
        "knowledge_retrieval": ROOT / "components/person_b/configs/dense.default.json",
        "query_generation": ROOT / "components/person_a/configs/query_generation.production.json",
        "interest_pattern": ROOT / "components/person_c/configs/region_proposal.json",
        "visual_attribute_extraction": ROOT / "components/person_d/configs/native.json",
        "visual_filter": ROOT / "components/person_d/configs/native.json",
        "clee": ROOT / "components/person_e/configs/native.json",
    },
    "example": {
        "report_decompose": ROOT / "components/person_a/configs/example.json",
        "knowledge_retrieval": ROOT / "components/person_b/configs/example.json",
        "query_generation": ROOT / "components/person_a/configs/example.json",
        "interest_pattern": ROOT / "components/person_c/configs/example.json",
        "visual_attribute_extraction": ROOT / "components/person_d/configs/example.json",
        "visual_filter": ROOT / "components/person_d/configs/example.json",
        "clee": ROOT / "components/person_e/configs/default.json",
    },
}

COMPONENTS = {
    "report_decompose": {
        "module": "components.person_a.report_decompose",
        "image_env": "WLW_IMAGE_PERSON_A",
        "image": "wlw/person-a:0.11.2-lab25-production",
        "gpu": False,
    },
    "interest_pattern": {
        "module": "components.person_c.interest_pattern",
        "image_env": "WLW_IMAGE_PERSON_C",
        "image": "wlw/person-c:0.5.0",
        "gpu": True,
    },
    "knowledge_retrieval": {
        "module": "components.person_b.knowledge_retrieval",
        "image_env": "WLW_IMAGE_PERSON_B",
        "image": "wlw/person-b:0.5.1-lab25-production",
        "gpu": True,
    },
    "query_generation": {
        "module": "components.person_a.query_generation",
        "image_env": "WLW_IMAGE_PERSON_A",
        "image": "wlw/person-a:0.11.2-lab25-production",
        "gpu": True,
    },
    "visual_attribute_extraction": {
        "module": "components.person_d.visual_attribute_extraction",
        "image_env": "WLW_IMAGE_PERSON_D",
        "image": "wlw/person-d:2.4.0-lab24-production",
        "gpu": True,
    },
    "visual_filter": {
        "module": "components.person_d.matching_filter",
        "image_env": "WLW_IMAGE_PERSON_D",
        "image": "wlw/person-d:2.4.0-lab24-production",
        "gpu": False,
    },
    "clee": {
        "module": "components.person_e.clee",
        "image_env": "WLW_IMAGE_PERSON_E",
        "image": "wlw/person-e:1.2.2-lab24-production",
        "gpu": True,
    },
}

STRUCTURED_REPORT_PRODUCER = "pipeline/structured-report-adapter:1.0.0"
# In-memory marker on loaded structured-report records; never written to an artifact record.
UNRECOGNIZED_LABEL_KEY = "_unrecognized_input_DxResultCls"
STRUCTURED_REPORT_RAW_TEXT_PLACEHOLDER = (
    "Structured report supplied; raw report unavailable."
)
SKIPPABLE_CASE_ERROR_MARKERS = {
    "interest_pattern": (
        ("torch.OutOfMemoryError:", "torch.OutOfMemoryError"),
        ("torch.cuda.OutOfMemoryError:", "torch.cuda.OutOfMemoryError"),
    ),
    "query_generation": (
        # Only the per-chunk marker failure is case-local; head/template/backbone
        # mismatches (plain ChunkwiseConditionGenerationError) must stop the run.
        ("ChunkReadoutMarkerError:", "ChunkReadoutMarkerError"),
    ),
}


def _case_directory_name(case_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id).strip("._")
    if not safe:
        raise ValueError(f"case_id cannot be represented as a directory: {case_id!r}")
    return safe


def _canonicalize_input_dx_result(
    dx_item: str, value: object, *, context: str
) -> str:
    """Normalize an external class while preserving non-histologic values."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    if dx_item == "Histologic_Type":
        return canonicalize_histologic_type(value, context=context)
    return value.strip()


def _load_structured_case_list_input(path: Path) -> dict:
    """Load a CaseList whose cases additionally carry structured reports."""

    document = normalize_case_list_input(
        json.loads(path.read_text(encoding="utf-8"))
    )
    if not isinstance(document, dict):
        raise ValueError("Structured CaseList input must be a JSON object")
    cases = document.get("case_list")
    if not isinstance(cases, list):
        raise ValueError("Structured CaseList input requires a case_list array")

    requested_items = document.get("DxItem_list")
    if not isinstance(requested_items, list):
        raise ValueError("Structured CaseList input requires a DxItem_list array")
    requested_set = set(requested_items)

    canonical_source = deepcopy(document)
    for index, (case, canonical_case) in enumerate(
        zip(cases, canonical_source["case_list"], strict=True)
    ):
        if not isinstance(case, dict):
            raise ValueError(f"case_list[{index}] must be an object")
        case_id = case.get("case_id", f"index {index}")
        structured_report = case.get("structured_report")
        if not isinstance(structured_report, dict):
            raise ValueError(
                f"Case {case_id!r} requires an object structured_report when "
                "--has-structured-report is set"
            )
        dx_items = structured_report.get("DxItems")
        if not isinstance(dx_items, dict):
            raise ValueError(
                f"Case {case_id!r} structured_report requires an object DxItems"
            )
        actual_set = set(dx_items)
        if actual_set != requested_set:
            raise ValueError(
                f"Case {case_id!r} structured_report DxItems do not match "
                f"DxItem_list; missing={sorted(requested_set - actual_set)}, "
                f"unexpected={sorted(actual_set - requested_set)}"
            )
        for dx_item, record in dx_items.items():
            if not isinstance(record, dict):
                raise ValueError(
                    f"Case {case_id!r} DxItem {dx_item!r} must be an object"
                )
            input_label = record.get("DxResultCls")
            record["DxResultCls"] = _canonicalize_input_dx_result(
                dx_item,
                input_label,
                context=f"Case {case_id!r} DxItem {dx_item!r} DxResultCls",
            )
            unrecognized = dx_item == "Histologic_Type" and not is_recognized_histologic_type_input(input_label)
            if unrecognized:
                print(
                    f"WARNING: case {case_id!r} Histologic_Type {input_label!r} is not a known "
                    f"class or alias; normalized to {record['DxResultCls']!r}",
                    file=sys.stderr,
                    flush=True,
                )
            if dx_item == "Histologic_Type":
                for text_field in ("DxResultTxt", "DxResultRawTxt"):
                    if text_field in record:
                        record[text_field] = canonicalize_label_text(
                            record[text_field]
                        )
                record.pop("raw_DxResultCls", None)
                if unrecognized:
                    record[UNRECOGNIZED_LABEL_KEY] = input_label
        if canonical_case.get("report_raw_content") == "":
            canonical_case["report_raw_content"] = (
                STRUCTURED_REPORT_RAW_TEXT_PLACEHOLDER
            )
        canonical_case.pop("structured_report", None)

    validate_case_list_input(canonical_source)
    return document


def _container_run_path(path: Path) -> str:
    resolved = resolve_run_path(path)
    return "/run/" + resolved.relative_to(RUN_ROOT.resolve()).as_posix()


def _container_config_path(path: Path) -> str:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Component config does not exist: {resolved}")
    relative = resolved.relative_to(ROOT.resolve())
    return "/app/" + relative.as_posix()


def _validate_production_chunk_counts(documents: dict[str, dict]) -> int:
    """Return the retrieval chunk count, rejecting configuration drift.

    Query generation is chunkwise and consumes however many chunks F carries, so
    only the retrieval settings must agree.
    """

    retrieval = documents["knowledge_retrieval"]["retrieval"]
    chunk_counts = {
        "retrieval.top_k": int(retrieval["top_k"]),
        "retrieval.candidate_k": int(retrieval["candidate_k"]),
        "retrieval.min_chunks": int(retrieval["min_chunks"]),
    }
    if len(set(chunk_counts.values())) != 1:
        rendered = ", ".join(
            f"{name}={value}" for name, value in chunk_counts.items()
        )
        raise ValueError(
            "Production retrieval chunk counts must match: " + rendered
        )
    chunk_num = next(iter(chunk_counts.values()))
    if chunk_num < 1:
        raise ValueError(
            f"Production retrieval chunk count must be positive: {chunk_num}"
        )
    return chunk_num


def _positive_chunk_num(value: str) -> int:
    """Parse a strictly positive pipeline chunk-count override."""

    try:
        chunk_num = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("chunk_num must be an integer") from exc
    if chunk_num < 1:
        raise argparse.ArgumentTypeError("chunk_num must be greater than zero")
    return chunk_num


def _positive_max_roi_dxitem_inputs_per_forward(value: str) -> int:
    """Parse a strictly positive Person E forward-input override."""

    try:
        maximum = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "max_roi_dxitem_inputs_per_forward must be an integer"
        ) from exc
    if maximum < 1:
        raise argparse.ArgumentTypeError(
            "max_roi_dxitem_inputs_per_forward must be greater than zero"
        )
    return maximum


def _positive_person_e_pp_num_gpus(value: str) -> int:
    """Parse a strictly positive Person E GPU-count override."""

    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "person_e_pp_num_gpus must be an integer"
        ) from exc
    if count < 1:
        raise argparse.ArgumentTypeError(
            "person_e_pp_num_gpus must be greater than zero"
        )
    return count


def _resolve_data_prefix_path(raw_path: Path) -> Path:
    """Resolve the required host directory that CaseList WSI paths are relative to."""

    resolved = raw_path.expanduser().resolve()
    if not resolved.is_dir():
        raise ValueError(
            f"--data-prefix-path must be an existing directory: {resolved}"
        )
    return resolved


def _prepare_clee_runtime_config(
    config: Path,
    requested_maximum: int | None,
    artifacts: Path,
    *,
    requested_pp_num_gpus: int | None = None,
    requested_attention_implementation: str | None = None,
    materialize: bool,
) -> tuple[Path | None, dict[str, Any]]:
    """Resolve Person E's forward limit and PP GPU count and persist them.

    Docker and SIF images carry a config copy from image-build time.  A runtime
    config is therefore mounted over that image path even when no CLI override
    was supplied, so the checked host config remains authoritative.
    """

    document = json.loads(config.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Person E config must be a JSON object: {config}")
    try:
        configured_maximum = int(document["max_roi_dxitem_inputs_per_forward"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Person E config requires an integer "
            "max_roi_dxitem_inputs_per_forward"
        ) from exc
    if configured_maximum < 1:
        raise ValueError(
            "Person E config max_roi_dxitem_inputs_per_forward must be positive"
        )
    effective_maximum = (
        configured_maximum
        if requested_maximum is None
        else requested_maximum
    )

    backend = document.get("backend")
    model = backend.get("model") if isinstance(backend, Mapping) else None
    configured_attention_implementation = (
        model.get("attn_implementation") if isinstance(model, Mapping) else None
    )
    configured_model_dtype = (
        model.get("dtype") if isinstance(model, Mapping) else None
    )
    effective_attention_implementation = (
        configured_attention_implementation
        if requested_attention_implementation is None
        else requested_attention_implementation
    )
    if requested_attention_implementation is not None:
        if requested_attention_implementation not in {
            "sdpa",
            "flash_attention_3",
        }:
            raise ValueError(
                "Unsupported Person E attention implementation: "
                f"{requested_attention_implementation!r}"
            )
        if not isinstance(model, dict):
            raise ValueError(
                "--person-e-attention-implementation requires a Person E "
                "backend.model config"
            )
        model["attn_implementation"] = requested_attention_implementation
    if (
        isinstance(backend, Mapping)
        and backend.get("mode") == "native"
        and effective_attention_implementation == "flash_attention_3"
        and configured_model_dtype != "bfloat16"
    ):
        raise ValueError(
            "Person E flash_attention_3 requires backend.model.dtype=bfloat16"
        )
    configured_pp_num_gpus: int | None = None
    if isinstance(model, Mapping) and model.get("pp_num_gpus") is not None:
        raw_pp_num_gpus = model["pp_num_gpus"]
        if isinstance(raw_pp_num_gpus, bool):
            raise ValueError("Person E config pp_num_gpus must be an integer")
        try:
            configured_pp_num_gpus = int(raw_pp_num_gpus)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Person E config pp_num_gpus must be an integer"
            ) from exc
        if configured_pp_num_gpus < 1:
            raise ValueError("Person E config pp_num_gpus must be positive")
    effective_pp_num_gpus = (
        configured_pp_num_gpus
        if requested_pp_num_gpus is None
        else requested_pp_num_gpus
    )
    if requested_pp_num_gpus is not None:
        if (
            isinstance(requested_pp_num_gpus, bool)
            or not isinstance(requested_pp_num_gpus, int)
            or requested_pp_num_gpus < 1
        ):
            raise ValueError(
                "Person E pp_num_gpus override must be a positive integer"
            )
        if not isinstance(model, dict):
            raise ValueError(
                "--person-e-pp-num-gpus requires a Person E backend.model config"
            )
        model["pp_num_gpus"] = requested_pp_num_gpus
    if (
        isinstance(backend, Mapping)
        and backend.get("mode") == "native"
        and effective_maximum == 500
        and effective_pp_num_gpus != 4
    ):
        raise ValueError(
            "Person E roi_context=500 requires effective pp_num_gpus=4"
        )
    if (
        isinstance(backend, Mapping)
        and backend.get("mode") == "native"
        and effective_maximum == 500
        and effective_attention_implementation != "flash_attention_3"
    ):
        raise ValueError(
            "Person E roi_context=500 requires flash_attention_3"
        )

    runtime_path: Path | None = None
    if materialize:
        document["max_roi_dxitem_inputs_per_forward"] = effective_maximum
        rendered = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
        config_sha256 = sha256(rendered.encode("utf-8")).hexdigest()
        runtime_directory = resolve_run_path(artifacts / "_runtime_configs")
        runtime_directory.mkdir(parents=True, exist_ok=True)
        runtime_path = runtime_directory / (
            f"clee.max-roi-dxitem-{effective_maximum}.{config_sha256[:12]}.json"
        )
        runtime_path.write_text(rendered, encoding="utf-8")
    else:
        config_sha256 = sha256(config.read_bytes()).hexdigest()

    return runtime_path, {
        "configured_max_roi_dxitem_inputs_per_forward": configured_maximum,
        "effective_max_roi_dxitem_inputs_per_forward": effective_maximum,
        "source": "config" if requested_maximum is None else "cli",
        "configured_pp_num_gpus": configured_pp_num_gpus,
        "effective_pp_num_gpus": effective_pp_num_gpus,
        "pp_num_gpus_source": (
            "config" if requested_pp_num_gpus is None else "cli"
        ),
        "configured_attention_implementation": configured_attention_implementation,
        "effective_attention_implementation": effective_attention_implementation,
        "configured_model_dtype": configured_model_dtype,
        "effective_model_dtype": configured_model_dtype,
        "attention_implementation_source": (
            "config"
            if requested_attention_implementation is None
            else "cli"
        ),
        "effective_config": (
            sibling_logical_path(runtime_path)
            if runtime_path is not None
            else config.relative_to(ROOT).as_posix()
        ),
        "effective_config_sha256": config_sha256,
    }


def _prepare_chunk_runtime_configs(
    profile: str,
    configs: Mapping[str, Path],
    requested_chunk_num: int | None,
    artifacts: Path,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Write auditable A/B configs with one effective chunk count.

    Production containers carry their own config copies, which can drift from
    the repository checkout.  The generated files are mounted read-only over
    those image paths so the validated host config (or explicit CLI override)
    is the value that the components actually consume.
    """

    if profile != "production":
        if requested_chunk_num is not None:
            raise ValueError("--chunk_num is supported only by the production profile")
        return {}, {
            "configured_chunk_num": None,
            "effective_chunk_num": None,
            "source": None,
            "effective_configs": {},
        }

    selected_stages = ("knowledge_retrieval", "query_generation")
    documents = {
        stage: json.loads(configs[stage].read_text(encoding="utf-8"))
        for stage in selected_stages
    }
    configured_chunk_num = _validate_production_chunk_counts(documents)
    effective_chunk_num = (
        configured_chunk_num if requested_chunk_num is None else requested_chunk_num
    )

    retrieval = documents["knowledge_retrieval"]["retrieval"]
    retrieval["top_k"] = effective_chunk_num
    retrieval["candidate_k"] = effective_chunk_num
    retrieval["min_chunks"] = effective_chunk_num
    _validate_production_chunk_counts(documents)

    runtime_directory = resolve_run_path(artifacts / "_runtime_configs")
    runtime_directory.mkdir(parents=True, exist_ok=True)
    runtime_configs: dict[str, Path] = {}
    for stage in selected_stages:
        rendered = json.dumps(documents[stage], ensure_ascii=False, indent=2) + "\n"
        config_sha256 = sha256(rendered.encode("utf-8")).hexdigest()[:12]
        runtime_path = runtime_directory / (
            f"{stage}.chunk-{effective_chunk_num}.{config_sha256}.json"
        )
        runtime_path.write_text(rendered, encoding="utf-8")
        runtime_configs[stage] = runtime_path

    return runtime_configs, {
        "configured_chunk_num": configured_chunk_num,
        "effective_chunk_num": effective_chunk_num,
        "source": "config" if requested_chunk_num is None else "cli",
        "effective_configs": {
            stage: sibling_logical_path(path) for stage, path in runtime_configs.items()
        },
    }


def _load_profile_configs(profile: str) -> dict[str, Path]:
    """Validate host-side configs before starting any component container."""

    configs = PROFILES[profile]
    documents: dict[str, dict] = {}
    for stage, path in configs.items():
        if not path.is_file():
            raise FileNotFoundError(f"{profile} config for {stage} is missing: {path}")
        documents[stage] = json.loads(path.read_text(encoding="utf-8"))

    if profile == "production":
        _validate_production_chunk_counts(documents)
        checks = {
            "knowledge_retrieval": documents["knowledge_retrieval"].get("mode") == "dense",
            "query_generation": (
                documents["query_generation"].get("backend", {}).get("mode")
                == "chunkwise_condition_classifier"
            ),
            "interest_pattern": documents["interest_pattern"].get("mode") == "region_proposal",
            "visual_attribute_extraction": (
                documents["visual_attribute_extraction"].get("mode") == "native"
            ),
            "visual_filter": (
                documents["visual_filter"].get("mode") == "native"
                and documents["visual_filter"].get("matching", {}).get("enable") is True
            ),
            "clee": documents["clee"].get("backend", {}).get("mode") == "native",
        }
        invalid = sorted(stage for stage, valid in checks.items() if not valid)
        if invalid:
            raise ValueError(
                "Production profile contains a non-production or bypass config for: "
                + ", ".join(invalid)
            )
    return configs


def _resolve_source_wsi(raw_path: str, data_prefix_path: Path) -> Path:
    """Resolve one dataset-relative CaseList WSI below the required prefix."""

    candidate = Path(raw_path)
    if candidate.is_absolute():
        raise ValueError(
            "CaseList WSI paths must be relative to --data-prefix-path; "
            f"got {raw_path!r}"
        )
    resolved = (data_prefix_path / candidate).resolve()
    try:
        resolved.relative_to(data_prefix_path)
    except ValueError as exc:
        raise ValueError(
            f"CaseList WSI path escapes --data-prefix-path: {raw_path!r}"
        ) from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"WSI does not exist: {resolved}")
    return resolved


def _docker_wsi_location(resolved: Path) -> tuple[str, tuple[Path, str] | None]:
    """Return the container path and optional read-only external directory mount."""

    try:
        relative = resolved.relative_to(RUN_ROOT.resolve())
    except ValueError:
        source_directory = resolved.parent
        directory_key = sha256(
            source_directory.as_posix().encode("utf-8")
        ).hexdigest()[:16]
        target_directory = f"/external_wsi/{directory_key}"
        return (
            f"{target_directory}/{resolved.name}",
            (source_directory, target_directory),
        )
    return "/run/" + relative.as_posix(), None


def _external_wsi_mounts(
    raw_case: dict,
    data_prefix_path: Path,
) -> list[tuple[Path, str]]:
    mounts: dict[str, Path] = {}
    for block in raw_case["tissue_blocks"]:
        for stain in block["stains"]:
            resolved = _resolve_source_wsi(stain["filepath"], data_prefix_path)
            _, mount = _docker_wsi_location(resolved)
            if mount is None:
                continue
            source, target = mount
            previous = mounts.setdefault(target, source)
            if previous != source:
                raise ValueError(
                    f"External WSI mount collision at {target}: "
                    f"{previous} and {source}"
                )
    return [(source, target) for target, source in sorted(mounts.items())]


def _materialize_case(
    source: dict,
    raw_case: dict,
    data_prefix_path: Path,
    *,
    executor: str,
) -> dict:
    """Return a single-case input with WSI paths valid in the chosen runtime."""

    case = deepcopy(raw_case)
    if (
        "structured_report" in case
        and case.get("report_raw_content") == ""
    ):
        case["report_raw_content"] = STRUCTURED_REPORT_RAW_TEXT_PLACEHOLDER
    # The default pipeline accepts but deliberately ignores a source
    # structured_report. Only the explicit --has-structured-report workflow
    # consumes that field before materialization.
    case.pop("structured_report", None)
    if executor not in {"docker", "sif"}:
        return {"DxItem_list": source["DxItem_list"], "case_list": [case]}
    for block in case["tissue_blocks"]:
        for stain in block["stains"]:
            resolved = _resolve_source_wsi(stain["filepath"], data_prefix_path)
            stain["filepath"], _ = _docker_wsi_location(resolved)
    return {"DxItem_list": source["DxItem_list"], "case_list": [case]}


def _load_interest_pattern_settings(config: Path) -> dict[str, Any]:
    """Load and fully validate Person C settings before an optional load."""

    from components.person_c.interest_pattern import validate_settings

    document = json.loads(config.read_text(encoding="utf-8"))
    return validate_settings(document)


def _load_visual_attribute_settings(config: Path) -> dict[str, Any]:
    """Load Person D settings and build the exact expected J provenance."""

    document = json.loads(config.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("Person D config must be a JSON object")
    producer = document.get("component_version")
    if not isinstance(producer, str) or not producer:
        raise ValueError("Person D config requires component_version")
    mode = document.get("mode")
    if mode == "example":
        extraction_reference = {
            "backend": "example_stub",
            "implemented": False,
        }
    elif mode == "native":
        from components.person_d.visual_attribute_extraction import (
            extraction_provenance,
            load_prompt_document,
            validate_extraction_config,
        )

        device = document.get("device")
        if not isinstance(device, str) or not device:
            raise ValueError("Person D native config requires a device")
        extraction = document.get("extraction")
        if not isinstance(extraction, Mapping):
            raise ValueError("Person D native config requires an extraction object")
        validated_extraction = validate_extraction_config(extraction)
        extraction_reference = extraction_provenance(
            validated_extraction,
            device,
        )
        _, prompt_document = load_prompt_document(validated_extraction)
        extraction_reference["vocabulary"] = deepcopy(
            prompt_document["attributes"]
        )
    else:
        raise ValueError("Person D config mode must be 'native' or 'example'")
    compatible = document.get("extraction_compatible_producers", [])
    if not isinstance(compatible, list) or not all(
        isinstance(item, str) and item for item in compatible
    ):
        raise ValueError(
            "Person D extraction_compatible_producers must be a list of strings"
        )
    return {
        "mode": mode,
        "component_version": producer,
        "extraction_reference": extraction_reference,
        # J produced by these earlier Person D versions used the identical
        # extraction code/config and may be loaded (matching-only releases).
        "extraction_compatible_producers": list(compatible),
    }


def _expected_interest_pattern_provenance(
    settings: Mapping[str, Any],
) -> dict[str, Any] | None:
    if settings["mode"] == "example":
        return None
    segnet = settings["segnet"]
    return {
        "interest_pattern": {
            "mode": "region_proposal",
            "segnet": {
                "checkpoint": deepcopy(segnet["checkpoint"]),
                "roi_classes": list(segnet["roi_classes"]),
            },
            "postprocess_mpp": settings["postprocess_mpp"],
            "min_object_size": settings["min_object_size"],
        }
    }


def _interest_pattern_output_is_pristine(
    artifact: Mapping[str, Any],
) -> tuple[bool, str]:
    """Reject E artifacts that have been changed by a downstream stage."""

    producer = artifact["producer"]
    expected_event = {
        "stage": "interest_pattern_extraction",
        "owner": "person_C",
        "artifact_contract": "E.ROIs",
        "action": "candidate_generated",
        "status": "selected",
        "selected": True,
        "reason": "interest_pattern_candidate_generated",
        "producer": producer,
    }
    expected_global_index = 0
    for stain in iter_stains(artifact["payload"]):
        rois = stain["roi_list"]
        if stain["roi_num"] != len(rois):
            return False, f"roi_num mismatch for stain {stain['stain_id']}"
        if str(stain["stain_type"]).upper() != "HE" and rois:
            return False, f"non-HE stain {stain['stain_id']} contains ROIs"
        for expected_local_index, roi in enumerate(rois):
            if roi["global_idx"] != expected_global_index:
                return False, f"global_idx mismatch for ROI {roi['roi_id']}"
            if roi["local_idx"] != expected_local_index:
                return False, f"local_idx mismatch for ROI {roi['roi_id']}"
            if any(
                roi[field] is not None
                for field in ("DxPair", "visualAttrs", "visualAttrs_info")
            ):
                return False, f"ROI {roi['roi_id']} contains downstream annotations"
            if "pseudo_DxPair" in roi:
                return False, f"ROI {roi['roi_id']} contains CLEE annotations"
            if roi["selection_history"] != [expected_event]:
                return False, f"ROI {roi['roi_id']} selection history is not pristine"
            expected_global_index += 1
    return True, "pristine"


def _reconstruct_interest_pattern_input(artifact: Mapping[str, Any]) -> dict[str, Any]:
    cases = deepcopy(artifact["payload"]["case_list"])
    reconstructed = {
        "DxItem_list": deepcopy(artifact["payload"]["DxItem_list"]),
        "case_list": cases,
    }
    for stain in iter_stains(reconstructed):
        stain.pop("roi_num", None)
        stain.pop("roi_list", None)
    return reconstructed


def _validated_interest_pattern_artifact(
    artifact_path: Path,
    materialized_source: Mapping[str, Any],
    raw_case: Mapping[str, Any],
    data_prefix_path: Path,
    settings: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    """Return validated E.ROIs metadata, or a human-readable failure reason."""

    if not artifact_path.is_file():
        return None, "E.ROIs does not exist"

    try:
        before = artifact_path.stat()
        artifact_bytes = artifact_path.read_bytes()
        after = artifact_path.stat()
        if (
            before.st_ino != after.st_ino
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
        ):
            return None, "E.ROIs changed while it was being checked"
        artifact = json.loads(artifact_bytes)
        validate_artifact(artifact, "E.ROIs")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return None, f"E.ROIs is unreadable or invalid: {exc}"

    case_id = materialized_source["case_list"][0]["case_id"]
    if artifact["case_id"] != case_id:
        return None, f"case_id differs ({artifact['case_id']!r} != {case_id!r})"
    if artifact["artifact_id"] != f"E-{case_id}":
        return None, "artifact_id is not the Person C value"
    if artifact["producer"] != settings["component_version"]:
        return None, "Person C component_version differs"
    if artifact["payload"].get("data_mode") != "inference":
        return None, "data_mode is not inference"

    expected_provenance = _expected_interest_pattern_provenance(settings)
    if expected_provenance is None:
        if "reference_versions" in artifact["payload"]:
            return None, "example-mode provenance differs"
    elif artifact["payload"].get("reference_versions") != expected_provenance:
        return None, "Person C model or ROI settings differ"

    if _reconstruct_interest_pattern_input(artifact) != materialized_source:
        return None, "materialized CaseList input differs"

    pristine, reason = _interest_pattern_output_is_pristine(artifact)
    if not pristine:
        return None, reason

    if settings["mode"] == "region_proposal":
        figures = settings["figures"]
        if any(figures[stage] for stage in ("tissue", "epithelium", "boxes")):
            return None, "Person C figure output is enabled"
        for block in raw_case["tissue_blocks"]:
            for stain in block["stains"]:
                if str(stain["stain_type"]).upper() != "HE":
                    continue
                try:
                    source_wsi = _resolve_source_wsi(
                        stain["filepath"], data_prefix_path
                    )
                    wsi_mtime_ns = source_wsi.stat().st_mtime_ns
                except (OSError, ValueError) as exc:
                    return None, f"source WSI cannot be verified: {exc}"
                if wsi_mtime_ns > after.st_mtime_ns:
                    return None, f"source WSI is newer: {source_wsi}"

    return {
        "artifact": artifact,
        "artifact_bytes": artifact_bytes,
        "sha256": sha256(artifact_bytes).hexdigest(),
    }, "validated"


def _resolve_loaded_interest_pattern_path(
    load_root: Path,
    directory_name: str,
    *,
    allow_direct_artifact: bool,
) -> Path:
    """Resolve one case's E.ROIs from every supported result layout."""

    candidates = [
        load_root / "cases" / directory_name / "E_rois.json",
        load_root / directory_name / "E_rois.json",
    ]
    if allow_direct_artifact:
        candidates.append(load_root / "E_rois.json")

    matches = [candidate for candidate in candidates if candidate.is_file()]
    if not matches:
        expected = ", ".join(str(candidate) for candidate in candidates)
        raise ValueError(
            f"No Person C E_rois.json found for case directory "
            f"{directory_name!r}; checked: {expected}"
        )
    if len(matches) > 1:
        raise ValueError(
            "Ambiguous Person C result layout; more than one E_rois.json "
            f"matches case directory {directory_name!r}: "
            + ", ".join(str(match) for match in matches)
        )
    return matches[0].resolve()


def load_interest_pattern_artifact(
    source: Path,
    output: Path,
    materialized_source: Mapping[str, Any],
    raw_case: Mapping[str, Any],
    data_prefix_path: Path,
    config: Path,
    settings: Mapping[str, Any],
    *,
    log: TextIO,
) -> dict[str, Any]:
    """Validate and materialize an explicitly requested Person C artifact."""

    started = time.monotonic()
    validated, reason = _validated_interest_pattern_artifact(
        source,
        materialized_source,
        raw_case,
        data_prefix_path,
        settings,
    )
    case_id = materialized_source["case_list"][0]["case_id"]
    if validated is None:
        raise ValueError(
            f"case {case_id}: cannot load Person C artifact at {source}: {reason}"
        )

    destination = resolve_run_path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(validated["artifact_bytes"])

    elapsed = round(time.monotonic() - started, 3)
    message = (
        f"case {case_id}: loaded validated E.ROIs from {source} "
        f"into {destination}"
    )
    print(f"\n=== {COMPONENTS['interest_pattern']['module']} (loaded) ===", flush=True)
    print(message, flush=True)
    log.write(message + "\n")
    log.flush()
    return {
        "stage": "interest_pattern",
        "module": COMPONENTS["interest_pattern"]["module"],
        "config": config.relative_to(ROOT).as_posix(),
        "image": None,
        "elapsed_seconds": elapsed,
        "execution_status": "loaded_existing_artifact",
        "source_artifact_path": str(source),
        "artifact_path": sibling_logical_path(destination),
        "artifact_sha256": validated["sha256"],
        "producer": validated["artifact"]["producer"],
    }


def _resolve_loaded_visual_attribute_path(
    load_root: Path,
    directory_name: str,
    *,
    allow_direct_artifact: bool,
) -> Path:
    """Resolve one case's J.VisualAttributes from supported pipeline layouts."""

    candidates = [
        load_root / "cases" / directory_name / "J_attributes.json",
        load_root / directory_name / "J_attributes.json",
    ]
    if allow_direct_artifact:
        candidates.append(load_root / "J_attributes.json")

    matches = [candidate for candidate in candidates if candidate.is_file()]
    if not matches:
        expected = ", ".join(str(candidate) for candidate in candidates)
        raise ValueError(
            f"No Person D J_attributes.json found for case directory "
            f"{directory_name!r}; checked: {expected}"
        )
    if len(matches) > 1:
        raise ValueError(
            "Ambiguous Person D result layout; more than one J_attributes.json "
            f"matches case directory {directory_name!r}: "
            + ", ".join(str(match) for match in matches)
        )
    return matches[0].resolve()


def _embedded_interest_pattern_artifact(
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    """Reconstruct the exact E.ROIs input represented by a pristine J."""

    references = artifact["payload"]["reference_versions"]
    roi_source = references["roi_source"]
    payload = deepcopy(artifact["payload"])
    source_references = deepcopy(roi_source["reference_versions"])
    if source_references:
        payload["reference_versions"] = source_references
    else:
        payload.pop("reference_versions", None)
    for stain in iter_stains(payload):
        for roi in stain["roi_list"]:
            roi["visualAttrs"] = None
            roi["visualAttrs_info"] = None
    return {
        "contract": "E.ROIs",
        "schema_version": "2.0",
        "artifact_id": roi_source["artifact_id"],
        "case_id": artifact["case_id"],
        "producer": roi_source["producer"],
        "payload": payload,
    }


def _visual_attribute_values_match_vocabulary(
    values: object,
    vocabulary: Mapping[str, Any],
) -> bool:
    if not isinstance(values, Mapping) or set(values) != set(vocabulary):
        return False
    for category, attributes in vocabulary.items():
        observed_attributes = values.get(category)
        if (
            not isinstance(attributes, Mapping)
            or not isinstance(observed_attributes, Mapping)
            or set(observed_attributes) != set(attributes)
        ):
            return False
        for attribute, options in attributes.items():
            observed = observed_attributes.get(attribute)
            if (
                not isinstance(observed, list)
                or not observed
                or any(value not in options for value in observed)
            ):
                return False
    return True


def _validated_visual_attribute_artifact(
    artifact_path: Path,
    materialized_source: Mapping[str, Any],
    raw_case: Mapping[str, Any],
    data_prefix_path: Path,
    interest_pattern_settings: Mapping[str, Any],
    visual_attribute_settings: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    """Validate a prior pristine J against the complete current pipeline input."""

    if not artifact_path.is_file():
        return None, "J.VisualAttributes does not exist"

    try:
        before = artifact_path.stat()
        artifact_bytes = artifact_path.read_bytes()
        after = artifact_path.stat()
        if (
            before.st_ino != after.st_ino
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
        ):
            return None, "J.VisualAttributes changed while it was being checked"
        artifact = json.loads(artifact_bytes)
        validate_artifact(artifact, "J.VisualAttributes")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return None, f"J.VisualAttributes is unreadable or invalid: {exc}"

    case_id = materialized_source["case_list"][0]["case_id"]
    mode = visual_attribute_settings["mode"]
    expected_artifact_id = (
        f"J-{case_id}" if mode == "native" else f"J-example-{case_id}"
    )
    if artifact["case_id"] != case_id:
        return None, f"case_id differs ({artifact['case_id']!r} != {case_id!r})"
    if artifact["artifact_id"] != expected_artifact_id:
        return None, "artifact_id is not the current Person D value"
    accepted_producers = [
        visual_attribute_settings["component_version"],
        *visual_attribute_settings.get("extraction_compatible_producers", []),
    ]
    if artifact["producer"] not in accepted_producers:
        return None, "Person D component_version differs"
    if artifact["payload"].get("data_mode") != "inference":
        return None, "data_mode is not inference"

    expected_c_references = _expected_interest_pattern_provenance(
        interest_pattern_settings
    )
    source_references = expected_c_references or {}
    expected_extraction = deepcopy(
        visual_attribute_settings["extraction_reference"]
    )
    roi_count = sum(
        len(stain["roi_list"]) for stain in iter_stains(artifact["payload"])
    )
    expected_extraction["models_loaded"] = mode == "native" and roi_count > 0
    expected_references = {
        **deepcopy(source_references),
        "roi_source": {
            "artifact_id": f"E-{case_id}",
            "producer": interest_pattern_settings["component_version"],
            "reference_versions": deepcopy(source_references),
        },
        "visual_attribute_extraction": expected_extraction,
    }
    if artifact["payload"].get("reference_versions") != expected_references:
        return None, "Person C or Person D extraction provenance differs"

    if mode == "native":
        vocabulary = expected_extraction["vocabulary"]
        for stain in iter_stains(artifact["payload"]):
            for roi in stain["roi_list"]:
                info = roi["visualAttrs_info"]
                if (
                    info.get("status") != "extracted"
                    or info.get("backend") != expected_extraction["backend"]
                    or info.get("producer") != artifact["producer"]
                    or info.get("implemented") is not True
                    or "models" not in info
                    or "inference" not in info
                ):
                    return None, (
                        f"ROI {roi['roi_id']} is not a complete current "
                        "Person D extraction"
                    )
                if not _visual_attribute_values_match_vocabulary(
                    roi["visualAttrs"], vocabulary
                ):
                    return None, (
                        f"ROI {roi['roi_id']} visualAttrs differ from the "
                        "current extraction vocabulary"
                    )
    else:
        for stain in iter_stains(artifact["payload"]):
            for roi in stain["roi_list"]:
                expected_info = {
                    "status": "skipped",
                    "backend": "example_stub",
                    "producer": visual_attribute_settings["component_version"],
                    "reason": "example_stub_no_evaluation",
                    "implemented": False,
                }
                if roi["visualAttrs"] != {} or roi["visualAttrs_info"] != expected_info:
                    return None, f"ROI {roi['roi_id']} is not a pristine example J"

    try:
        embedded_e = _embedded_interest_pattern_artifact(artifact)
        validate_artifact(embedded_e, "E.ROIs")
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"embedded E.ROIs is invalid: {exc}"
    if embedded_e["artifact_id"] != f"E-{case_id}":
        return None, "embedded E artifact_id is not the Person C value"
    if embedded_e["producer"] != interest_pattern_settings["component_version"]:
        return None, "embedded Person C component_version differs"
    if _reconstruct_interest_pattern_input(embedded_e) != materialized_source:
        return None, "materialized CaseList input differs"
    pristine, reason = _interest_pattern_output_is_pristine(embedded_e)
    if not pristine:
        return None, f"embedded E.ROIs is not pristine: {reason}"

    if interest_pattern_settings["mode"] == "region_proposal":
        figures = interest_pattern_settings["figures"]
        if any(figures[stage] for stage in ("tissue", "epithelium", "boxes")):
            return None, "Person C figure output is enabled"
        for block in raw_case["tissue_blocks"]:
            for stain in block["stains"]:
                if str(stain["stain_type"]).upper() != "HE":
                    continue
                try:
                    source_wsi = _resolve_source_wsi(
                        stain["filepath"], data_prefix_path
                    )
                    wsi_mtime_ns = source_wsi.stat().st_mtime_ns
                except (OSError, ValueError) as exc:
                    return None, f"source WSI cannot be verified: {exc}"
                if wsi_mtime_ns > after.st_mtime_ns:
                    return None, f"source WSI is newer: {source_wsi}"

    return {
        "artifact": artifact,
        "embedded_e": embedded_e,
        "artifact_bytes": artifact_bytes,
        "sha256": sha256(artifact_bytes).hexdigest(),
    }, "validated"


def preflight_visual_attribute_artifacts(
    load_root: Path,
    source: Mapping[str, Any],
    requested_case_ids: set[str],
    *,
    selected_case_count: int,
    loaded_interest_pattern_root: Path | None,
    data_prefix_path: Path,
    executor: str,
    interest_pattern_settings: Mapping[str, Any],
    visual_attribute_settings: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Fail fast unless every selected case has one fully compatible J."""

    validated_by_case: dict[str, dict[str, Any]] = {}
    used_directories: set[str] = set()
    for raw_case in source["case_list"]:
        case_id = raw_case["case_id"]
        if requested_case_ids and case_id not in requested_case_ids:
            continue
        directory_name = _case_directory_name(case_id)
        if directory_name in used_directories:
            raise ValueError(
                f"Case directory collision after normalization: {case_id!r}"
            )
        used_directories.add(directory_name)
        source_j = _resolve_loaded_visual_attribute_path(
            load_root,
            directory_name,
            allow_direct_artifact=selected_case_count == 1,
        )
        materialized_source = _materialize_case(
            dict(source),
            raw_case,
            data_prefix_path,
            executor=executor,
        )
        validated, reason = _validated_visual_attribute_artifact(
            source_j,
            materialized_source,
            raw_case,
            data_prefix_path,
            interest_pattern_settings,
            visual_attribute_settings,
        )
        if validated is None:
            raise ValueError(
                f"case {case_id}: cannot load Person D artifact at "
                f"{source_j}: {reason}"
            )
        if loaded_interest_pattern_root is not None:
            source_e = _resolve_loaded_interest_pattern_path(
                loaded_interest_pattern_root,
                directory_name,
                allow_direct_artifact=selected_case_count == 1,
            )
            validated_e, e_reason = _validated_interest_pattern_artifact(
                source_e,
                materialized_source,
                raw_case,
                data_prefix_path,
                interest_pattern_settings,
            )
            if validated_e is None:
                raise ValueError(
                    f"case {case_id}: cannot load Person C artifact at "
                    f"{source_e}: {e_reason}"
                )
            if validated_e["artifact"] != validated["embedded_e"]:
                raise ValueError(
                    f"case {case_id}: Person D artifact {source_j} was not "
                    f"produced from Person C artifact {source_e}"
                )
        validated["source_artifact_path"] = source_j
        validated_by_case[case_id] = validated
    return validated_by_case


def load_visual_attribute_artifact(
    validated: Mapping[str, Any],
    current_e_path: Path,
    output: Path,
    config: Path,
    *,
    log: TextIO,
) -> dict[str, Any]:
    """Materialize a preflighted J after checking its exact current E input."""

    started = time.monotonic()
    source = Path(validated["source_artifact_path"])
    case_id = validated["artifact"]["case_id"]
    try:
        current_e = json.loads(current_e_path.read_text(encoding="utf-8"))
        validate_artifact(current_e, "E.ROIs")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(
            f"case {case_id}: current E.ROIs cannot be checked before loading "
            f"Person D artifact: {exc}"
        ) from exc
    if current_e != validated["embedded_e"]:
        raise ValueError(
            f"case {case_id}: current E.ROIs differs from the E input embedded "
            f"in Person D artifact {source}"
        )

    destination = resolve_run_path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(validated["artifact_bytes"])
    elapsed = round(time.monotonic() - started, 3)
    message = (
        f"case {case_id}: loaded validated J.VisualAttributes from {source} "
        f"into {destination}"
    )
    print(
        f"\n=== {COMPONENTS['visual_attribute_extraction']['module']} "
        "(loaded) ===",
        flush=True,
    )
    print(message, flush=True)
    log.write(message + "\n")
    log.flush()
    return {
        "stage": "visual_attribute_extraction",
        "module": COMPONENTS["visual_attribute_extraction"]["module"],
        "config": config.relative_to(ROOT).as_posix(),
        "image": None,
        "elapsed_seconds": elapsed,
        "execution_status": "loaded_existing_artifact",
        "source_artifact_path": str(source),
        "artifact_path": sibling_logical_path(destination),
        "artifact_sha256": validated["sha256"],
        "producer": validated["artifact"]["producer"],
    }


CONDITION_STAGE_ARTIFACTS = {
    "knowledge_retrieval": ("F_chunks.json", "F.Chunks"),
    "query_generation": ("G_queries.json", "G.VisualAttributeQueries"),
}


def _config_component_version(config: Path) -> str:
    document = json.loads(config.read_text(encoding="utf-8"))
    version = document.get("component_version") if isinstance(document, dict) else None
    if not isinstance(version, str) or not version:
        raise ValueError(f"{config} requires component_version")
    return version


def preflight_condition_artifacts(
    root: Path,
    source: Mapping[str, Any],
    requested: set[str],
    *,
    configs: Mapping[str, Path],
    chunk_configuration: Mapping[str, Any],
    literature: Path,
    executor: str,
) -> dict[str, dict[str, Any]]:
    """Validate every prior F/G before any case runs (``--load-condition-path``).

    A prior F/G is reusable only when it came from a finished run directory
    whose Person B/A producers, effective chunk configs (content hash), images
    and literature artifact equal the current run.  The per-case D and
    materialized CaseList input are compared again when the stage is reached.
    """

    manifest_path = root / "run_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"--load-condition-path requires a readable run_manifest.json: {exc}"
        ) from exc
    prior_chunks = manifest.get("chunk_configuration") or {}
    if prior_chunks.get("effective_chunk_num") != chunk_configuration.get(
        "effective_chunk_num"
    ):
        raise ValueError(
            "--load-condition-path: effective chunk count differs "
            f"({prior_chunks.get('effective_chunk_num')} != "
            f"{chunk_configuration.get('effective_chunk_num')})"
        )
    for stage in CONDITION_STAGE_ARTIFACTS:
        prior_config = (prior_chunks.get("effective_configs") or {}).get(stage)
        current_config = (chunk_configuration.get("effective_configs") or {}).get(stage)
        if (prior_config is None) != (current_config is None) or (
            prior_config is not None
            and Path(prior_config).name != Path(current_config).name
        ):
            raise ValueError(
                f"--load-condition-path: effective {stage} config differs "
                f"({prior_config} != {current_config})"
            )
    if manifest.get("literature_artifact") != sibling_logical_path(literature):
        raise ValueError(
            "--load-condition-path: literature artifact differs "
            f"({manifest.get('literature_artifact')} != {sibling_logical_path(literature)})"
        )
    literature_mtime = literature.stat().st_mtime_ns
    same_executor = manifest.get("executor") == executor
    executions = {
        (str(item.get("case_id")), item.get("stage")): item
        for item in manifest.get("executions", [])
    }
    producers = {
        stage: _config_component_version(configs[stage])
        for stage in CONDITION_STAGE_ARTIFACTS
    }

    validated: dict[str, dict[str, Any]] = {}
    for raw_case in source["case_list"]:
        case_id = raw_case["case_id"]
        if requested and case_id not in requested:
            continue
        case_dir = root / "cases" / _case_directory_name(case_id)
        entry: dict[str, Any] = {"source_case_dir": str(case_dir)}
        try:
            entry["case_input"] = json.loads(
                (case_dir / "case_input.json").read_text(encoding="utf-8")
            )
            entry["d"] = json.loads(
                (case_dir / "D_dx_pairs.json").read_text(encoding="utf-8")
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"case {case_id}: prior case_input/D cannot be read in {case_dir}: {exc}"
            ) from exc
        for stage, (filename, contract) in CONDITION_STAGE_ARTIFACTS.items():
            path = case_dir / filename
            try:
                data = path.read_bytes()
                artifact = json.loads(data)
                validate_artifact(artifact, contract)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                raise ValueError(
                    f"case {case_id}: prior {contract} is missing or invalid at {path}: {exc}"
                ) from exc
            if artifact["case_id"] != case_id:
                raise ValueError(f"case {case_id}: prior {contract} case_id differs")
            if artifact["producer"] != producers[stage]:
                raise ValueError(
                    f"case {case_id}: prior {contract} producer {artifact['producer']!r} "
                    f"differs from current {producers[stage]!r}"
                )
            record = executions.get((case_id, stage))
            if record is None or record.get("execution_status") not in {
                "executed",
                "loaded_existing_artifact",
            }:
                raise ValueError(
                    f"case {case_id}: prior run_manifest has no finished {stage} record"
                )
            origin_image = record.get("origin_image", record.get("image"))
            if same_executor and origin_image != _executor_artifact(stage, executor):
                raise ValueError(
                    f"case {case_id}: prior {stage} image {origin_image!r} differs "
                    f"from current {_executor_artifact(stage, executor)!r}"
                )
            if path.stat().st_mtime_ns < literature_mtime:
                raise ValueError(
                    f"case {case_id}: literature artifact is newer than prior {path}"
                )
            entry[stage] = {
                "source_artifact_path": str(path),
                "artifact": artifact,
                "artifact_bytes": data,
                "sha256": sha256(data).hexdigest(),
                "origin_image": origin_image,
            }
        validated[case_id] = entry
    return validated


def load_condition_artifact(
    validated_case: Mapping[str, Any],
    stage: str,
    current_case_input: Path,
    current_d: Path,
    output: Path,
    config: Path,
    *,
    effective_config: Path | None,
    chunk_num: int | None,
    log: TextIO,
) -> dict[str, Any]:
    """Materialize a preflighted F or G after checking the exact current inputs."""

    started = time.monotonic()
    item = validated_case[stage]
    case_id = item["artifact"]["case_id"]
    current_input = json.loads(current_case_input.read_text(encoding="utf-8"))
    if current_input != validated_case["case_input"]:
        raise ValueError(
            f"case {case_id}: materialized CaseList input differs from "
            f"{validated_case['source_case_dir']}"
        )
    if json.loads(current_d.read_text(encoding="utf-8")) != validated_case["d"]:
        raise ValueError(
            f"case {case_id}: current D.DxPairs differs from "
            f"{validated_case['source_case_dir']}"
        )
    destination = resolve_run_path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(item["artifact_bytes"])
    elapsed = round(time.monotonic() - started, 3)
    contract = CONDITION_STAGE_ARTIFACTS[stage][1]
    message = (
        f"case {case_id}: loaded validated {contract} from "
        f"{item['source_artifact_path']} into {destination}"
    )
    print(f"\n=== {COMPONENTS[stage]['module']} (loaded) ===", flush=True)
    print(message, flush=True)
    log.write(message + "\n")
    log.flush()
    record = {
        "stage": stage,
        "module": COMPONENTS[stage]["module"],
        "config": config.relative_to(ROOT).as_posix(),
        "image": None,
        "origin_image": item["origin_image"],
        "elapsed_seconds": elapsed,
        "execution_status": "loaded_existing_artifact",
        "source_artifact_path": item["source_artifact_path"],
        "artifact_path": sibling_logical_path(destination),
        "artifact_sha256": item["sha256"],
        "producer": item["artifact"]["producer"],
    }
    if effective_config is not None:
        record["effective_config"] = sibling_logical_path(effective_config)
        record["chunk_num"] = chunk_num
    return record


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _portable_external_wsi_mounts(
    mounts: list[tuple[Path, str]],
    data_prefix_path: Path,
) -> list[dict[str, str]]:
    """Serialize host-specific WSI binds as dataset-prefix-relative records."""

    records: list[dict[str, str]] = []
    for source, target in mounts:
        resolved_source = source.resolve()
        try:
            relative_source = resolved_source.relative_to(data_prefix_path)
        except ValueError as exc:
            raise ValueError(
                f"External WSI mount is outside --data-prefix-path: {source}"
            ) from exc
        records.append(
            {
                "source_relative_path": relative_source.as_posix(),
                "container_target": target,
            }
        )
    return records


def build_clee_handoff_case(
    *,
    artifacts: Path,
    case_id: str,
    d_path: Path,
    h_path: Path,
    i_path: Path,
    external_wsi_mounts: list[tuple[Path, str]],
    data_prefix_path: Path,
) -> dict[str, Any]:
    """Build one portable, checksummed Person E handoff record."""

    d_artifact = json.loads(d_path.read_text(encoding="utf-8"))
    h_artifact = json.loads(h_path.read_text(encoding="utf-8"))
    validate_artifact(d_artifact, "D.DxPairs")
    validate_artifact(h_artifact, "H.MatchedROIs")
    if d_artifact["case_id"] != case_id or h_artifact["case_id"] != case_id:
        raise ValueError(f"D/H case_id does not match handoff case {case_id!r}")
    if i_path.exists():
        raise FileExistsError(
            "Refusing to create a CLEE handoff over an existing Person E "
            f"artifact: {i_path}. Use a fresh --artifacts directory."
        )
    return {
        "case_id": case_id,
        "d_artifact": d_path.relative_to(artifacts).as_posix(),
        "d_sha256": _sha256_file(d_path),
        "h_artifact": h_path.relative_to(artifacts).as_posix(),
        "h_sha256": _sha256_file(h_path),
        "i_artifact": i_path.relative_to(artifacts).as_posix(),
        "external_wsi_mounts": _portable_external_wsi_mounts(
            external_wsi_mounts,
            data_prefix_path,
        ),
        "status": "pending_person_e_on_hpc",
    }


def write_clee_handoff(
    *,
    artifacts: Path,
    source_pipeline: str,
    cases: list[dict[str, Any]],
    clee_configuration: Mapping[str, Any],
    clee_runtime_config: Path,
) -> Path:
    """Write the explicit marker accepted by the HPC-only Person E runner."""

    if int(
        clee_configuration["effective_max_roi_dxitem_inputs_per_forward"]
    ) != 500:
        raise ValueError("HPC CLEE handoff requires an effective maximum of 500")
    if int(clee_configuration["effective_pp_num_gpus"]) != 4:
        raise ValueError("HPC CLEE handoff requires pp_num_gpus=4")
    if (
        clee_configuration["effective_attention_implementation"]
        != "flash_attention_3"
    ):
        raise ValueError("HPC CLEE handoff requires flash_attention_3")
    if clee_configuration["effective_model_dtype"] != "bfloat16":
        raise ValueError("HPC CLEE handoff requires BF16 model kernels")
    path = artifacts / "clee_handoff.json"
    document = {
        "handoff_type": "WLW.PersonE.CLEE",
        "schema_version": "1.0",
        "status": "pending",
        "source_pipeline": source_pipeline,
        "source_profile": "production",
        "source_run_manifest": "run_manifest.json",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "clee_configuration": dict(clee_configuration),
        "clee_runtime_config": clee_runtime_config.relative_to(
            artifacts
        ).as_posix(),
        "clee_runtime_config_sha256": _sha256_file(clee_runtime_config),
        "cases": cases,
    }
    path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _reference_wsi_ids(record: dict, case: dict) -> list[str]:
    explicit = record.get("referenceWSI")
    if explicit is not None:
        if not isinstance(explicit, list):
            raise ValueError("structured_report referenceWSI must be an array")
        return list(explicit)

    reference_types = record.get("referenceType", [])
    if not isinstance(reference_types, list):
        raise ValueError("structured_report referenceType must be an array")
    allowed = {str(item).upper() for item in reference_types}
    return [
        stain["stain_id"]
        for block in case["tissue_blocks"]
        for stain in block["stains"]
        if not allowed or str(stain["stain_type"]).upper() in allowed
    ]


def _reference_blocks(reference_wsi: list[str], case: dict) -> list[str] | None:
    selected = set(reference_wsi)
    blocks = list(
        dict.fromkeys(
            str(block["block_id"])
            for block in case["tissue_blocks"]
            if str(block["block_id"])
            and any(stain["stain_id"] in selected for stain in block["stains"])
        )
    )
    return blocks or None


def _build_structured_report_artifact(
    materialized_source: dict,
    source_report: dict,
    case_list_path: Path,
) -> dict:
    """Build D.DxPairs without invoking report_decompose."""

    case = deepcopy(materialized_source["case_list"][0])
    case_id = case["case_id"]
    records: dict[str, dict] = {}
    label_warnings: list[dict] = []
    source_records = source_report["DxItems"]
    for index, dx_item in enumerate(materialized_source["DxItem_list"], start=1):
        source_record = source_records[dx_item]
        result = _canonicalize_input_dx_result(
            dx_item,
            source_record.get("DxResultCls"),
            context=f"Case {case_id!r} DxItem {dx_item!r} DxResultCls",
        )
        result_text = source_record.get("DxResultTxt", result)
        raw_result_text = source_record.get("DxResultRawTxt")
        if dx_item == "Histologic_Type":
            result_text = canonicalize_label_text(result_text)
            raw_result_text = canonicalize_label_text(raw_result_text)
        reference_wsi = _reference_wsi_ids(source_record, case)
        reference_block = source_record.get("referenceBlock")
        if "referenceBlock" not in source_record:
            reference_block = _reference_blocks(reference_wsi, case)

        record = {
            "dx_pair_id": source_record.get(
                "dx_pair_id", f"{case_id}-structured-dx-{index:03d}"
            ),
            "source_report_id": source_record.get(
                "source_report_id", f"{case_id}-structured-report"
            ),
            "DxResultCls": result,
            "DxResultTxt": result_text,
            "DxResultRawTxt": raw_result_text,
            "referenceBlock": reference_block,
            "referenceType": deepcopy(source_record.get("referenceType", [])),
            "referenceWSI": reference_wsi,
            "appear_reportTypes": deepcopy(
                source_record.get("appear_reportTypes", [])
            ),
            "optionTypes": source_record.get("optionTypes", "provided"),
            "has_numericalData": source_record.get("has_numericalData", False),
        }
        records[dx_item] = record
        if UNRECOGNIZED_LABEL_KEY in source_record:
            label_warnings.append(
                {
                    "dx_item": dx_item,
                    "dx_pair_id": record["dx_pair_id"],
                    "input_DxResultCls": source_record[UNRECOGNIZED_LABEL_KEY],
                    "normalized_DxResultCls": result,
                    "reason": "not a canonical class or known alias; catch-all applied",
                }
            )

    case["structured_report"] = {
        "reportType": source_report.get("reportType"),
        "reportSubTypes": deepcopy(source_report.get("reportSubTypes", [])),
        "DxItems": records,
    }
    for block in case["tissue_blocks"]:
        for stain in block["stains"]:
            stain["roi_num"] = 0
            stain["roi_list"] = []

    return {
        "contract": "D.DxPairs",
        "schema_version": "2.0",
        "artifact_id": f"D-structured-{case_id}",
        "case_id": case_id,
        "producer": STRUCTURED_REPORT_PRODUCER,
        "payload": {
            "data_mode": "inference",
            "DxItem_list": list(materialized_source["DxItem_list"]),
            "reference_versions": {
                "structured_report_input": {
                    "source_path": sibling_logical_path(case_list_path),
                    "result_class_normalization": "canonical_histologic_type",
                    "label_normalization_warnings": label_warnings,
                }
            },
            "case_list": [case],
        },
    }


def _docker_command(
    stage: str,
    inputs: list[Path],
    output: Path,
    config: Path,
    external_wsi_mounts: list[tuple[Path, str]],
    runtime_config: Path | None = None,
) -> list[str]:
    component = COMPONENTS[stage]
    image = os.environ.get(component["image_env"], component["image"])
    container_config = _container_config_path(config)
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--shm-size",
        "8g",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
        "-v",
        f"{REFERENCE_ROOT.resolve()}:/reference:ro",
        "-v",
        f"{RUN_ROOT.resolve()}:/run",
    ]
    for source, target in external_wsi_mounts:
        command.extend(
            [
                "--mount",
                f"type=bind,source={source},target={target},readonly",
            ]
        )
    if runtime_config is not None:
        resolved_runtime_config = resolve_run_path(runtime_config)
        if not resolved_runtime_config.is_file():
            raise FileNotFoundError(
                f"Runtime component config does not exist: {resolved_runtime_config}"
            )
        command.extend(
            [
                "--mount",
                (
                    f"type=bind,source={resolved_runtime_config},"
                    f"target={container_config},readonly"
                ),
            ]
        )
    if component["gpu"]:
        command.extend(
            [
                "--gpus",
                "all",
                "-e",
                "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            ]
        )
    command.extend(
        [
            "--entrypoint",
            "python",
            image,
            "-m",
            component["module"],
        ]
    )
    for input_path in inputs:
        command.extend(["--input", _container_run_path(input_path)])
    command.extend(
        [
            "--output",
            _container_run_path(output),
            "--config",
            container_config,
        ]
    )
    return command


def _sif_command(
    stage: str,
    inputs: list[Path],
    output: Path,
    config: Path,
    external_wsi_mounts: list[tuple[Path, str]],
    runtime_config: Path | None = None,
) -> list[str]:
    """Build the Singularity / Apptainer command without importing it for Docker runs."""

    from pipeline.run_pipeline_SIF import build_sif_command

    return build_sif_command(
        stage,
        inputs,
        output,
        config,
        external_wsi_mounts,
        runtime_config=runtime_config,
    )


def _executor_artifact(stage: str, executor: str) -> str | None:
    if executor == "docker":
        component = COMPONENTS[stage]
        return os.environ.get(component["image_env"], component["image"])
    if executor == "sif":
        from pipeline.run_pipeline_SIF import sif_image_path

        return str(sif_image_path(stage))
    return None


def _local_command(
    stage: str,
    inputs: list[Path],
    output: Path,
    config: Path,
) -> list[str]:
    command = [sys.executable, "-m", COMPONENTS[stage]["module"]]
    for input_path in inputs:
        command.extend(["--input", str(input_path)])
    command.extend(["--output", str(output), "--config", str(config)])
    return command


def _run_logged(command: list[str], log: TextIO) -> None:
    rendered = " ".join(command)
    print(f"$ {rendered}", flush=True)
    log.write(f"$ {rendered}\n")
    log.flush()
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    captured_output: deque[str] = deque(maxlen=200)
    for line in process.stdout:
        captured_output.append(line)
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(
            return_code,
            command,
            output="".join(captured_output),
        )


def _skippable_case_error(
    stage: str,
    error: subprocess.CalledProcessError,
) -> tuple[str, str] | None:
    """Return ``(error_type, reason)`` for explicitly skippable case errors."""

    markers = SKIPPABLE_CASE_ERROR_MARKERS.get(stage, ())
    if not markers or not isinstance(error.output, str):
        return None
    for line in reversed(error.output.splitlines()):
        for marker, error_type in markers:
            if marker in line:
                return error_type, line.split(marker, 1)[1].strip()
    return None


def run_component(
    stage: str,
    inputs: list[Path],
    output: Path,
    config: Path,
    *,
    executor: str,
    log: TextIO,
    external_wsi_mounts: list[tuple[Path, str]] | None = None,
    runtime_config: Path | None = None,
    chunk_num: int | None = None,
    max_roi_dxitem_inputs_per_forward: int | None = None,
) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    if executor == "docker":
        command = _docker_command(
            stage,
            inputs,
            output,
            config,
            external_wsi_mounts or [],
            runtime_config,
        )
    elif executor == "sif":
        command = _sif_command(
            stage,
            inputs,
            output,
            config,
            external_wsi_mounts or [],
            runtime_config,
        )
    elif executor == "local":
        if runtime_config is not None:
            raise ValueError("Runtime config overrides require docker or sif")
        command = _local_command(stage, inputs, output, config)
    else:
        raise ValueError(f"Unsupported executor: {executor!r}")
    print(f"\n=== {COMPONENTS[stage]['module']} ===", flush=True)
    started = time.monotonic()
    _run_logged(command, log)
    elapsed = round(time.monotonic() - started, 3)
    record = {
        "stage": stage,
        "module": COMPONENTS[stage]["module"],
        "config": config.relative_to(ROOT).as_posix(),
        "image": _executor_artifact(stage, executor),
        "elapsed_seconds": elapsed,
        "execution_status": "executed",
    }
    if runtime_config is not None:
        record["effective_config"] = sibling_logical_path(runtime_config)
    if chunk_num is not None:
        record["chunk_num"] = chunk_num
    if max_roi_dxitem_inputs_per_forward is not None:
        record["max_roi_dxitem_inputs_per_forward"] = (
            max_roi_dxitem_inputs_per_forward
        )
    return record


def _assert_production_literature(path: Path) -> None:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    validate_artifact(artifact, "A.Literature")
    corpus = artifact["payload"]["corpus"]
    if artifact["producer"].endswith("example-stub:0.1.0") or corpus["corpus_id"] == "example-corpus":
        raise ValueError(
            "Production pipeline refuses the synthetic A.Literature artifact. "
            "Run pipeline/run_prepare_literature.py first."
        )


def main(*, default_executor: str | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the WLW pipeline once per CaseList case")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default="production",
        help="production uses native configs; example is contract-test only",
    )
    parser.add_argument(
        "--executor",
        choices=("docker", "sif", "local"),
        help=(
            "default: docker for production, local for example; "
            "pipeline/run_pipeline_SIF.py defaults to sif"
        ),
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
        help="dataset directory used to resolve every relative WSI path in CaseList",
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
        default=RUN_ROOT / "output" / "pipeline",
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
        type=_positive_chunk_num,
        help=(
            "override the Person B retrieval chunk count (Person A generation "
            "uses every retrieved chunk); default: read the production configs"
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
        "--load-condition-path",
        type=Path,
        help=(
            "load validated Person B F_chunks.json and Person A G_queries.json "
            "from a prior full-pipeline result directory instead of running "
            "knowledge_retrieval and query_generation"
        ),
    )
    parser.add_argument(
        "--max_roi_dxitem_inputs_per_forward",
        "--max-roi-dxitem-inputs-per-forward",
        dest="max_roi_dxitem_inputs_per_forward",
        type=_positive_max_roi_dxitem_inputs_per_forward,
        help=(
            "override Person E's forward-input limit; default: read the "
            "selected Person E config"
        ),
    )
    parser.add_argument(
        "--person-e-pp-num-gpus",
        type=_positive_person_e_pp_num_gpus,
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

    load_condition_root = None
    if args.load_condition_path is not None:
        load_condition_root = args.load_condition_path.expanduser().resolve()
        if not load_condition_root.is_dir():
            raise ValueError(
                "--load-condition-path must be an existing directory: "
                f"{load_condition_root}"
            )

    executor = args.executor or default_executor or (
        "docker" if args.profile == "production" else "local"
    )
    if args.profile == "production" and executor not in {"docker", "sif"}:
        raise ValueError(
            "The production profile requires --executor docker or --executor sif"
        )
    if (
        executor == "local"
        and (
            args.max_roi_dxitem_inputs_per_forward is not None
            or args.person_e_pp_num_gpus is not None
            or args.person_e_attention_implementation is not None
        )
    ):
        raise ValueError(
            "Person E runtime overrides require docker or sif"
        )
    if args.pass_to_hpc_clee and args.profile != "production":
        raise ValueError("--pass-to-hpc-clee requires --profile production")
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

    configs = _load_profile_configs(args.profile)
    interest_pattern_settings = _load_interest_pattern_settings(
        configs["interest_pattern"]
    )
    visual_attribute_settings = (
        _load_visual_attribute_settings(configs["visual_attribute_extraction"])
        if load_visual_attribute_root is not None
        else None
    )
    case_list_path = resolve_run_path(args.case_list)
    data_prefix_path = _resolve_data_prefix_path(args.data_prefix_path)
    literature = resolve_run_path(args.literature)
    artifacts = resolve_run_path(args.artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)
    runtime_configs, chunk_configuration = _prepare_chunk_runtime_configs(
        args.profile,
        configs,
        args.chunk_num,
        artifacts,
    )
    clee_runtime_config, clee_configuration = _prepare_clee_runtime_config(
        configs["clee"],
        args.max_roi_dxitem_inputs_per_forward,
        artifacts,
        requested_pp_num_gpus=args.person_e_pp_num_gpus,
        requested_attention_implementation=(
            args.person_e_attention_implementation
        ),
        materialize=executor in {"docker", "sif"} or args.pass_to_hpc_clee,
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
    if args.profile == "production":
        _assert_production_literature(literature)
    source = (
        _load_structured_case_list_input(case_list_path)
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
        preflighted_visual_attributes = preflight_visual_attribute_artifacts(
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
    preflighted_conditions: dict[str, dict[str, Any]] = {}
    if load_condition_root is not None:
        preflighted_conditions = preflight_condition_artifacts(
            load_condition_root,
            source,
            requested,
            configs=configs,
            chunk_configuration=chunk_configuration,
            literature=literature,
            executor=executor,
        )
    if args.pass_to_hpc_clee:
        for raw_case in source["case_list"]:
            if requested and raw_case["case_id"] not in requested:
                continue
            pending_i = (
                artifacts
                / "cases"
                / _case_directory_name(raw_case["case_id"])
                / "I_selected_rois.json"
            )
            if pending_i.exists():
                raise FileExistsError(
                    "Refusing to create a CLEE handoff over an existing Person E "
                    f"artifact: {pending_i}. Use a fresh --artifacts directory."
                )

    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = LOGS / f"pipeline-{args.profile}-{stamp}.log"
    completed_cases = []
    passed_cases: list[dict[str, Any]] = []
    skipped_cases = []
    execution_records = []
    used_directories: set[str] = set()

    with log_path.open("w", encoding="utf-8") as log:
        log.write(
            json.dumps(
                {
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                    "profile": args.profile,
                    "executor": executor,
                    "case_list": sibling_logical_path(case_list_path),
                    "data_prefix_path": str(data_prefix_path),
                    "literature": sibling_logical_path(literature),
                    "has_structured_report": args.has_structured_report,
                    "chunk_configuration": chunk_configuration,
                    "clee_configuration": clee_configuration,
                    "pass_to_hpc_clee": args.pass_to_hpc_clee,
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
                    "load_condition_path": (
                        str(load_condition_root)
                        if load_condition_root is not None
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
            directory_name = _case_directory_name(case_id)
            if directory_name in used_directories:
                raise ValueError(f"Case directory collision after normalization: {case_id!r}")
            used_directories.add(directory_name)

            case_artifacts = artifacts / "cases" / directory_name
            case_input = case_artifacts / "case_input.json"
            d = case_artifacts / "D_dx_pairs.json"
            e = case_artifacts / "E_rois.json"
            f = case_artifacts / "F_chunks.json"
            g = case_artifacts / "G_queries.json"
            j = case_artifacts / "J_attributes.json"
            h = case_artifacts / "H_matches.json"
            selected_rois = case_artifacts / "I_selected_rois.json"
            external_wsi_mounts = (
                _external_wsi_mounts(raw_case, data_prefix_path)
                if executor in {"docker", "sif"}
                else []
            )
            materialized_source = _materialize_case(
                source,
                raw_case,
                data_prefix_path,
                executor=executor,
            )
            write_case_list_input(
                materialized_source,
                case_input,
            )

            print(f"\n##### case {case_id} #####", flush=True)
            if args.has_structured_report:
                print(
                    "\n=== structured report -> D.DxPairs "
                    "(report_decompose skipped) ===",
                    flush=True,
                )
                write_artifact(
                    _build_structured_report_artifact(
                        materialized_source,
                        raw_case["structured_report"],
                        case_list_path,
                    ),
                    d,
                    "D.DxPairs",
                )
                log.write(
                    f"case {case_id}: built D.DxPairs from structured_report; "
                    "report_decompose skipped\n"
                )
                log.flush()

            stages = [
                ("interest_pattern", [case_input], e),
                ("knowledge_retrieval", [literature, d], f),
                ("query_generation", [d, f], g),
                ("visual_attribute_extraction", [e], j),
                ("visual_filter", [j, g], h),
            ]
            if not args.pass_to_hpc_clee:
                stages.append(("clee", [d, h], selected_rois))
            if not args.has_structured_report:
                stages.insert(0, ("report_decompose", [case_input], d))
            case_execution = []
            case_skipped = False
            for stage, inputs, output in stages:
                record = None
                if (
                    stage == "interest_pattern"
                    and load_interest_pattern_root is not None
                ):
                    source_e = _resolve_loaded_interest_pattern_path(
                        load_interest_pattern_root,
                        directory_name,
                        allow_direct_artifact=selected_case_count == 1,
                    )
                    record = load_interest_pattern_artifact(
                        source_e,
                        output,
                        materialized_source,
                        raw_case,
                        data_prefix_path,
                        configs[stage],
                        interest_pattern_settings,
                        log=log,
                    )
                elif (
                    stage in CONDITION_STAGE_ARTIFACTS
                    and load_condition_root is not None
                ):
                    record = load_condition_artifact(
                        preflighted_conditions[case_id],
                        stage,
                        case_input,
                        d,
                        output,
                        configs[stage],
                        effective_config=runtime_configs.get(stage),
                        chunk_num=(
                            chunk_configuration["effective_chunk_num"]
                            if stage in runtime_configs
                            else None
                        ),
                        log=log,
                    )
                elif (
                    stage == "visual_attribute_extraction"
                    and load_visual_attribute_root is not None
                ):
                    record = load_visual_attribute_artifact(
                        preflighted_visual_attributes[case_id],
                        e,
                        output,
                        configs[stage],
                        log=log,
                    )
                try:
                    if record is None:
                        record = run_component(
                            stage,
                            inputs,
                            output,
                            configs[stage],
                            executor=executor,
                            log=log,
                            external_wsi_mounts=external_wsi_mounts,
                            runtime_config=(
                                clee_runtime_config
                                if stage == "clee"
                                else runtime_configs.get(stage)
                            ),
                            chunk_num=(
                                chunk_configuration["effective_chunk_num"]
                                if stage in runtime_configs
                                else None
                            ),
                            max_roi_dxitem_inputs_per_forward=(
                                clee_configuration[
                                    "effective_max_roi_dxitem_inputs_per_forward"
                                ]
                                if stage == "clee"
                                else None
                            ),
                        )
                except subprocess.CalledProcessError as exc:
                    skip_error = _skippable_case_error(stage, exc)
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

            if args.pass_to_hpc_clee:
                passed_case = build_clee_handoff_case(
                    artifacts=artifacts,
                    case_id=case_id,
                    d_path=d,
                    h_path=h,
                    i_path=selected_rois,
                    external_wsi_mounts=external_wsi_mounts,
                    data_prefix_path=data_prefix_path,
                )
                passed_case["case_input_path"] = case_input.relative_to(
                    artifacts
                ).as_posix()
                passed_case["visual_attributes_path"] = j.relative_to(
                    artifacts
                ).as_posix()
                passed_case["elapsed_seconds_before_handoff"] = round(
                    sum(item["elapsed_seconds"] for item in case_execution), 3
                )
                passed_cases.append(passed_case)
            else:
                completed_cases.append(
                    {
                        "case_id": case_id,
                        "case_input_path": case_input.relative_to(
                            artifacts
                        ).as_posix(),
                        "visual_attributes_path": j.relative_to(
                            artifacts
                        ).as_posix(),
                        "selected_rois_path": selected_rois.relative_to(
                            artifacts
                        ).as_posix(),
                        "elapsed_seconds": round(
                            sum(item["elapsed_seconds"] for item in case_execution),
                            3,
                        ),
                    }
                )

    clee_handoff_path = None
    if args.pass_to_hpc_clee:
        assert clee_runtime_config is not None
        clee_handoff_path = write_clee_handoff(
            artifacts=artifacts,
            source_pipeline="full",
            cases=passed_cases,
            clee_configuration=clee_configuration,
            clee_runtime_config=clee_runtime_config,
        )

    run_manifest = {
        "profile": args.profile,
        "executor": executor,
        "data_prefix_path": str(data_prefix_path),
        "has_structured_report": args.has_structured_report,
        "chunk_configuration": chunk_configuration,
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
        "load_condition_path": (
            str(load_condition_root) if load_condition_root is not None else None
        ),
        "case_list": sibling_logical_path(case_list_path),
        "literature_artifact": sibling_logical_path(literature),
        "log_path": sibling_logical_path(log_path),
        "completed_cases": completed_cases,
        "passed_cases": passed_cases,
        "skipped_cases": skipped_cases,
        "executions": execution_records,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    run_manifest_path = artifacts / "run_manifest.json"
    run_manifest_path.write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"\nPipeline complete: {len(completed_cases)} completed, "
        f"{len(passed_cases)} passed to HPC CLEE, "
        f"{len(skipped_cases)} skipped. "
        f"Run manifest: {run_manifest_path}\nLog: {log_path}"
    )


if __name__ == "__main__":
    main()
