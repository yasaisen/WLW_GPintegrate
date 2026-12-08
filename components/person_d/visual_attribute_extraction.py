"""Person D E.ROIs -> J.VisualAttributes extraction stage."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Mapping

from components.person_d.attribute_extractor import (
    ALGORITHM,
    MODEL_NAME,
    QUERY_TEXT_MODES,
    RULE_PROFILE,
    ConchSlidingWindowExtractor,
    ExtractionResult,
    load_prompt_specs,
    visual_attribute_vocabulary,
)
from components.person_d.attribute_rules_v0 import validate_rule_vocabulary
from components.person_d.ensemble_scoring import POLICY as ENSEMBLE_POLICY
from components.person_d.ensemble_scoring import (
    absence_top_fraction,
    load_ensemble_specs,
    multi_label_spec,
)
from contracts.metadata import single_case
from contracts.paths import resolve_person_reference_path, sibling_logical_path
from contracts.runtime import cli_parser, load_config, load_inputs, write_artifact


NATIVE_BACKEND = "conch_sliding_window"
ENSEMBLE_BACKEND = "conch_prompt_ensemble"
LEGACY_POLICY = "legacy_v0_attribute_specific_rule_engine"
DECISION_POLICIES = frozenset({LEGACY_POLICY, ENSEMBLE_POLICY})
FIXED_TARGET_MPP = 0.5
SUPPORTED_PROMPT_VERSIONS = frozenset({"1.2.1", "1.2.2"})


def decision_policy(config: Mapping[str, Any]) -> str:
    policy = config.get("decision_policy", LEGACY_POLICY)
    if policy not in DECISION_POLICIES:
        raise ValueError(
            f"Person D extraction decision_policy must be one of {sorted(DECISION_POLICIES)}"
        )
    return policy


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checked_reference(
    raw_path: Any, expected_sha256: Any, *, label: str
) -> tuple[Path, str]:
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"Person D extraction requires {label}_path")
    path = resolve_person_reference_path("person_d", raw_path)
    if not path.is_file():
        raise FileNotFoundError(f"Person D {label} is missing: {path}")
    actual = _sha256(path)
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError(f"Person D extraction requires {label}_sha256")
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"Person D {label} SHA-256 mismatch: expected {expected_sha256}, "
            f"got {actual}"
        )
    return path, actual


def validate_extraction_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "model_path",
        "model_sha256",
        "prompts_path",
        "prompts_sha256",
        "batch_size",
        "target_mpp",
        "window_size",
        "stride",
        "query_text_mode",
        "query_text_idx",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(f"Person D extraction config is missing {missing}")
    config = dict(raw)
    for key in ("batch_size", "window_size", "stride"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Person D extraction {key} must be a positive integer")
    if config["stride"] > config["window_size"]:
        raise ValueError("Person D extraction stride cannot exceed window_size")
    mode = config["query_text_mode"]
    if mode not in QUERY_TEXT_MODES:
        raise ValueError(
            f"Person D extraction query_text_mode must be one of "
            f"{sorted(QUERY_TEXT_MODES)}"
        )
    query_idx = config["query_text_idx"]
    if isinstance(query_idx, bool) or not isinstance(query_idx, int) or query_idx < 0:
        raise ValueError("Person D extraction query_text_idx must be nonnegative")
    for key in ("target_mpp",):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Person D extraction {key} must be numeric")
        if not math.isfinite(float(value)):
            raise ValueError(f"Person D extraction {key} must be finite")
    if float(config["target_mpp"]) <= 0:
        raise ValueError("Person D extraction target_mpp must be positive")
    if not math.isclose(float(config["target_mpp"]), FIXED_TARGET_MPP):
        raise ValueError(
            f"Person D v0 extraction target_mpp must be fixed at {FIXED_TARGET_MPP}"
        )
    if decision_policy(config) == ENSEMBLE_POLICY:
        views = config.get("views")
        if not isinstance(views, list) or not views or len(set(views)) != len(views):
            raise ValueError("Person D ensemble extraction requires a unique nonempty views list")
    return config


def load_prompt_document(
    extraction_config: Mapping[str, Any],
) -> tuple[Path, dict[str, Any]]:
    config = validate_extraction_config(extraction_config)
    path, _ = _checked_reference(
        config["prompts_path"], config["prompts_sha256"], label="prompts"
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("Person D prompt metadata must be a JSON object")
    # run_Dpipeline's stable integration interface expects this normalized key.
    document = deepcopy(document)
    if document.get("version") not in SUPPORTED_PROMPT_VERSIONS:
        raise ValueError(
            f"Expected visualAttrs prompt metadata version in {sorted(SUPPORTED_PROMPT_VERSIONS)}"
        )
    document["attributes"] = visual_attribute_vocabulary(document)
    validate_rule_vocabulary(document["attributes"])
    if decision_policy(config) == ENSEMBLE_POLICY:
        load_ensemble_specs(document)
        absence_top_fraction(document)
        multi_label_spec(document)
    else:
        load_prompt_specs(
            document,
            query_text_mode=config["query_text_mode"],
            query_text_idx=config["query_text_idx"],
        )
    return path, document


def extraction_provenance(
    extraction_config: Mapping[str, Any], device: str
) -> dict[str, Any]:
    config = validate_extraction_config(extraction_config)
    model_path, model_sha = _checked_reference(
        config["model_path"], config["model_sha256"], label="model"
    )
    prompt_path, prompt_sha = _checked_reference(
        config["prompts_path"], config["prompts_sha256"], label="prompts"
    )
    prompt_version = json.loads(prompt_path.read_text(encoding="utf-8")).get("version")
    if decision_policy(config) == ENSEMBLE_POLICY:
        return {
            "backend": ENSEMBLE_BACKEND,
            "algorithm": "conch_multiview_prompt_ensemble_v1",
            "implemented": True,
            "model": {
                "name": MODEL_NAME,
                "path": sibling_logical_path(model_path),
                "sha256": model_sha,
            },
            "prompts": {
                "path": sibling_logical_path(prompt_path),
                "sha256": prompt_sha,
                "metadata_version": prompt_version,
            },
            "device": device,
            "batch_size": config["batch_size"],
            "views": list(config["views"]),
            "view_window": 448,
            "view_stride": 224,
            "logit_scale": "conch_learned_logit_scale",
            "option_prototype": "normalized_mean_of_queries_x_conchScoring.promptTemplates",
            "window_aggregation": "mean_softmax_over_windows_then_mean_over_views",
            "neutral_option_policy": "assessability_fallback_conchScoring.assessability",
            "decision_policy": ENSEMBLE_POLICY,
            "missing_mpp_fallback": 1.0,
        }
    return {
        "backend": NATIVE_BACKEND,
        "algorithm": ALGORITHM,
        "rule_profile": RULE_PROFILE,
        "implemented": True,
        "model": {
            "name": MODEL_NAME,
            "path": sibling_logical_path(model_path),
            "sha256": model_sha,
        },
        "prompts": {
            "path": sibling_logical_path(prompt_path),
            "sha256": prompt_sha,
            "metadata_version": prompt_version,
        },
        "device": device,
        "batch_size": config["batch_size"],
        "target_mpp": float(config["target_mpp"]),
        "window_size": config["window_size"],
        "stride": config["stride"],
        "query_text_mode": config["query_text_mode"],
        "query_text_idx": (
            config["query_text_idx"]
            if config["query_text_mode"] == "index"
            else None
        ),
        "query_matrix_aggregation": (
            "single_query_matrix"
            if config["query_text_mode"] == "index"
            else "pointwise_mean_query_matrices_per_option"
        ),
        "decision_policy": "legacy_v0_attribute_specific_rule_engine",
        "missing_mpp_fallback": 1.0,
    }


def load_extractor(
    extraction_config: Mapping[str, Any], device: str
) -> Any:
    config = validate_extraction_config(extraction_config)
    model_path, _ = _checked_reference(
        config["model_path"], config["model_sha256"], label="model"
    )
    _, document = load_prompt_document(config)
    if decision_policy(config) == ENSEMBLE_POLICY:
        from components.person_d.ensemble_extractor import ConchEnsembleExtractor

        return ConchEnsembleExtractor(
            model_path,
            document,
            device_name=device,
            batch_size=config["batch_size"],
            views=config["views"],
        )
    specs, prompts = load_prompt_specs(
        document,
        query_text_mode=config["query_text_mode"],
        query_text_idx=config["query_text_idx"],
    )
    return ConchSlidingWindowExtractor(
        model_path,
        prompts,
        specs,
        device_name=device,
        batch_size=config["batch_size"],
        target_mpp=float(config["target_mpp"]),
        window_size=config["window_size"],
        stride=config["stride"],
        query_text_mode=config["query_text_mode"],
        query_text_idx=config["query_text_idx"],
    )


def _producer(config: Mapping[str, Any], mode: str) -> str:
    producer = config.get("component_version")
    if config.get("mode") != mode or not isinstance(producer, str) or not producer:
        raise ValueError(
            f"Person D {mode} extraction requires component_version and mode={mode!r}"
        )
    return producer


def _validate_e(e_artifact: Mapping[str, Any]) -> str:
    case = single_case(dict(e_artifact))
    if e_artifact.get("case_id") != case.get("case_id"):
        raise ValueError("E case_id does not match its payload case")
    return str(e_artifact["case_id"])


def _reference_versions(
    e_artifact: Mapping[str, Any], extraction_entry: Mapping[str, Any]
) -> dict[str, Any]:
    references = deepcopy(e_artifact["payload"].get("reference_versions", {}))
    own_entries = {
        "roi_source": {
            "artifact_id": e_artifact["artifact_id"],
            "producer": e_artifact["producer"],
            "reference_versions": deepcopy(
                e_artifact["payload"].get("reference_versions", {})
            ),
        },
        "visual_attribute_extraction": deepcopy(dict(extraction_entry)),
    }
    collisions = set(own_entries) & set(references)
    if collisions:
        raise ValueError(f"E reference_versions already defines {sorted(collisions)}")
    references.update(own_entries)
    return references


def build_example_artifact(
    e_artifact: dict[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    case_id = _validate_e(e_artifact)
    producer = _producer(config, "example")
    payload = deepcopy(e_artifact["payload"])
    for block in payload["case_list"][0]["tissue_blocks"]:
        for stain in block["stains"]:
            for roi in stain["roi_list"]:
                roi["visualAttrs"] = {}
                roi["visualAttrs_info"] = {
                    "status": "skipped",
                    "backend": "example_stub",
                    "producer": producer,
                    "reason": "example_stub_no_evaluation",
                    "implemented": False,
                }
            stain["roi_num"] = len(stain["roi_list"])
    payload["reference_versions"] = _reference_versions(
        e_artifact,
        {
            "backend": "example_stub",
            "implemented": False,
            "models_loaded": False,
        },
    )
    return {
        "contract": "J.VisualAttributes",
        "schema_version": "2.0",
        "artifact_id": f"J-example-{case_id}",
        "case_id": case_id,
        "producer": producer,
        "payload": payload,
    }


def _serialized_result(result: ExtractionResult | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(result, Mapping):
        # Preserve the long-standing run_Dpipeline extractor seam used by
        # lightweight callers while the production backend returns the typed
        # result below.
        values = result.get("values", result.get("consistent"))
        models = result.get("models")
        if not isinstance(values, Mapping) or not isinstance(models, Mapping):
            raise ValueError("Person D extractor returned an invalid mapping")
        return {
            "values": deepcopy(dict(values)),
            "models": deepcopy(dict(models)),
            "inference": deepcopy(dict(result.get("inference", {}))),
        }
    return {
        "values": deepcopy(result.values),
        "models": {"CONCH": deepcopy(result.predictions)},
        "inference": {
            "input_size": list(result.input_size),
            "mpp_rescaled_size": list(result.mpp_rescaled_size),
            "processed_size": list(result.processed_size),
            "window_count": result.window_count,
            "current_mpp": deepcopy(result.current_mpp),
            "target_mpp": result.target_mpp,
            "mpp_imputed": result.mpp_imputed,
        },
    }


def build_native_artifact(
    e_artifact: dict[str, Any],
    config: Mapping[str, Any],
    *,
    extractor_factory: Callable[[], Any],
    image_reader: Any,
    extraction_info: Mapping[str, Any],
    vocabulary: Mapping[str, Mapping[str, list[str]]],
) -> dict[str, Any]:
    """Extract every E ROI exactly once and return a contract-valid J."""

    case_id = _validate_e(e_artifact)
    producer = _producer(config, "native")
    payload = deepcopy(e_artifact["payload"])
    case = payload["case_list"][0]
    adapter_info = case.get("source", {}).get("person_d_input_adapter", {})
    imputed_indices = {
        int(value)
        for value in adapter_info.get("imputed_mpp_global_indices", [])
        if isinstance(value, int) and not isinstance(value, bool)
    }
    case_mpp_imputed = adapter_info.get("mpp_imputed") is True
    extractor = None
    for block in case["tissue_blocks"]:
        for stain in block["stains"]:
            for roi in stain["roi_list"]:
                if extractor is None:
                    extractor = extractor_factory()
                read_result = image_reader.read(stain, roi)
                image = getattr(read_result, "image", read_result)
                current_mpp = getattr(
                    read_result, "current_mpp", roi["main_info"]["mpp"]
                )
                try:
                    parameters = inspect.signature(extractor.extract).parameters
                    if "current_mpp" in parameters or any(
                        parameter.kind == inspect.Parameter.VAR_KEYWORD
                        for parameter in parameters.values()
                    ):
                        result = extractor.extract(
                            image, current_mpp=current_mpp
                        )
                    else:
                        result = extractor.extract(image)
                finally:
                    if hasattr(image, "close"):
                        image.close()
                serialized = _serialized_result(result)
                adapter_imputed = case_mpp_imputed or roi.get("global_idx") in imputed_indices
                if adapter_imputed:
                    serialized["inference"]["mpp_imputed"] = True
                serialized["inference"]["mpp_source"] = (
                    "fallback_1.0" if serialized["inference"].get("mpp_imputed") else "input"
                )
                roi["visualAttrs"] = serialized["values"]
                roi["visualAttrs_info"] = {
                    "status": "extracted",
                    "backend": extraction_info.get("backend", NATIVE_BACKEND),
                    "producer": producer,
                    "implemented": True,
                    "models": serialized["models"],
                    "inference": serialized["inference"],
                }
            stain["roi_num"] = len(stain["roi_list"])
    extraction_entry = {
        **deepcopy(dict(extraction_info)),
        "vocabulary": deepcopy(dict(vocabulary)),
        "models_loaded": extractor is not None,
    }
    payload["reference_versions"] = _reference_versions(
        e_artifact, extraction_entry
    )
    return {
        "contract": "J.VisualAttributes",
        "schema_version": "2.0",
        "artifact_id": f"J-{case_id}",
        "case_id": case_id,
        "producer": producer,
        "payload": payload,
    }


def _native_dependencies(
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, list[str]]], Callable[[], Any]]:
    device = config.get("device")
    if not isinstance(device, str) or not device:
        raise ValueError("Person D native config requires a device")
    extraction = config.get("extraction")
    if not isinstance(extraction, Mapping):
        raise ValueError("Person D native config requires an extraction object")
    _, prompt_document = load_prompt_document(extraction)
    vocabulary = prompt_document["attributes"]
    return (
        extraction_provenance(extraction, device),
        vocabulary,
        lambda: load_extractor(extraction, device),
    )


def run_native_extraction(
    e_artifact: dict[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    from components.person_d.roi_reader import ROIImageReader

    provenance, vocabulary, factory = _native_dependencies(config)
    extraction_config = validate_extraction_config(config["extraction"])
    with ROIImageReader(target_mpp=float(extraction_config["target_mpp"])) as reader:
        return build_native_artifact(
            e_artifact,
            config,
            extractor_factory=factory,
            image_reader=reader,
            extraction_info=provenance,
            vocabulary=vocabulary,
        )


def main() -> None:
    args = cli_parser(
        "丁: extract CONCH sliding-window visual attributes from E into J"
    ).parse_args()
    inputs = load_inputs(args.input, ["E.ROIs"])
    config = load_config(args.config)
    if config.get("mode") == "native":
        artifact = run_native_extraction(inputs["E.ROIs"], config)
    else:
        artifact = build_example_artifact(inputs["E.ROIs"], config)
    write_artifact(artifact, args.output, "J.VisualAttributes")


if __name__ == "__main__":
    main()
