"""Person D visual attribute matching filter.

An ROI is forwarded when either PLIP or CONCH predicts a label that maps to
``Must_True``, ``High_Possibly_True``, or ``Low_Possibly_True``.  Predictions
mapped to ``Must_False``, ``Negligible``, or ``Not_Mentioned`` do not forward
the ROI and do not veto a separate forwarding hit.  Model agreement, Must
gates, and the historical score remain auditable but do not block forwarding.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping

from components.person_d.assets import check_digest, required_digest
from components.person_d.geometry import roi_geometry
from components.person_d.mapping import LabelMap, load_acceptance
from contracts.metadata import ensure_same_case, single_case
from contracts.paths import resolve_person_reference_path, sibling_logical_path
from contracts.runtime import cli_parser, load_config, load_inputs, write_artifact


STAGE = "visual_attributes_matching_filter"
CONDITIONS = (
    "Must_True",
    "Must_False",
    "High_Possibly_True",
    "Low_Possibly_True",
    "Negligible",
    "Not_Mentioned",
)
SCORED_CONDITIONS = frozenset(
    {"Must_True", "Must_False", "High_Possibly_True", "Low_Possibly_True"}
)
PASSING_CONDITIONS = frozenset(
    {"Must_True", "High_Possibly_True", "Low_Possibly_True"}
)
NON_PASSING_CONDITIONS = frozenset(
    {"Must_False", "Negligible", "Not_Mentioned"}
)
SELECTION_POLICY = "condition_allowlist"
FORWARDED_CONDITIONS = (
    "Must_True",
    "High_Possibly_True",
    "Low_Possibly_True",
)


@dataclass(frozen=True)
class MatchingSettings:
    condition_weights: dict[str, float]
    min_evaluated_attributes: int

    @classmethod
    def from_config(cls, raw: Mapping[str, Any]) -> "MatchingSettings":
        obsolete = {
            "selection_policy",
            "score_threshold",
            "unverified_must_true",
        } & set(raw)
        if obsolete:
            raise ValueError(
                "Person D matching no longer accepts historical policy settings: "
                f"{sorted(obsolete)}"
            )
        try:
            weights = {str(key): float(value) for key, value in raw["condition_weights"].items()}
            settings = cls(
                condition_weights=weights,
                min_evaluated_attributes=int(raw["min_evaluated_attributes"]),
            )
        except KeyError as exc:
            raise ValueError(f"Person D matching config is missing {exc.args[0]!r}") from exc
        if set(weights) != SCORED_CONDITIONS:
            raise ValueError(
                "condition_weights must define exactly "
                f"{sorted(SCORED_CONDITIONS)}"
            )
        if any(not -1.0 <= value <= 1.0 for value in weights.values()):
            raise ValueError("condition_weights must stay within [-1, 1]")
        if settings.min_evaluated_attributes < 1:
            raise ValueError("min_evaluated_attributes must be at least 1")
        return settings


def evaluate_attribute(
    labels: list[str],
    attr_spec: Mapping[str, Any],
    attribute_key: str,
    label_map: LabelMap,
) -> dict[str, Any]:
    result: dict[str, Any] = {"labels": list(labels)}
    if not labels:
        result["status"] = "models_disagree"
        return result

    options: list[str] = []
    conditions: list[str] = []
    unmapped: list[str] = []
    ambiguous: list[str] = []
    for label in labels:
        mapped = label_map.resolve(attribute_key, label, list(attr_spec["options"]))
        if not mapped:
            unmapped.append(label)
            continue
        label_conditions = {
            attr_spec["conditions"].get(option, "Not_Mentioned") for option in mapped
        }
        if len(label_conditions) > 1:
            ambiguous.append(label)
            continue
        options.extend(mapped)
        conditions.append(label_conditions.pop())

    result.update(options=options, conditions=conditions)
    if unmapped:
        result["unmapped_labels"] = unmapped
    if ambiguous:
        result["ambiguous_labels"] = ambiguous
    if not conditions:
        result["status"] = "ambiguous_label" if ambiguous else "unmapped_label"
    elif not SCORED_CONDITIONS & set(conditions):
        result["status"] = "uninformative"
    else:
        result["status"] = "evaluated"
    return result


def _prediction_labels(info: Any) -> list[str]:
    """Normalize one model's serialized prediction to a label list."""

    if not isinstance(info, Mapping):
        return []
    prediction = info.get("prediction")
    if prediction is None:
        return []
    if isinstance(prediction, list):
        return [str(label) for label in prediction if label is not None]
    return [str(prediction)]


def _mean_condition_score(
    evaluated: Mapping[str, Mapping[str, Any]], settings: MatchingSettings
) -> float:
    attribute_scores = []
    for result in evaluated.values():
        weights = [
            settings.condition_weights[condition]
            for condition in result["conditions"]
            if condition in settings.condition_weights
        ]
        attribute_scores.append(sum(weights) / len(weights))
    return round(sum(attribute_scores) / len(attribute_scores), 6) if attribute_scores else 0.0


def match_query(
    extracted: Mapping[str, Mapping[str, list[str]]],
    criteria: Mapping[str, Any],
    label_map: LabelMap,
    settings: MatchingSettings,
    vocabulary: Mapping[str, Mapping[str, list[str]]],
    model_predictions: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Match one ROI's consistent labels against one diagnosticCriteria.

    ``vocabulary`` is the extraction vocabulary (category -> attribute -> labels); it decides
    which criteria options the backend can reach at all.
    """

    if criteria["version"] != label_map.criteria_version:
        raise ValueError(
            f"diagnosticCriteria version {criteria['version']!r} does not match "
            f"label map criteria_version {label_map.criteria_version!r}"
        )

    attributes: dict[str, dict[str, Any]] = {}
    attribute_specs: dict[str, Mapping[str, Any]] = {}
    for category, category_spec in criteria["visualAttrs"].items():
        for attribute, attr_spec in category_spec.items():
            key = f"{category}.{attribute}"
            attribute_specs[key] = attr_spec
            labels = extracted.get(category, {}).get(attribute)
            if labels is None:
                result: dict[str, Any] = {"status": "not_extracted"}
            else:
                result = evaluate_attribute(labels, attr_spec, key, label_map)
            result["requires_must_true"] = "Must_True" in attr_spec["conditions"].values()
            options = list(attr_spec["options"])
            reachable = {
                option
                for label in vocabulary.get(category, {}).get(attribute, [])
                for option in label_map.resolve(key, label, options)
            }
            unreachable_must = {
                condition: [
                    option
                    for option in options
                    if attr_spec["conditions"].get(option) == condition and option not in reachable
                ]
                for condition in ("Must_True", "Must_False")
            }
            unreachable_must = {condition: found for condition, found in unreachable_must.items() if found}
            if unreachable_must:
                result["unreachable_must"] = unreachable_must
            attributes[key] = result

    model_attributes: dict[str, dict[str, dict[str, Any]]] = {}
    if model_predictions:
        for model_name, prediction in model_predictions.items():
            per_model: dict[str, dict[str, Any]] = {}
            for category, category_spec in criteria["visualAttrs"].items():
                for attribute, attr_spec in category_spec.items():
                    key = f"{category}.{attribute}"
                    info = prediction.get(category, {}).get(attribute)
                    labels = _prediction_labels(info)
                    if labels:
                        per_model[key] = evaluate_attribute(
                            labels, attr_spec, key, label_map
                        )
                    else:
                        per_model[key] = {"labels": [], "status": "no_prediction"}
            model_attributes[str(model_name)] = per_model

    evaluated = {key: result for key, result in attributes.items() if result["status"] == "evaluated"}
    must_false_failed = sorted(
        key for key, result in evaluated.items() if "Must_False" in result["conditions"]
    )
    # A miss only counts when every Must_True option of the attribute could have been predicted.
    must_true_failed = sorted(
        key
        for key, result in evaluated.items()
        if result["requires_must_true"]
        and "Must_True" not in result["conditions"]
        and "Must_True" not in result.get("unreachable_must", {})
    )
    must_true_unverified = sorted(
        key
        for key, result in attributes.items()
        if result["requires_must_true"] and key not in evaluated
    )
    must_unverifiable = sorted(key for key, result in attributes.items() if "unreachable_must" in result)

    score = _mean_condition_score(evaluated, settings)

    must_false_passed = not must_false_failed and not any(
        "Must_False" in attributes[key]["unreachable_must"] for key in must_unverifiable
    )
    must_true_passed = (
        not must_true_failed
        and not must_true_unverified
        and not any("Must_True" in attributes[key]["unreachable_must"] for key in must_unverifiable)
    )
    failed = sorted(
        set(must_false_failed)
        | set(must_true_failed)
    )
    matched = sorted(
        key
        for key, result in evaluated.items()
        if PASSING_CONDITIONS & set(result["conditions"])
    )

    forwarding_sources = model_attributes or {"CONSENSUS": attributes}
    forwarded_attributes = sorted(
        {
            key
            for per_model in forwarding_sources.values()
            for key, result in per_model.items()
            if PASSING_CONDITIONS & set(result.get("conditions", ()))
        }
    )
    condition_hits: dict[str, list[dict[str, Any]]] = {
        condition: [] for condition in CONDITIONS
    }
    model_scores: dict[str, float] = {}
    for model_name, per_model in forwarding_sources.items():
        model_evaluated = {
            key: result
            for key, result in per_model.items()
            if result["status"] == "evaluated"
        }
        model_scores[model_name] = _mean_condition_score(model_evaluated, settings)
        for key, result in per_model.items():
            spec = attribute_specs[key]
            for condition in CONDITIONS:
                if condition not in result.get("conditions", ()):
                    continue
                condition_hits[condition].append(
                    {
                        "model": model_name,
                        "attribute": key,
                        "labels": list(result["labels"]),
                        "options": [
                            option
                            for option in result["options"]
                            if spec["conditions"].get(option, "Not_Mentioned") == condition
                        ],
                    }
                )

    if len(forwarded_attributes) < settings.min_evaluated_attributes:
        status, reason = "skipped", "insufficient_visual_evidence"
    else:
        status, reason = "selected", "informative_visual_attributes_forwarded"

    return {
        "status": status,
        "reason": reason,
        "score": score,
        "must_true_passed": must_true_passed,
        "must_false_passed": must_false_passed,
        "matched_attributes": matched,
        "failed_attributes": failed,
        "selection_policy": SELECTION_POLICY,
        "evaluated_count": len(forwarded_attributes),
        "forwarded_count": len(forwarded_attributes),
        "consensus_evaluated_count": len(evaluated),
        "consensus_score": score,
        "model_scores": model_scores,
        "forwarded_attributes": forwarded_attributes,
        "condition_hits": condition_hits,
        "model_attributes": model_attributes,
        "must_true_unverified": must_true_unverified,
        "must_unverifiable": must_unverifiable,
        "attributes": attributes,
    }


# ============================================================
# J.VisualAttributes + G.VisualAttributeQueries -> H.MatchedROIs
# ============================================================

def _reject_legacy_condition_provenance(payload: Mapping[str, Any]) -> None:
    references = payload.get("reference_versions", {})
    if not isinstance(references, Mapping):
        return
    learned = references.get("learnable_query_generation", {})
    legacy = "type_level_visual_attrs" in references or (
        isinstance(learned, Mapping) and "attribute_reference" in learned
    )
    if legacy:
        raise ValueError(
            "G provenance predates the condition-free inference template; "
            "regenerate G before running Person D"
        )
    condition_free = isinstance(
        references.get("visual_attribute_template"), Mapping
    )
    example_stub = isinstance(references.get("example_query_stub"), Mapping)
    if not condition_free and not example_stub:
        raise ValueError(
            "G provenance does not establish a condition-free inference "
            "template; regenerate G before running Person D"
        )


def _producer(config: Mapping[str, Any]) -> str:
    producer = config.get("component_version")
    if config.get("mode") not in {"native", "example"}:
        raise ValueError("Person D matching requires mode 'native' or 'example'")
    if not isinstance(producer, str) or not producer:
        raise ValueError("Person D matching requires component_version")
    return producer


def _load_label_map(
    matching_config: Mapping[str, Any],
) -> tuple[LabelMap, dict[str, Any]]:
    expected = required_digest(dict(matching_config), "label_map_sha256", "matching")
    path = resolve_person_reference_path(
        "person_d", matching_config["label_map_path"]
    )
    if not path.is_file():
        raise FileNotFoundError(f"Person D label map does not exist: {path}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    check_digest(digest, expected, "Person D label map")
    document = json.loads(raw.decode("utf-8"))
    return LabelMap.from_document(document), {
        "path": sibling_logical_path(path),
        "version": document.get("version"),
        "criteria_version": document["criteria_version"],
        "sha256": digest,
    }


def _matching_enabled(config: Mapping[str, Any]) -> bool:
    if config.get("mode") == "example":
        return False
    matching = config.get("matching")
    if not isinstance(matching, Mapping):
        raise ValueError("Person D native config requires matching settings")
    enabled = matching.get("enable", True)
    if type(enabled) is not bool:
        raise ValueError("Person D matching.enable must be a boolean")
    return enabled


def _event(producer: str, status: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {
        "stage": STAGE,
        "owner": "person_D",
        "artifact_contract": "H.MatchedROIs",
        "action": "legality_evaluated",
        "status": status,
        "selected": status == "selected",
        "reason": reason,
        "producer": producer,
        **extra,
    }


def _stain_ids(case: Mapping[str, Any]) -> list[str]:
    return [
        stain["stain_id"]
        for block in case["tissue_blocks"]
        for stain in block["stains"]
    ]


def _check_criteria(query: Mapping[str, Any], supported_version: str) -> None:
    criteria = query.get("diagnosticCriteria")
    if query["criteria_status"] != "mapped" or not criteria:
        return
    query_id = query["query_id"]
    if not isinstance(criteria.get("version"), str) or not criteria["version"]:
        raise ValueError(f"Query {query_id} diagnosticCriteria is missing 'version'")
    if criteria["version"] != supported_version:
        raise ValueError(
            f"Query {query_id} diagnosticCriteria version {criteria['version']!r} "
            f"is not supported; Person D supports {supported_version!r}"
        )
    visual_attrs = criteria.get("visualAttrs")
    if not isinstance(visual_attrs, dict):
        raise ValueError(
            f"Query {query_id} diagnosticCriteria is missing 'visualAttrs'"
        )
    for category, attributes in visual_attrs.items():
        for attribute, spec in attributes.items():
            if not isinstance(spec.get("options"), list) or not isinstance(
                spec.get("conditions"), dict
            ):
                raise ValueError(
                    f"Query {query_id} diagnosticCriteria {category}.{attribute} "
                    "needs 'options' and 'conditions'"
                )


def _check_linkage(
    j_case: Mapping[str, Any],
    g_case: Mapping[str, Any],
    supported_version: str,
) -> None:
    j_stains = _stain_ids(j_case)
    g_stains = _stain_ids(g_case)
    if set(j_stains) != set(g_stains):
        raise ValueError(
            f"J/G stain_id sets differ: J={sorted(j_stains)}, G={sorted(g_stains)}"
        )
    roi_ids = [
        roi["roi_id"]
        for block in j_case["tissue_blocks"]
        for stain in block["stains"]
        for roi in stain["roi_list"]
    ]
    if len(roi_ids) != len(set(roi_ids)):
        raise ValueError("J contains duplicate roi_id values")

    query_ids: list[str] = []
    for DxItem, record in g_case["structured_report"]["DxItems"].items():
        unknown = set(record["referenceWSI"]) - set(j_stains)
        if unknown:
            raise ValueError(
                f"{DxItem} referenceWSI names unknown stains: {sorted(unknown)}"
            )
        for query in record.get("visualAttrQueries", []):
            if query["dx_pair_id"] != record["dx_pair_id"]:
                raise ValueError(
                    f"Query {query['query_id']} dx_pair_id does not match {DxItem}"
                )
            query_ids.append(query["query_id"])
            _check_criteria(query, supported_version)
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("G contains duplicate query_id values")


def validate_inputs(
    j_artifact: dict[str, Any], g_artifact: dict[str, Any]
) -> str:
    _reject_legacy_condition_provenance(g_artifact["payload"])
    case_id = ensure_same_case(j_artifact, g_artifact)
    j_mode = j_artifact["payload"]["data_mode"]
    g_mode = g_artifact["payload"]["data_mode"]
    if j_mode != g_mode:
        raise ValueError(
            f"J/G data_mode values differ: J={j_mode!r}, G={g_mode!r}"
        )
    references = j_artifact["payload"].get("reference_versions", {})
    extraction_reference = references.get("visual_attribute_extraction")
    if not isinstance(extraction_reference, Mapping):
        raise ValueError("J does not establish visual attribute extraction provenance")
    if extraction_reference.get("implemented") is False:
        pass
    elif not isinstance(extraction_reference.get("vocabulary"), Mapping):
        raise ValueError("J extraction provenance does not contain its vocabulary")
    j_case = single_case(j_artifact)
    _check_linkage(
        j_case,
        single_case(g_artifact),
        load_acceptance()["criteria_version"],
    )
    for block in j_case["tissue_blocks"]:
        for stain in block["stains"]:
            for roi in stain["roi_list"]:
                roi_geometry(roi)
    return case_id


def _reference_versions(
    j_artifact: Mapping[str, Any],
    g_artifact: Mapping[str, Any],
    matching_entry: Mapping[str, Any],
) -> dict[str, Any]:
    references = deepcopy(g_artifact["payload"].get("reference_versions", {}))
    j_references = j_artifact["payload"]["reference_versions"]
    own_entries = {
        "roi_source": deepcopy(j_references["roi_source"]),
        "visual_attribute_source": {
            "artifact_id": j_artifact["artifact_id"],
            "producer": j_artifact["producer"],
            "schema_version": j_artifact["schema_version"],
        },
        "visual_attribute_extraction": deepcopy(
            j_references["visual_attribute_extraction"]
        ),
        "visual_matching_filter": deepcopy(dict(matching_entry)),
    }
    collisions = set(own_entries) & set(references)
    if collisions:
        raise ValueError(f"G reference_versions already defines {sorted(collisions)}")
    references.update(own_entries)
    return references


def build_artifact(
    j_artifact: dict[str, Any],
    g_artifact: dict[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Match serialized J predictions against G without loading vision models."""

    case_id = validate_inputs(j_artifact, g_artifact)
    producer = _producer(config)
    matching_enabled = _matching_enabled(config)
    matching_config = config.get("matching", {})
    settings = (
        MatchingSettings.from_config(matching_config)
        if matching_enabled
        else None
    )
    if matching_enabled:
        label_map, label_map_info = _load_label_map(matching_config)
    else:
        label_map, label_map_info = None, None

    case = deepcopy(single_case(j_artifact))
    g_case = single_case(g_artifact)
    case["structured_report"] = deepcopy(g_case["structured_report"])
    records = case["structured_report"]["DxItems"]
    extraction_vocabulary = j_artifact["payload"]["reference_versions"][
        "visual_attribute_extraction"
    ].get("vocabulary", {})

    for block in case["tissue_blocks"]:
        for stain in block["stains"]:
            for roi in stain["roi_list"]:
                events: list[dict[str, Any]] = []
                matching: dict[str, Any] = {}
                info = roi["visualAttrs_info"]
                if not records:
                    events.append(_event(producer, "skipped", "no_diagnostic_pair"))
                for record in records.values():
                    dx_pair_id = record["dx_pair_id"]
                    queries = record.get("visualAttrQueries", [])
                    is_reference = stain["stain_id"] in record["referenceWSI"]
                    if not queries:
                        reason = (
                            "no_visual_attr_query"
                            if is_reference
                            else "stain_not_in_reference_wsi"
                        )
                        events.append(
                            _event(
                                producer,
                                "skipped",
                                reason,
                                dx_pair_id=dx_pair_id,
                            )
                        )
                        continue
                    for query in queries:
                        linkage = {
                            "dx_pair_id": dx_pair_id,
                            "query_id": query["query_id"],
                            "criteria_status": query["criteria_status"],
                        }
                        if not is_reference:
                            events.append(
                                _event(
                                    producer,
                                    "skipped",
                                    "stain_not_in_reference_wsi",
                                    **linkage,
                                )
                            )
                            continue
                        if (
                            query["criteria_status"] != "mapped"
                            or not query["diagnosticCriteria"]
                        ):
                            events.append(
                                _event(
                                    producer,
                                    "skipped",
                                    "query_unmapped",
                                    **linkage,
                                )
                            )
                            continue
                        if info["status"] != "extracted":
                            events.append(
                                _event(
                                    producer,
                                    "skipped",
                                    info.get("reason", "visual_attributes_not_extracted"),
                                    **linkage,
                                )
                            )
                            continue
                        if not matching_enabled:
                            events.append(
                                _event(
                                    producer,
                                    "selected",
                                    "matching_disabled_passthrough",
                                    **linkage,
                                    backend=info["backend"],
                                )
                            )
                            continue
                        assert label_map is not None and settings is not None
                        result = match_query(
                            roi["visualAttrs"],
                            query["diagnosticCriteria"],
                            label_map,
                            settings,
                            extraction_vocabulary,
                            model_predictions=info["models"],
                        )
                        details: dict[str, Any] = {"backend": info["backend"]}
                        if result["status"] == "selected":
                            details.update(
                                matched_attributes=result["forwarded_attributes"],
                                failed_attributes=[],
                            )
                        events.append(
                            _event(
                                producer,
                                result["status"],
                                result["reason"],
                                **linkage,
                                **details,
                            )
                        )
                        matching[query["query_id"]] = {
                            key: result[key]
                            for key in (
                                "status",
                                "reason",
                                "selection_policy",
                                "evaluated_count",
                                "forwarded_count",
                                "consensus_evaluated_count",
                                "consensus_score",
                                "model_scores",
                                "forwarded_attributes",
                                "condition_hits",
                                "model_attributes",
                                "must_true_unverified",
                                "must_unverifiable",
                                "attributes",
                            )
                        }
                roi["visualAttrs_info"] = {
                    **deepcopy(info),
                    "matching_enabled": matching_enabled,
                    "matching": matching,
                }
                roi["selection_history"].extend(events)
            stain["roi_num"] = len(stain["roi_list"])

    if matching_enabled and settings is not None:
        matching_entry = {
            "enabled": True,
            "label_map": label_map_info,
            "condition_weights": dict(settings.condition_weights),
            "min_evaluated_attributes": settings.min_evaluated_attributes,
            "selection_policy": SELECTION_POLICY,
            "forwarded_conditions": list(FORWARDED_CONDITIONS),
            "non_forwarded_conditions": sorted(NON_PASSING_CONDITIONS),
            "model_disagreement_policy": "either_model_can_forward",
            "score_role": "audit_only",
        }
    elif config.get("mode") == "example":
        matching_entry = {
            "enabled": False,
            "behavior": "example_stub_no_evaluation",
        }
    else:
        matching_entry = {"enabled": False, "behavior": "passthrough"}

    payload: dict[str, Any] = {
        "data_mode": g_artifact["payload"]["data_mode"],
        "DxItem_list": list(g_artifact["payload"]["DxItem_list"]),
        "reference_versions": _reference_versions(
            j_artifact, g_artifact, matching_entry
        ),
        "case_list": [case],
    }
    if "candidateReference" in g_artifact["payload"]:
        payload["candidateReference"] = deepcopy(
            g_artifact["payload"]["candidateReference"]
        )
    prefix = "H-example" if config.get("mode") == "example" else "H"
    return {
        "contract": "H.MatchedROIs",
        "schema_version": "2.0",
        "artifact_id": f"{prefix}-{case_id}",
        "case_id": case_id,
        "producer": producer,
        "payload": payload,
    }


def main() -> None:
    args = cli_parser(
        "丁: match J visual attributes against G queries into H"
    ).parse_args()
    inputs = load_inputs(
        args.input, ["J.VisualAttributes", "G.VisualAttributeQueries"]
    )
    artifact = build_artifact(
        inputs["J.VisualAttributes"],
        inputs["G.VisualAttributeQueries"],
        load_config(args.config),
    )
    write_artifact(artifact, args.output, "H.MatchedROIs")


if __name__ == "__main__":
    main()
