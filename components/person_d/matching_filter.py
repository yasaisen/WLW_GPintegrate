"""Person D J.VisualAttributes + G.VisualAttributeQueries -> H.MatchedROIs.

Legality is evaluated independently for every ROI/query pair with the
``positive_non_null_condition_hit`` policy (person_d >= 2.4.0):

* every predicted label of every attribute is looked up in the query criteria;
* a label whose condition is ``Must_True``, ``High_Possibly_True`` or
  ``Low_Possibly_True`` is a positive hit, ``Must_False`` is a Must_False hit,
  and ``Negligible``/``Not_Mentioned``/labels without a condition (for example
  ``Unable to confirm``) are neutral;
* a positive hit on a *null option* (an exclusion-type option such as
  ``Absent`` or ``Absent/Sparse``, listed in the person_d reference
  ``visual_attribute_null_options.json``) only excludes a finding, so it does
  not count as selecting evidence on its own;
* an ROI is selected when it has at least one positive hit on a non-null
  option.  Criteria whose DxResult is ``Normal(N)`` are exempt: for Normal
  tissue the absence of findings *is* the evidence, so any positive hit
  (null or not) selects the ROI;
* Must_False hits never veto a positive hit; an ROI without counted positive
  hits is rejected and the reason records why.

Criteria without any positive condition therefore reject every ROI.
``score`` is the counted-positive-hit share of the ROI's predicted labels on
criteria attributes; it is recorded for offline ranking only and does not
change the selection rule.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any, Mapping

from contracts.histologic_type import NORMAL, canonicalize_histologic_type
from contracts.metadata import dx_items, ensure_same_case, iter_rois, single_case
from contracts.paths import resolve_person_reference_path
from contracts.runtime import cli_parser, load_config, load_inputs, write_artifact


STAGE = "visual_attributes_matching_filter"
VALID_CONDITIONS = frozenset(
    {
        "Must_True",
        "Must_False",
        "High_Possibly_True",
        "Low_Possibly_True",
        "Negligible",
        "Not_Mentioned",
    }
)


def _matching_config(config: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    producer = config.get("component_version")
    if not isinstance(producer, str) or not producer:
        raise ValueError("Person D matching requires component_version")
    matching = config.get("matching")
    if not isinstance(matching, Mapping) or matching.get("enable") is not True:
        raise ValueError("Person D matching requires matching.enable=true")
    return producer, dict(matching)


def _queries(payload: Mapping[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    result = [
        (record, query)
        for record in dx_items(dict(payload)).values()
        for query in record.get("visualAttrQueries", [])
    ]
    ids = [query["query_id"] for _, query in result]
    if len(ids) != len(set(ids)):
        raise ValueError("G contains duplicate query_id values")
    for record, query in result:
        if query["dx_pair_id"] != record["dx_pair_id"]:
            raise ValueError(
                f"G query {query['query_id']} has a mismatched dx_pair_id"
            )
        if query["criteria_status"] == "mapped" and query["diagnosticCriteria"] is None:
            raise ValueError(
                f"Mapped query {query['query_id']} has no diagnostic criteria"
            )
    return result


def _validate_criteria(
    criteria: Mapping[str, Any], candidate: Mapping[str, Any]
) -> None:
    for category, features in criteria["visualAttrs"].items():
        if category not in candidate:
            raise ValueError(f"G criteria uses unknown category: {category}")
        for feature, definition in features.items():
            if feature not in candidate[category]:
                raise ValueError(
                    f"G criteria uses unknown feature: {category}.{feature}"
                )
            options = set(candidate[category][feature]["options"])
            conditions = definition.get("conditions")
            if not isinstance(conditions, Mapping):
                raise ValueError(
                    f"G criteria is missing conditions: {category}.{feature}"
                )
            for value, state in conditions.items():
                if value not in options or state not in VALID_CONDITIONS:
                    raise ValueError(
                        f"G criteria uses unknown option or condition: "
                        f"{category}.{feature}={value}: {state}"
                    )


def _validate_j_vocabulary(
    j_artifact: Mapping[str, Any], candidate: Mapping[str, Any]
) -> None:
    extraction = (
        j_artifact["payload"]
        .get("reference_versions", {})
        .get("visual_attribute_extraction", {})
    )
    vocabulary = extraction.get("vocabulary")
    if not isinstance(vocabulary, Mapping):
        # A skipped example J intentionally has no extraction vocabulary.
        return
    if set(vocabulary) != set(candidate):
        raise ValueError("J extraction vocabulary categories differ from G")
    for category, features in vocabulary.items():
        if set(features) != set(candidate[category]):
            raise ValueError(
                f"J extraction vocabulary features differ from G in {category}"
            )
        for feature, options in features.items():
            if list(options) != candidate[category][feature]["options"]:
                raise ValueError(
                    f"J extraction options differ from G: {category}.{feature}"
                )


def _candidate_from_inputs(
    j_artifact: Mapping[str, Any],
    g_artifact: Mapping[str, Any],
    queries: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    supplied = g_artifact["payload"].get("candidateReference")
    if isinstance(supplied, Mapping) and isinstance(supplied.get("visualAttrs"), Mapping):
        return deepcopy(dict(supplied))

    vocabulary = (
        j_artifact["payload"]
        .get("reference_versions", {})
        .get("visual_attribute_extraction", {})
        .get("vocabulary")
    )
    visual_attrs: dict[str, dict[str, dict[str, Any]]] = {}
    if isinstance(vocabulary, Mapping):
        visual_attrs = {
            category: {
                feature: {"options": list(options)}
                for feature, options in features.items()
            }
            for category, features in vocabulary.items()
        }
    else:
        # Reduced CDE pipelines intentionally build G from fixed criteria and
        # omit candidateReference. Recover the same controlled option lists
        # directly from those canonical criteria.
        for _, query in queries:
            criteria = query.get("diagnosticCriteria")
            if query.get("criteria_status") != "mapped" or not isinstance(criteria, Mapping):
                continue
            for category, features in criteria["visualAttrs"].items():
                category_target = visual_attrs.setdefault(category, {})
                for feature, definition in features.items():
                    options = list(definition["options"])
                    previous = category_target.get(feature)
                    if previous is not None and previous["options"] != options:
                        raise ValueError(
                            f"G criteria disagree on options: {category}.{feature}"
                        )
                    category_target[feature] = {"options": options}
    return {"visualAttrs": visual_attrs}


POLICY = "positive_non_null_condition_hit"
NULL_EXEMPT_DX_RESULT = NORMAL
POSITIVE_CONDITIONS = frozenset(
    {"Must_True", "High_Possibly_True", "Low_Possibly_True"}
)
NullOptions = Mapping[str, Mapping[str, Any]]


def load_null_options(matching: Mapping[str, Any]) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    """Load and hash-check the null-option reference named by the matching config."""

    raw_path = matching.get("null_options_path")
    expected = matching.get("null_options_sha256")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("Person D matching requires matching.null_options_path")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("Person D matching requires matching.null_options_sha256")
    path = resolve_person_reference_path("person_d", raw_path)
    if not path.is_file():
        raise FileNotFoundError(f"Person D null options reference is missing: {path}")
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual.lower() != expected.lower():
        raise ValueError(
            f"Person D null options SHA-256 mismatch: expected {expected}, got {actual}"
        )
    document = json.loads(data)
    null_options: dict[str, dict[str, list[str]]] = {}
    for category, features in document["visualAttrs"].items():
        for feature, definition in features.items():
            nulls = list(definition.get("null_options", []))
            if not set(nulls) <= set(definition.get("normal", [])):
                raise ValueError(
                    f"null_options must be a subset of normal: {category}.{feature}"
                )
            null_options.setdefault(category, {})[feature] = nulls
    provenance = {
        "path": raw_path,
        "sha256": actual,
        "version": document.get("version"),
        "source": document.get("source"),
        "null_options": deepcopy(null_options),
    }
    return null_options, provenance


def _validate_null_options(
    null_options: NullOptions, candidate: Mapping[str, Any]
) -> None:
    for category, features in null_options.items():
        for feature, options in features.items():
            known = candidate.get(category, {}).get(feature)
            if known is None:
                # Reduced/example vocabularies may cover only some attributes;
                # null options of attributes outside the vocabulary never match.
                continue
            unknown = set(options) - set(known["options"])
            if unknown:
                raise ValueError(
                    f"null options use unknown options for {category}.{feature}: {sorted(unknown)}"
                )


def is_null_exempt(criteria: Mapping[str, Any]) -> bool:
    """Normal(N) criteria select on null options too (absence is the evidence)."""

    value = criteria.get("DxResult")
    if value is None:
        return False
    try:
        return canonicalize_histologic_type(value, context="criteria.DxResult") == NULL_EXEMPT_DX_RESULT
    except ValueError:
        return False


def evaluate_condition_hits(
    observed: Mapping[str, Any],
    criteria: Mapping[str, Any],
    null_options: NullOptions | None = None,
    *,
    null_exempt: bool | None = None,
) -> dict[str, Any]:
    """Count positive (null / non-null) / Must_False / neutral hits of one ROI.

    ``null_options=None`` treats no option as null, which reproduces the
    person_d 2.3.x ``any_positive_condition_hit`` rule (used by Exp-7).
    ``null_exempt=None`` derives the Normal(N) exemption from the criteria.
    """

    if null_exempt is None:
        null_exempt = is_null_exempt(criteria)
    null_options = null_options or {}
    positive_non_null: list[str] = []
    positive_null: list[str] = []
    must_false: list[str] = []
    observed_labels = 0
    for category, features in criteria["visualAttrs"].items():
        observed_features = observed.get(category, {})
        category_nulls = null_options.get(category, {})
        for feature, definition in features.items():
            raw_present = observed_features.get(feature, [])
            present = raw_present if isinstance(raw_present, list) else [raw_present]
            conditions = definition["conditions"]
            nulls = set(category_nulls.get(feature, ()))
            for option in dict.fromkeys(present):
                observed_labels += 1
                label = f"{category}.{feature}={option}"
                condition = conditions.get(option)
                if condition in POSITIVE_CONDITIONS:
                    if option in nulls:
                        positive_null.append(f"{label}:{condition}:null_option")
                    else:
                        positive_non_null.append(f"{label}:{condition}")
                elif condition == "Must_False":
                    must_false.append(f"{label}:Must_False")
    counted = positive_non_null + positive_null if null_exempt else positive_non_null
    selected = bool(counted)
    if selected:
        reason = (
            "normal_exempt_positive_hit"
            if null_exempt and not positive_non_null
            else "positive_non_null_hit"
        )
    elif positive_null:
        reason = "only_null_option_positive_hits"
    elif must_false:
        reason = "no_positive_hit_must_false_present"
    else:
        reason = "no_positive_or_must_false_hit"
    return {
        "selected": selected,
        "reason": reason,
        "null_exempt": bool(null_exempt),
        "n_positive_hits": len(positive_non_null) + len(positive_null),
        "n_positive_non_null_hits": len(positive_non_null),
        "n_positive_null_hits": len(positive_null),
        "n_must_false_hits": len(must_false),
        "n_observed_labels": observed_labels,
        "score": len(counted) / observed_labels if observed_labels else 0.0,
        "matched_attributes": sorted(positive_non_null + positive_null),
        "failed_attributes": sorted(must_false),
    }


def _base_event(
    *, producer: str, query: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "stage": STAGE,
        "owner": "person_D",
        "artifact_contract": "H.MatchedROIs",
        "action": "legality_evaluated",
        "status": "skipped",
        "selected": False,
        "reason": "no_visual_attribute_query",
        "producer": producer,
    }
    if query is not None:
        event.update(
            {
                "query_id": query["query_id"],
                "dx_pair_id": query["dx_pair_id"],
                "criteria_status": query["criteria_status"],
                "support_source": (
                    f"G.VisualAttributeQueries#{query['query_id']}"
                ),
            }
        )
    return event


def build_h_artifact(
    j_artifact: dict[str, Any],
    g_artifact: dict[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    producer, matching = _matching_config(config)
    null_options, null_provenance = load_null_options(matching)
    case_id = ensure_same_case(j_artifact, g_artifact)
    single_case(j_artifact)
    g_case = single_case(g_artifact)

    payload = deepcopy(j_artifact["payload"])
    queries = _queries(g_artifact["payload"])
    payload["candidateReference"] = _candidate_from_inputs(
        j_artifact, g_artifact, queries
    )
    payload["case_list"][0]["structured_report"] = deepcopy(
        g_case["structured_report"]
    )
    j_references = deepcopy(payload.get("reference_versions", {}))
    merged_references = deepcopy(
        g_artifact["payload"].get("reference_versions", {})
    )
    for key, value in j_references.items():
        if key not in merged_references or merged_references[key] == value:
            merged_references[key] = value
        else:
            merged_references[f"person_d_{key}"] = value
    payload["reference_versions"] = {
        **merged_references,
        "visual_attribute_query": {
            "artifact_id": g_artifact["artifact_id"],
            "producer": g_artifact["producer"],
            "reference_versions": deepcopy(
                g_artifact["payload"].get("reference_versions", {})
            ),
        },
        "visual_attributes_matching_filter": {
            "producer": producer,
            "scope": "roi_x_query",
            "policy": POLICY,
            "null_exempt_dx_result": NULL_EXEMPT_DX_RESULT,
            "null_options_reference": null_provenance,
            "score_definition": "counted positive hits / observed labels on criteria attributes; counted = non-null positive hits (all positive hits for Normal(N) criteria)",
        },
    }
    candidate = payload["candidateReference"]["visualAttrs"]
    _validate_j_vocabulary(j_artifact, candidate)
    _validate_null_options(null_options, candidate)
    for _, query in queries:
        if query["criteria_status"] == "mapped":
            _validate_criteria(query["diagnosticCriteria"], candidate)

    roi_entries = list(iter_rois(payload))
    if not queries:
        for _, roi in roi_entries:
            roi["selection_history"].append(_base_event(producer=producer))
    for record, query in queries:
        references = set(record["referenceWSI"])
        for stain, roi in roi_entries:
            event = _base_event(producer=producer, query=query)
            extracted = roi.get("visualAttrs_info", {}).get("status") == "extracted"
            in_reference = not references or stain["stain_id"] in references
            if query["criteria_status"] == "unmapped":
                event["reason"] = "diagnostic_criteria_unmapped"
            elif not in_reference:
                event["reason"] = "outside_reference_wsi"
            elif not extracted:
                event["reason"] = "visual_attributes_not_extracted"
            else:
                hits = evaluate_condition_hits(
                    roi["visualAttrs"], query["diagnosticCriteria"], null_options
                )
                event.update(
                    {
                        "status": "selected" if hits["selected"] else "rejected",
                        "selected": hits["selected"],
                        "reason": hits["reason"],
                        "score": hits["score"],
                        "n_positive_hits": hits["n_positive_hits"],
                        "n_positive_non_null_hits": hits["n_positive_non_null_hits"],
                        "n_positive_null_hits": hits["n_positive_null_hits"],
                        "null_exempt": hits["null_exempt"],
                        "n_must_false_hits": hits["n_must_false_hits"],
                        "n_observed_labels": hits["n_observed_labels"],
                        "matched_attributes": hits["matched_attributes"],
                        "failed_attributes": hits["failed_attributes"],
                    }
                )
            roi["selection_history"].append(event)

    return {
        "contract": "H.MatchedROIs",
        "schema_version": "2.0",
        "artifact_id": f"H-{case_id}",
        "case_id": case_id,
        "producer": producer,
        "payload": payload,
    }


def main() -> None:
    args = cli_parser(
        "丁: select ROIs with a positive non-null G condition hit in J (Normal(N) exempt), per ROI"
    ).parse_args()
    inputs = load_inputs(args.input, ["J.VisualAttributes", "G.VisualAttributeQueries"])
    artifact = build_h_artifact(
        inputs["J.VisualAttributes"],
        inputs["G.VisualAttributeQueries"],
        load_config(args.config),
    )
    write_artifact(artifact, args.output, "H.MatchedROIs")


if __name__ == "__main__":
    main()
