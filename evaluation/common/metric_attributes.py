from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from .artifacts import iter_rois, load_artifact
from .constants import class_abbreviation
from .gt_loaders import BracsCase, flatten_visual_attrs, load_bracs, load_golden
from .io_utils import load_json, metric_record
from .label_mapping import EMPTY_LABEL_MAP, LabelMap
import numpy as np

from .statistics import finite_mean, prf


def _as_labels(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _is_abstention(labels: Iterable[str]) -> bool:
    values = {str(label) for label in labels}
    return not values or values.issubset({"N/A", "Unable to confirm"})


def _model_prediction(info: Mapping[str, Any], model: str, category: str, attribute: str) -> list[str]:
    node = info.get("models", {}).get(model, {}).get(category, {}).get(attribute, {})
    return _as_labels(node.get("prediction")) if isinstance(node, Mapping) else []


def _model_scores(info: Mapping[str, Any], model: str, category: str, attribute: str) -> dict[str, float]:
    node = info.get("models", {}).get(model, {}).get(category, {}).get(attribute, {})
    scores = node.get("scores", {}) if isinstance(node, Mapping) else {}
    return {str(key): float(value) for key, value in scores.items() if isinstance(value, (int, float)) and math.isfinite(float(value))}


def _score_uncertainty(scores: Mapping[str, float]) -> dict[str, Any]:
    """wlw_eval_v1.2: uncertainty of one field's option-score distribution (descriptive).

    Scores (all ranked options, including "Unable to confirm") are normalised to p_i = s_i / sum(s);
    normalised entropy = -sum p_i ln p_i / ln(n); margin = p_(1) - p_(2). Ineligible fields return
    None with a reason instead of a coerced value.
    """

    if not scores:
        return {"entropy": None, "margin": None, "null_reason": "missing_score_data"}
    values = [float(value) for value in scores.values()]
    if len(values) < 2:
        return {"entropy": None, "margin": None, "null_reason": "fewer_than_two_scored_options"}
    total = sum(values)
    if any(value < 0 for value in values) or total <= 0:
        return {"entropy": None, "margin": None, "null_reason": "negative_or_zero_score_mass"}
    probabilities = sorted((value / total for value in values), reverse=True)
    entropy = -sum(p * math.log(p) for p in probabilities if p > 0) / math.log(len(probabilities))
    return {"entropy": float(entropy), "margin": float(probabilities[0] - probabilities[1]), "null_reason": None}


def _prediction_index(artifact: Mapping[str, Any]) -> dict[tuple[str, int | str], Mapping[str, Any]]:
    result: dict[tuple[str, int | str], Mapping[str, Any]] = {}
    for stain, roi in iter_rois(artifact):
        filename = Path(str(stain.get("filename") or stain.get("filepath") or "")).name.casefold()
        result[(filename, roi.get("global_idx"))] = roi
    return result


def _attribute_categories(vocabulary: Mapping[str, Any]) -> dict[str, str]:
    return {
        str(attribute): str(category)
        for category, attributes in vocabulary.items()
        if isinstance(attributes, Mapping)
        for attribute in attributes
    }


def _reference_label_options(
    golden: list[dict[str, Any]], bracs: Mapping[str, BracsCase], label_map_document: Mapping[str, Any]
) -> dict[str, set[str]]:
    options: dict[str, set[str]] = defaultdict(set)
    for item in golden:
        for attribute, labels in item.get("attr_list", {}).items():
            options[str(attribute)].update(_as_labels(labels))
    for case in bracs.values():
        for roi in case.rois:
            for (_, attribute), labels in flatten_visual_attrs(roi.visual_attrs).items():
                options[attribute].update(labels)
    for key, aliases in label_map_document.get("attribute_aliases", {}).items():
        attribute = key.split(".", 1)[-1]
        for targets in aliases.values():
            options[attribute].update(str(target) for target in targets)
    for targets in label_map_document.get("global_aliases", {}).values():
        for attribute in options:
            options[attribute].update(str(target) for target in targets)
    return options


def _map_labels(
    labels: Iterable[str], *, category: str, attribute: str, label_map: LabelMap, options: Mapping[str, set[str]]
) -> tuple[set[str], list[str]]:
    mapped: set[str] = set()
    unreachable: list[str] = []
    allowed = sorted(options.get(attribute, set()) | set(labels))
    for label in labels:
        resolved = label_map.resolve(f"{category}.{attribute}", str(label), allowed)
        if resolved:
            mapped.update(resolved)
        else:
            unreachable.append(str(label))
    return mapped, unreachable


def evaluate_candidate_extraction(run_root: str | Path) -> dict[str, Any]:
    per_roi: list[dict[str, Any]] = []
    distributions: dict[str, Counter[str]] = defaultdict(Counter)
    agreements: dict[str, Counter[str]] = defaultdict(Counter)
    errors: list[dict[str, Any]] = []
    total = parsed = 0
    case_dirs = [path for path in (Path(run_root) / "cases").iterdir() if path.is_dir()]
    for case_dir in sorted(case_dirs):
        path = case_dir / "H_matches.json"
        if not path.is_file():
            errors.append({"case_id": case_dir.name, "status": "failed", "reason": "missing_h_matches"})
            continue
        try:
            artifact = load_artifact(path, "H.MatchedROIs")
        except Exception as exc:
            errors.append({"case_id": case_dir.name, "status": "invalid_artifact", "reason": str(exc)})
            continue
        for stain, roi in iter_rois(artifact):
            total += 1
            visual_attrs = roi.get("visualAttrs")
            info = roi.get("visualAttrs_info") if isinstance(roi.get("visualAttrs_info"), Mapping) else {}
            status = str(info.get("status") or "missing")
            parseable = isinstance(visual_attrs, Mapping) and bool(visual_attrs)
            parsed += parseable
            disagreement_count = agreement_count = 0
            label_count = 0
            if parseable:
                for (category, attribute), labels in flatten_visual_attrs(visual_attrs).items():
                    label_count += len(labels)
                    if not labels:
                        distributions[attribute]["<empty>"] += 1
                    for label in labels:
                        distributions[attribute][label] += 1
                    plip = set(_model_prediction(info, "PLIP", category, attribute))
                    conch = set(_model_prediction(info, "CONCH", category, attribute))
                    if plip or conch:
                        same = plip == conch
                        agreements[attribute]["agree" if same else "disagree"] += 1
                        agreement_count += same
                        disagreement_count += not same
            per_roi.append(
                {
                    "case_id": case_dir.name,
                    "wsi": stain.get("filename"),
                    "roi_id": roi.get("roi_id"),
                    "global_idx": roi.get("global_idx"),
                    "status": status,
                    "parseable_visual_attrs": parseable,
                    "output_label_count": label_count,
                    "model_attribute_agreements": agreement_count,
                    "model_attribute_disagreements": disagreement_count,
                    "mpp": roi.get("main_info", {}).get("mpp"),
                }
            )
    coverage = parsed / total if total else None
    return {
        "metrics": {
            "E.extraction_coverage": metric_record("E.extraction_coverage", coverage, aggregation="roi_micro", numerator=parsed, denominator=total, eligible_n=parsed, total_n=total, null_reason="no_candidate_rois"),
            "E.mean_output_label_count": metric_record("E.mean_output_label_count", finite_mean(row["output_label_count"] for row in per_roi), aggregation="roi_macro", unit="labels_per_roi", eligible_n=parsed, total_n=total),
        },
        "per_roi": per_roi,
        "details": {
            "predicted_label_distribution": {attribute: dict(counts) for attribute, counts in sorted(distributions.items())},
            "model_agreement": {attribute: dict(counts) for attribute, counts in sorted(agreements.items())},
        },
        "errors": errors,
    }


def _evaluate_image_attribute(
    *,
    dataset: str,
    image_id: str,
    case_id: str | None,
    case_class: str | None,
    strata: Mapping[str, Any],
    reference_attrs: Mapping[str, Any],
    prediction_roi: Mapping[str, Any] | None,
    categories: Mapping[str, str],
    label_map: LabelMap,
    options: Mapping[str, set[str]],
    consensus_available: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for attribute, raw_reference in reference_attrs.items():
        reference = set(_as_labels(raw_reference))
        reference_unverified = dataset == "bracs_pseudo" and reference == {"Unable to confirm"}
        category = categories.get(str(attribute))
        base = {
            "dataset": dataset,
            "image_id": image_id,
            "case_id": case_id,
            "case_class": case_class,
            "attribute": str(attribute),
            **strata,
        }
        if not reference:
            rows.append({**base, "status": "no_gt"})
            continue
        if prediction_roi is None:
            row = {
                **base,
                "status": "reference_unverified" if reference_unverified else "missing_prediction",
                "reference": sorted(reference),
                "prediction": [],
                "prediction_missing": True,
                "consensus_abstention": True if consensus_available else None,
                "consensus_top1_hit": None,
                "consensus_top1_null_reason": (
                    "missing_consensus_ranking" if consensus_available else "missing_consensus_prediction"
                ),
            }
            if reference_unverified:
                row.update(plip_abstention=True, conch_abstention=True)
            rows.append(row)
            continue
        visual_attrs = prediction_roi.get("visualAttrs", {})
        info = prediction_roi.get("visualAttrs_info", {})
        raw_prediction = (
            visual_attrs.get(category, {}).get(attribute, [])
            if category is not None and isinstance(visual_attrs, Mapping)
            else []
        )
        if reference_unverified and category is None:
            rows.append(
                {
                    **base,
                    "status": "reference_unverified",
                    "reference": sorted(reference),
                    "prediction": [],
                    "prediction_missing": False,
                    "consensus_abstention": True if consensus_available else None,
                    "plip_abstention": True,
                    "conch_abstention": True,
                    "consensus_top1_hit": None,
                    "consensus_top1_null_reason": (
                        "missing_consensus_ranking" if consensus_available else "missing_consensus_prediction"
                    ),
                    "reason": "unknown_attribute_category",
                }
            )
            continue
        if category is None:
            rows.append({**base, "status": "unsupported", "reference": sorted(reference), "prediction": [], "reason": "unknown_attribute_category"})
            continue
        prediction, unreachable_prediction = _map_labels(_as_labels(raw_prediction), category=category, attribute=str(attribute), label_map=label_map, options=options)
        if reference_unverified:
            model_nodes = info.get("models", {}) if isinstance(info, Mapping) else {}
            row = {
                **base,
                "status": "reference_unverified",
                "reference": sorted(reference),
                "prediction": sorted(prediction),
                "prediction_missing": False,
                "consensus_abstention": (
                    _is_abstention(_as_labels(raw_prediction)) if consensus_available else None
                ),
                "consensus_unable_to_confirm": "Unable to confirm" in _as_labels(raw_prediction),
                "consensus_top1_hit": None,
                "consensus_top1_null_reason": (
                    "missing_consensus_ranking" if consensus_available else "missing_consensus_prediction"
                ),
                "unreachable_prediction_labels": unreachable_prediction,
            }
            for model in ("PLIP", "CONCH"):
                model_available = isinstance(model_nodes, Mapping) and model in model_nodes
                model_labels = _model_prediction(info, model, category, str(attribute))
                row[f"{model.lower()}_abstention"] = (
                    _is_abstention(model_labels) if model_available else None
                )
                row[f"{model.lower()}_prediction"] = model_labels
            rows.append(row)
            continue
        unreachable_reference = [label for label in reference if label not in options.get(str(attribute), set())]
        intersection = reference & prediction
        precision = len(intersection) / len(prediction) if prediction else 0.0
        recall = len(intersection) / len(reference)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        final_output_any_hit = int(bool(intersection))
        row = {
            **base,
            "status": "evaluated",
            "reference": sorted(reference),
            "prediction": sorted(prediction),
            "final_output_any_hit": final_output_any_hit,
            "consensus_any_hit": final_output_any_hit if consensus_available else None,
            "consensus_top1_hit": None,
            "consensus_top1_null_reason": (
                "missing_consensus_ranking" if consensus_available else "missing_consensus_prediction"
            ),
            "set_exact": prediction == reference,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "consensus_abstention": (
                _is_abstention(_as_labels(raw_prediction)) if consensus_available else None
            ),
            "unable_to_confirm": any(label in {"N/A", "Unable to confirm"} for label in _as_labels(raw_prediction)),
            "unreachable_prediction_labels": unreachable_prediction,
            "unreachable_reference_labels": unreachable_reference,
        }
        model_nodes = info.get("models", {}) if isinstance(info, Mapping) else {}
        for model in ("PLIP", "CONCH"):
            model_available = isinstance(model_nodes, Mapping) and model in model_nodes
            scores = _model_scores(info, model, category, str(attribute))
            ranked = sorted(scores, key=lambda label: (-scores[label], label))
            row[f"{model.lower()}_ranked_option_count"] = len(ranked) if ranked else None
            for k in (1, 2, 3):
                mapped, _ = _map_labels(ranked[:k], category=category, attribute=str(attribute), label_map=label_map, options=options)
                hit = int(bool(mapped & reference)) if ranked else None
                row[f"{model.lower()}_hit_at_{k}"] = hit
                # Supplementary: hit@K is trivially 1 when K covers every ranked option (incl. Unable to confirm).
                row[f"{model.lower()}_hit_at_{k}_nontrivial"] = hit if ranked and len(ranked) > k else None
            raw_model_prediction = _model_prediction(info, model, category, str(attribute))
            model_prediction, _ = _map_labels(raw_model_prediction, category=category, attribute=str(attribute), label_map=label_map, options=options)
            row[f"{model.lower()}_prediction"] = sorted(model_prediction)
            row[f"{model.lower()}_abstention"] = (
                _is_abstention(raw_model_prediction) if model_available else None
            )
            row[f"{model.lower()}_available"] = model_available
            uncertainty = _score_uncertainty(scores)
            row[f"{model.lower()}_score_normalized_entropy"] = uncertainty["entropy"]
            row[f"{model.lower()}_score_margin_top1_top2"] = uncertainty["margin"]
            row[f"{model.lower()}_score_uncertainty_null_reason"] = uncertainty["null_reason"]
        row["plip_conch_agree"] = (
            row.get("plip_prediction") == row.get("conch_prediction")
            if row.get("plip_available") and row.get("conch_available")
            else None
        )
        rows.append(row)
    return rows


def evaluate_visual_attribute_extraction(
    *,
    golden_run_root: str | Path,
    bracs_run_root: str | Path,
    golden_reference_path: str | Path,
    bracs_reference_path: str | Path,
    label_map_path: str | Path | None = None,
) -> dict[str, Any]:
    golden = load_golden(golden_reference_path)
    bracs = load_bracs(bracs_reference_path)
    # The historical criteria alias map is deprecated (2026-12-10): no Golden/BRACS
    # reference or J label uses its aliases, so exact then case-folded matching is used.
    label_map_document = load_json(label_map_path) if label_map_path is not None else EMPTY_LABEL_MAP
    label_map = LabelMap.from_document(label_map_document)
    options = _reference_label_options(golden, bracs, label_map_document)

    vocabulary: Mapping[str, Any] = {}
    extraction_backend: str | None = None
    available_models: set[str] = set()
    first_prediction = next((Path(golden_run_root) / "cases").glob("*/J_attributes.json"), None)
    if first_prediction:
        artifact = load_artifact(first_prediction, "J.VisualAttributes")
        extraction_reference = (
            artifact.get("payload", {})
            .get("reference_versions", {})
            .get("visual_attribute_extraction", {})
        )
        vocabulary = extraction_reference.get("vocabulary", {})
        extraction_backend = str(extraction_reference.get("backend") or "") or None
        first_roi = next((roi for _, roi in iter_rois(artifact)), None)
        if isinstance(first_roi, Mapping):
            info = first_roi.get("visualAttrs_info", {})
            models = info.get("models", {}) if isinstance(info, Mapping) else {}
            if isinstance(models, Mapping):
                available_models = {str(model).upper() for model in models}
    consensus_available = {"PLIP", "CONCH"}.issubset(available_models)
    categories = _attribute_categories(vocabulary)

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for index, item in enumerate(golden):
        image_id = f"golden-{index:06d}"
        path = Path(golden_run_root) / "cases" / image_id / "J_attributes.json"
        prediction_roi = None
        if path.is_file():
            try:
                artifact = load_artifact(path, "J.VisualAttributes")
                prediction_roi = next((roi for _, roi in iter_rois(artifact)), None)
            except Exception as exc:
                errors.append({"dataset": "golden", "image_id": image_id, "status": "invalid_artifact", "reason": str(exc)})
        rows.extend(
            _evaluate_image_attribute(
                dataset="golden",
                image_id=image_id,
                case_id=None,
                case_class=class_abbreviation(item.get("diagnosis")),
                strata={"tag": item.get("tag"), "img_quality": item.get("img_quality")},
                reference_attrs=item.get("attr_list", {}),
                prediction_roi=prediction_roi,
                categories=categories,
                label_map=label_map,
                options=options,
                consensus_available=consensus_available,
            )
        )

    for case_id, case in sorted(bracs.items()):
        path = Path(bracs_run_root) / "cases" / case_id / "J_attributes.json"
        prediction_index: dict[tuple[str, int | str], Mapping[str, Any]] = {}
        if path.is_file():
            try:
                prediction_index = _prediction_index(load_artifact(path, "J.VisualAttributes"))
            except Exception as exc:
                errors.append({"dataset": "bracs", "case_id": case_id, "status": "invalid_artifact", "reason": str(exc)})
        for reference_roi in case.rois:
            prediction = prediction_index.get((reference_roi.wsi_key, reference_roi.global_idx))
            if prediction is None:
                # D-only runner preserves one WSI per BRACS case; global_idx is safe only inside case.
                candidates = [roi for (wsi, idx), roi in prediction_index.items() if idx == reference_roi.global_idx]
                prediction = candidates[0] if len(candidates) == 1 else None
            labels_by_attribute: dict[str, list[list[str]]] = defaultdict(list)
            for (_, attribute), labels in flatten_visual_attrs(reference_roi.visual_attrs).items():
                labels_by_attribute[attribute].append(labels)
            flat_reference = {
                attribute: sorted({label for labels in groups for label in labels})
                for attribute, groups in labels_by_attribute.items()
            }
            conflict_attributes = {
                attribute
                for attribute, groups in labels_by_attribute.items()
                if len({tuple(sorted(labels)) for labels in groups}) > 1
            }
            image_rows = _evaluate_image_attribute(
                    dataset="bracs_pseudo",
                    image_id=reference_roi.roi_id,
                    case_id=case_id,
                    case_class=case.case_class,
                    strata={"roi_class": reference_roi.roi_class},
                    reference_attrs=flat_reference,
                    prediction_roi=prediction,
                    categories=categories,
                    label_map=label_map,
                    options=options,
                    consensus_available=consensus_available,
                )
            for row in image_rows:
                row["pseudo_label_conflict"] = row.get("attribute") in conflict_attributes
            rows.extend(image_rows)

    evaluated = [row for row in rows if row.get("status") == "evaluated"]
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evaluated:
        by_dataset[row["dataset"]].append(row)
    metrics: dict[str, dict[str, Any]] = {}
    for dataset, code in (("golden", "D"), ("bracs_pseudo", "I")):
        subset = by_dataset.get(dataset, [])
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        consensus_eligible_n = sum(row.get("consensus_any_hit") is not None for row in subset)
        metrics[f"{code}.final_output_any_hit"] = metric_record(
            f"{code}.final_output_any_hit", finite_mean(row["final_output_any_hit"] for row in subset), aggregation="observed_image_attribute_macro", eligible_n=len(subset), total_n=len(dataset_rows), null_reason="no_evaluable_reference_labels"
        )
        metrics[f"{code}.consensus_any_hit"] = metric_record(
            f"{code}.consensus_any_hit", finite_mean(row.get("consensus_any_hit") for row in subset), aggregation="observed_image_attribute_macro", eligible_n=consensus_eligible_n, total_n=len(dataset_rows), null_reason=("missing_consensus_prediction" if not consensus_available else "no_evaluable_reference_labels")
        )
        metrics[f"{code}.consensus_top1_hit"] = metric_record(
            f"{code}.consensus_top1_hit", None, aggregation="unavailable_without_consensus_ranking", eligible_n=0, total_n=len(subset), null_reason=("missing_consensus_prediction" if not consensus_available else "missing_consensus_ranking")
        )
        metrics[f"{code}.set_f1_observed_field_macro"] = metric_record(
            f"{code}.set_f1_observed_field_macro", finite_mean(row["f1"] for row in subset), aggregation="observed_image_attribute_macro", eligible_n=len(subset), total_n=len(dataset_rows), null_reason="no_evaluable_reference_labels"
        )
        # Missing predictions (no J for an image/ROI) are pipeline failures: publish their count and
        # failure-inclusive variants that score them 0, so a partial run cannot look better.
        missing = [row for row in dataset_rows if row.get("status") == "missing_prediction"]
        metrics[f"{code}.missing_prediction_fields"] = metric_record(
            f"{code}.missing_prediction_fields", len(missing), aggregation="count", unit="count",
            numerator=len(missing), denominator=len(subset) + len(missing), eligible_n=len(subset) + len(missing), total_n=len(dataset_rows),
        )
        failure_inclusive_n = len(subset) + len(missing)
        for field, name in (("final_output_any_hit", "final_output_any_hit"), ("f1", "set_f1_observed_field_macro")):
            total = sum(float(row[field]) for row in subset)
            metric_name = f"{code}.{name}_missing_as_zero"
            metrics[metric_name] = metric_record(
                metric_name, total / failure_inclusive_n if failure_inclusive_n else None,
                aggregation="observed_image_attribute_macro_missing_prediction_scored_0",
                numerator=total, denominator=failure_inclusive_n, eligible_n=failure_inclusive_n, total_n=len(dataset_rows),
                null_reason="no_evaluable_reference_labels",
            )
        for model in ("plip", "conch"):
            for k in (1, 2, 3):
                key = f"{model}_hit_at_{k}"
                metrics[f"{code}.{key}"] = metric_record(
                    f"{code}.{key}", finite_mean(row.get(key) for row in subset), aggregation="observed_image_attribute_macro", eligible_n=sum(row.get(key) is not None for row in subset), total_n=len(subset), null_reason="missing_score_data"
                )
                supplementary = f"{key}_nontrivial"
                metrics[f"{code}.{supplementary}"] = metric_record(
                    f"{code}.{supplementary}", finite_mean(row.get(supplementary) for row in subset),
                    aggregation="observed_image_attribute_macro_excluding_fields_with_at_most_k_ranked_options",
                    eligible_n=sum(row.get(supplementary) is not None for row in subset), total_n=len(subset),
                    null_reason="missing_score_data_or_all_fields_trivial",
                )
        if dataset == "bracs_pseudo":
            unverified = [row for row in dataset_rows if row.get("status") == "reference_unverified"]
            metrics["I.reference_unverified_rate"] = metric_record(
                "I.reference_unverified_rate",
                len(unverified) / len(dataset_rows) if dataset_rows else None,
                aggregation="observed_image_attribute_micro",
                numerator=len(unverified),
                denominator=len(dataset_rows),
                eligible_n=len(unverified),
                total_n=len(dataset_rows),
                null_reason="no_bracs_pseudo_reference_fields",
            )
            for source in ("consensus", "plip", "conch"):
                field = f"{source}_abstention"
                source_eligible_n = sum(row.get(field) is not None for row in unverified)
                null_reason = (
                    "no_reference_unverified_fields"
                    if not unverified
                    else f"missing_{source}_prediction"
                )
                metrics[f"I.reference_unverified_{source}_abstention_rate"] = metric_record(
                    f"I.reference_unverified_{source}_abstention_rate",
                    finite_mean(row.get(field) for row in unverified),
                    aggregation="reference_unverified_field_macro",
                    eligible_n=source_eligible_n,
                    total_n=len(unverified),
                    null_reason=null_reason,
                )

    per_attribute: list[dict[str, Any]] = []
    for (dataset, attribute), subset in sorted(
        ((key, [row for row in evaluated if (row["dataset"], row["attribute"]) == key]) for key in {(row["dataset"], row["attribute"]) for row in evaluated}),
        key=lambda item: item[0],
    ):
        per_attribute.append(
            {
                "dataset": dataset,
                "attribute": attribute,
                "support": len(subset),
                "final_output_any_hit": finite_mean(row["final_output_any_hit"] for row in subset),
                "consensus_any_hit": finite_mean(row["consensus_any_hit"] for row in subset),
                "set_f1": finite_mean(row["f1"] for row in subset),
                "plip_conch_agreement": finite_mean(row["plip_conch_agree"] for row in subset),
            }
        )
    for dataset, code in (("golden", "D"), ("bracs_pseudo", "I")):
        attribute_rows = [row for row in per_attribute if row["dataset"] == dataset]
        metrics[f"{code}.set_f1_attribute_macro"] = metric_record(
            f"{code}.set_f1_attribute_macro",
            finite_mean(row.get("set_f1") for row in attribute_rows),
            aggregation="attribute_macro",
            eligible_n=sum(row.get("set_f1") is not None for row in attribute_rows),
            total_n=len(attribute_rows),
            null_reason="no_evaluable_attributes",
        )

    uncertainty_metrics, uncertainty_strata, uncertainty_details = _score_uncertainty_metrics(by_dataset)
    metrics.update(uncertainty_metrics)

    per_case: list[dict[str, Any]] = []
    image_keys = sorted({(row["dataset"], row["image_id"]) for row in rows})
    for dataset, image_id in image_keys:
        subset = [row for row in rows if row["dataset"] == dataset and row["image_id"] == image_id]
        evaluated_subset = [row for row in subset if row.get("status") == "evaluated"]
        first = subset[0]
        per_case.append(
            {
                "dataset": dataset,
                "image_id": image_id,
                "case_id": first.get("case_id"),
                "case_class": first.get("case_class"),
                "observed_attribute_count": len(subset),
                "evaluated_attribute_count": len(evaluated_subset),
                "final_output_any_hit": finite_mean(row.get("final_output_any_hit") for row in evaluated_subset),
                "consensus_any_hit": finite_mean(row.get("consensus_any_hit") for row in evaluated_subset),
                "set_f1": finite_mean(row.get("f1") for row in evaluated_subset),
                "status": "evaluated" if evaluated_subset else Counter(row.get("status") for row in subset).most_common(1)[0][0],
            }
        )

    return {
        "summary": {
            "experiment_id": "Exp-6",
            "cohort": {"golden_images": len(golden), "bracs_cases": len(bracs), "bracs_annotated_rois": sum(len(case.rois) for case in bracs.values())},
            "metrics": metrics,
            "status_counts": dict(Counter(row.get("status") for row in rows)),
            "dataset_semantics": {"D": "Golden observed sparse attribute labels", "I": "BRACS pseudo-label agreement; not expert accuracy"},
        },
        "per_image_attribute": rows,
        "per_case": per_case,
        "per_attribute": per_attribute,
        "golden_strata": _strata_summary(evaluated, "golden", ("case_class", "tag", "img_quality")),
        "bracs_pseudo_agreement": _strata_summary(evaluated, "bracs_pseudo", ("case_class", "roi_class")),
        "score_uncertainty_strata": uncertainty_strata,
        "metric_details": {
            "annotation_sparsity": {
                "golden_observed_evaluable_fields": len(by_dataset.get("golden", [])),
                "bracs_pseudo_reference_fields_total": sum(
                    row.get("dataset") == "bracs_pseudo" for row in rows
                ),
                "bracs_pseudo_determinate_evaluable_fields": len(by_dataset.get("bracs_pseudo", [])),
                "bracs_pseudo_reference_unverified_fields": sum(
                    row.get("dataset") == "bracs_pseudo"
                    and row.get("status") == "reference_unverified"
                    for row in rows
                ),
            },
            "bracs_pseudo_label_conflict_fields": sum(
                bool(row.get("pseudo_label_conflict")) for row in rows if row.get("dataset") == "bracs_pseudo"
            ),
            "score_uncertainty": uncertainty_details,
            "label_map_version": label_map_document.get("version"),
            "model_availability": {
                "backend": extraction_backend,
                "available_models": sorted(available_models),
                "consensus_available": consensus_available,
            },
        },
        "errors": errors + [row for row in rows if row.get("status") not in {"evaluated", "no_gt", "reference_unverified"}],
    }


MARGIN_TERTILES = ("low", "mid", "high")


def _margin_tertile(margin: float, cuts: tuple[float, float]) -> str:
    if margin <= cuts[0]:
        return "low"
    if margin <= cuts[1]:
        return "mid"
    return "high"


def _score_uncertainty_metrics(
    by_dataset: Mapping[str, list[dict[str, Any]]]
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """wlw_eval_v1.2 descriptive score-uncertainty diagnostics per dataset and model.

    Means of normalised entropy and top1-top2 margin over evaluated fields with scores, plus
    hit@1 and final-output any-hit stratified by margin tertile. Tertile cut points are the 1/3 and
    2/3 quantiles (numpy linear interpolation) of the eligible fields' margins within each
    dataset x model; low = margin <= q1/3, mid = q1/3 < margin <= q2/3, high = margin > q2/3.
    """

    metrics: dict[str, dict[str, Any]] = {}
    strata: list[dict[str, Any]] = []
    details: dict[str, Any] = {
        "metric_version_added": "wlw_eval_v1.2",
        "definition": "p_i = s_i / sum(s) over all scored options (incl. Unable to confirm); normalized entropy = H(p)/ln(n); margin = p(1) - p(2)",
        "tertile_rule": "q1/3, q2/3 = numpy.quantile(linear) of eligible margins; low <= q1/3 < mid <= q2/3 < high",
        "descriptive_only": True,
        "cut_points": {},
        "ineligible_reason_counts": {},
    }
    for dataset, code in (("golden", "D"), ("bracs_pseudo", "I")):
        subset = list(by_dataset.get(dataset, []))
        for model in ("plip", "conch"):
            entropy_field = f"{model}_score_normalized_entropy"
            margin_field = f"{model}_score_margin_top1_top2"
            eligible = [row for row in subset if row.get(margin_field) is not None and row.get(entropy_field) is not None]
            details["ineligible_reason_counts"][f"{code}.{model}"] = dict(
                Counter(
                    str(row.get(f"{model}_score_uncertainty_null_reason"))
                    for row in subset
                    if row.get(margin_field) is None or row.get(entropy_field) is None
                )
            )
            for field, unit in ((entropy_field, "normalized_entropy"), (margin_field, "probability_margin")):
                name = f"{code}.{field}_mean"
                metrics[name] = metric_record(
                    name, finite_mean(row[field] for row in eligible), aggregation="evaluated_field_mean_descriptive",
                    unit=unit, eligible_n=len(eligible), total_n=len(subset), null_reason="missing_score_data",
                )
            margins = [float(row[margin_field]) for row in eligible]
            cuts = (
                (float(np.quantile(margins, 1 / 3)), float(np.quantile(margins, 2 / 3)))
                if margins
                else None
            )
            details["cut_points"][f"{code}.{model}"] = (
                {"q1_3": cuts[0], "q2_3": cuts[1], "eligible_fields": len(margins)} if cuts else None
            )
            groups: dict[str, list[dict[str, Any]]] = {tertile: [] for tertile in MARGIN_TERTILES}
            if cuts is not None:
                for row in eligible:
                    groups[_margin_tertile(float(row[margin_field]), cuts)].append(row)
            for tertile in MARGIN_TERTILES:
                rows = groups[tertile]
                outcome_values: dict[str, list[float]] = {}
                for outcome, name in (
                    (f"{model}_hit_at_1", f"{code}.{model}_hit_at_1_margin_tertile_{tertile}"),
                    ("final_output_any_hit", f"{code}.final_output_any_hit_{model}_margin_tertile_{tertile}"),
                ):
                    values = [float(row[outcome]) for row in rows if row.get(outcome) is not None]
                    outcome_values[outcome] = values
                    metrics[name] = metric_record(
                        name, sum(values) / len(values) if values else None,
                        aggregation="evaluated_field_mean_by_margin_tertile_descriptive",
                        numerator=sum(values), denominator=len(values), eligible_n=len(values), total_n=len(subset),
                        null_reason="missing_score_data" if cuts is None else "empty_margin_tertile",
                    )
                tertile_margins = [float(row[margin_field]) for row in rows]
                strata.append(
                    {
                        "dataset": dataset,
                        "metric_code": code,
                        "model": model,
                        "margin_tertile": tertile,
                        "cut_q1_3": cuts[0] if cuts else None,
                        "cut_q2_3": cuts[1] if cuts else None,
                        "n_fields": len(rows),
                        "margin_min": min(tertile_margins) if tertile_margins else None,
                        "margin_max": max(tertile_margins) if tertile_margins else None,
                        "mean_margin": finite_mean(tertile_margins),
                        "mean_normalized_entropy": finite_mean(row[entropy_field] for row in rows),
                        "hit_at_1": finite_mean(outcome_values[f"{model}_hit_at_1"]),
                        "hit_at_1_n": len(outcome_values[f"{model}_hit_at_1"]),
                        "final_output_any_hit": finite_mean(outcome_values["final_output_any_hit"]),
                        "final_output_any_hit_n": len(outcome_values["final_output_any_hit"]),
                    }
                )
    return metrics, strata, details


def _strata_summary(rows: list[dict[str, Any]], dataset: str, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for key in keys:
        values = sorted({str(row.get(key)) for row in rows if row.get("dataset") == dataset})
        for value in values:
            subset = [row for row in rows if row.get("dataset") == dataset and str(row.get(key)) == value]
            result.append(
                {
                    "stratum": key,
                    "value": value,
                    "support": len(subset),
                    "final_output_any_hit": finite_mean(row["final_output_any_hit"] for row in subset),
                    "consensus_any_hit": finite_mean(row["consensus_any_hit"] for row in subset),
                    "set_f1": finite_mean(row["f1"] for row in subset),
                }
            )
    return result

