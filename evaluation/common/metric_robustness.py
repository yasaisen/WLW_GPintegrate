"""Exp-8: Person D extraction reproducibility (repeat runs) and golden MPP robustness."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping

from .artifacts import iter_rois, load_artifact
from .io_utils import metric_record
from .metric_attributes import evaluate_visual_attribute_extraction
from .statistics import bootstrap_mean, finite_mean, paired_bootstrap, percentiles

D_METRICS = (
    "D.conch_hit_at_1",
    "D.conch_hit_at_2",
    "D.conch_hit_at_3",
    "D.final_output_any_hit",
    "D.set_f1_observed_field_macro",
    "D.set_f1_attribute_macro",
)
IMAGE_FIELDS = ("conch_hit_at_1", "conch_hit_at_3", "final_output_any_hit", "f1")
# wlw_eval_v1.2: descriptive score-uncertainty means shared with Exp-6 (copied per MPP variant).
D_UNCERTAINTY_METRICS = (
    "D.conch_score_normalized_entropy_mean",
    "D.conch_score_margin_top1_top2_mean",
)


def _model_block(roi: Mapping[str, Any]) -> Mapping[str, Any]:
    models = roi.get("visualAttrs_info", {}).get("models", {})
    if isinstance(models, Mapping) and models:
        return models.get("CONCH") or next(iter(models.values()))
    return {}


def _roi_records(run_root: Path) -> dict[tuple[str, str], Mapping[str, Any]]:
    """(case_id, roi_id) -> ROI for every J in <run_root>/cases."""

    result: dict[tuple[str, str], Mapping[str, Any]] = {}
    for path in sorted((run_root / "cases").glob("*/J_attributes.json")):
        artifact = load_artifact(path, "J.VisualAttributes")
        for _, roi in iter_rois(artifact):
            result[(path.parent.name, str(roi.get("roi_id")))] = roi
    return result


def _namespaces(root: Path) -> dict[str, Path]:
    if (root / "cases").is_dir():
        return {root.name: root}
    return {path.name: path for path in sorted(root.iterdir()) if (path / "cases").is_dir()}


def compare_extraction_runs(left: Path, right: Path) -> dict[str, Any]:
    """Field-level agreement of two J run roots that should be identical."""

    left_rois, right_rois = _roi_records(left), _roi_records(right)
    common = sorted(set(left_rois) & set(right_rois))
    fields = label_equal = top1_equal = 0
    max_abs = 0.0
    abs_diffs: list[float] = []
    differing: list[dict[str, Any]] = []
    for key in common:
        left_model, right_model = _model_block(left_rois[key]), _model_block(right_rois[key])
        for category, features in left_model.items():
            if not isinstance(features, Mapping):
                continue
            for attribute, left_item in features.items():
                right_item = right_model.get(category, {}).get(attribute)
                if not isinstance(left_item, Mapping) or not isinstance(right_item, Mapping):
                    continue
                fields += 1
                left_labels = sorted(left_item.get("prediction") or [])
                right_labels = sorted(right_item.get("prediction") or [])
                left_scores = left_item.get("scores") or {}
                right_scores = right_item.get("scores") or {}
                same_labels = left_labels == right_labels
                label_equal += same_labels
                left_top = max(left_scores, key=left_scores.get) if left_scores else None
                right_top = max(right_scores, key=right_scores.get) if right_scores else None
                top1_equal += left_top == right_top
                field_max = 0.0
                for option in set(left_scores) | set(right_scores):
                    a, b = left_scores.get(option), right_scores.get(option)
                    if a is None or b is None or not math.isfinite(float(a)) or not math.isfinite(float(b)):
                        field_max = math.inf
                        continue
                    field_max = max(field_max, abs(float(a) - float(b)))
                abs_diffs.append(field_max)
                max_abs = max(max_abs, field_max)
                if not same_labels and len(differing) < 200:
                    differing.append({"case_id": key[0], "roi_id": key[1], "attribute": attribute,
                                      "left": left_labels, "right": right_labels, "max_abs_score_diff": field_max})
    finite = [value for value in abs_diffs if math.isfinite(value)]
    return {
        "n_left_rois": len(left_rois),
        "n_right_rois": len(right_rois),
        "n_common_rois": len(common),
        "n_missing_in_right": len(set(left_rois) - set(right_rois)),
        "n_missing_in_left": len(set(right_rois) - set(left_rois)),
        "n_fields": fields,
        "label_set_agreement": label_equal / fields if fields else None,
        "top1_option_agreement": top1_equal / fields if fields else None,
        "max_abs_score_diff": max_abs if fields else None,
        "score_diff_distribution": percentiles(finite),
        "n_fields_with_nonfinite_or_missing_scores": len(abs_diffs) - len(finite),
        "differing_fields_sample": differing,
    }


def _image_means(rows: list[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """image_id -> field -> mean over that image's evaluated attributes."""

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("dataset") == "golden" and row.get("status") == "evaluated":
            grouped[str(row["image_id"])].append(row)
    result: dict[str, dict[str, float]] = {}
    for image_id, items in grouped.items():
        result[image_id] = {
            field: value
            for field in IMAGE_FIELDS
            if (value := finite_mean(item.get(field) for item in items)) is not None
        }
    return result


def evaluate_robustness(
    *,
    replicates: Mapping[str, str | Path],
    mpp_variants: Mapping[str, str | Path],
    baseline_variant: str | None,
    golden_reference: str | Path,
    bracs_reference: str | Path,
    bracs_run_root: str | Path,
    label_map: str | Path | None = None,
    bootstrap_repetitions: int = 5000,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    details: dict[str, Any] = {"replicate_pairs": [], "mpp_variant_agreement": []}
    per_case: list[dict[str, Any]] = []
    per_class: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    # 1) repeat-run reproducibility
    names = list(replicates)
    for left_name, right_name in combinations(names, 2):
        left_ns, right_ns = _namespaces(Path(replicates[left_name])), _namespaces(Path(replicates[right_name]))
        for namespace in sorted(set(left_ns) | set(right_ns)):
            if namespace not in left_ns or namespace not in right_ns:
                errors.append({"status": "missing_namespace", "pair": f"{left_name}|{right_name}", "namespace": namespace})
                continue
            result = compare_extraction_runs(left_ns[namespace], right_ns[namespace])
            row = {"left": left_name, "right": right_name, "namespace": namespace,
                   **{k: v for k, v in result.items() if k not in ("differing_fields_sample", "score_diff_distribution")}}
            per_case.append({"analysis": "replicate", **row})
            details["replicate_pairs"].append({"left": left_name, "right": right_name, "namespace": namespace, **result})
            tag = f"replicate.{left_name}_vs_{right_name}.{namespace}"
            metrics[f"{tag}.label_set_agreement"] = metric_record(
                f"{tag}.label_set_agreement", result["label_set_agreement"], aggregation="roi_attribute_micro",
                eligible_n=result["n_fields"], total_n=result["n_fields"], null_reason="no_common_fields")
            metrics[f"{tag}.max_abs_score_diff"] = metric_record(
                f"{tag}.max_abs_score_diff", result["max_abs_score_diff"], aggregation="max_over_roi_attribute_option",
                unit="score", eligible_n=result["n_fields"], total_n=result["n_fields"], null_reason="no_common_fields")
            metrics[f"{tag}.roi_coverage"] = metric_record(
                f"{tag}.roi_coverage", result["n_common_rois"] / max(result["n_left_rois"], result["n_right_rois"], 1),
                aggregation="roi_identity", numerator=result["n_common_rois"],
                denominator=max(result["n_left_rois"], result["n_right_rois"]), null_reason=None)

    # 2) golden MPP robustness
    image_means: dict[str, dict[str, dict[str, float]]] = {}
    for variant, root in mpp_variants.items():
        result = evaluate_visual_attribute_extraction(
            golden_run_root=root, bracs_run_root=bracs_run_root,
            golden_reference_path=golden_reference, bracs_reference_path=bracs_reference, label_map_path=label_map,
        )
        errors.extend({"mpp_variant": variant, **item} for item in result.get("errors", []) if item.get("dataset") == "golden")
        for name in (*D_METRICS, *D_UNCERTAINTY_METRICS):
            record = dict(result["summary"]["metrics"].get(name, {}))
            if record:
                record["metric_name"] = f"mpp.{variant}.{name}"
                metrics[f"mpp.{variant}.{name}"] = record
        image_means[variant] = _image_means(result["per_image_attribute"])
        golden_rows = [row for row in result["per_image_attribute"] if row.get("dataset") == "golden"]
        per_class.append({
            "analysis": "mpp_variant", "variant": variant, "golden_root": str(Path(root).resolve()),
            "n_rows": len(golden_rows), "n_evaluated": sum(row.get("status") == "evaluated" for row in golden_rows),
            **{name: result["summary"]["metrics"].get(name, {}).get("value") for name in D_METRICS},
        })

    if baseline_variant is not None:
        if baseline_variant not in mpp_variants:
            raise ValueError(f"--baseline-variant {baseline_variant!r} is not one of the --mpp-variant names")
        base = image_means[baseline_variant]
        base_rois = _roi_records(Path(mpp_variants[baseline_variant]))
        for variant in mpp_variants:
            if variant == baseline_variant:
                continue
            other = image_means[variant]
            for field in IMAGE_FIELDS:
                result = paired_bootstrap(
                    {image: values.get(field) for image, values in other.items()},
                    {image: values.get(field) for image, values in base.items()},
                    repetitions=bootstrap_repetitions,
                )
                ci = result.get("ci_95") or [None, None]
                name = f"mpp.{variant}_minus_{baseline_variant}.{field}_image_macro"
                metrics[name] = metric_record(
                    name, result.get("delta"), aggregation="paired_image_macro_difference", unit="difference",
                    eligible_n=result.get("paired_n"), total_n=len(base), null_reason=result.get("null_reason"),
                    ci_low=ci[0], ci_high=ci[1])
            agreement = compare_extraction_runs(Path(mpp_variants[baseline_variant]), Path(mpp_variants[variant]))
            details["mpp_variant_agreement"].append({"baseline": baseline_variant, "variant": variant, **agreement})
            name = f"mpp.{variant}_vs_{baseline_variant}.label_set_agreement"
            metrics[name] = metric_record(name, agreement["label_set_agreement"], aggregation="roi_attribute_micro",
                                          eligible_n=agreement["n_fields"], total_n=agreement["n_fields"],
                                          null_reason="no_common_fields")
            per_case.append({"analysis": "mpp_agreement", "left": baseline_variant, "right": variant,
                             "n_common_rois": agreement["n_common_rois"], "n_fields": agreement["n_fields"],
                             "label_set_agreement": agreement["label_set_agreement"],
                             "top1_option_agreement": agreement["top1_option_agreement"]})
        del base_rois

    return {
        "summary": {
            "experiment_id": "Exp-8",
            "cohort": {"expected_case_count": None, "observed_case_count": None},
            "metrics": metrics,
            "status_counts": {"replicate_pairs": len(details["replicate_pairs"]), "mpp_variants": len(mpp_variants)},
        },
        "per_case": per_case,
        "per_class": per_class,
        "metric_details": details,
        "errors": errors,
    }


__all__ = ["evaluate_robustness", "compare_extraction_runs", "bootstrap_mean"]
