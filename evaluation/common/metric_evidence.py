from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from shapely.geometry.base import BaseGeometry

from .artifacts import (
    clee_run_mode,
    case_directories,
    clee_score,
    dx_pair_id,
    identity_set_hash,
    is_selected,
    iter_rois,
    load_artifact,
    manifest_case_status,
    roi_index,
    selection_status,
    validate_clee_crosscheck,
)
from .constants import BOOTSTRAP_REPETITIONS, COVERAGE_THRESHOLDS, FIVE_CLASSES, HIT_THRESHOLDS, SEED, SEVEN_CLASSES, TOP_K
from .geometry import best_overlap, coverage, geometry_from_level0, geometry_from_roi, overlap_metrics, union_geometries
from .gt_loaders import BracsCase, ReferenceROI, load_bracs
from .io_utils import metric_record, read_csv, stable_hash
from .statistics import bootstrap_mean, finite_mean, monte_carlo_mean, paired_bootstrap, percentiles, safe_ratio


# wlw_eval_v1.2 supplementary metrics (additive; existing metrics are unchanged).
OVERLAP_MEASURES = ("iogt", "iop", "iou")
CANDIDATE_BUDGET_K: tuple[int | None, ...] = (1, 5, 10, 20, 50, None)  # None = all candidates
STAGE_METRIC_CODES = {"f": "F", "g": "G", "h": "H"}
STAGE_PIPELINE_MEANING = {
    "F": "E_rois candidates (pipeline stage E)",
    "G": "matching-retained ROIs in H_matches (pipeline stage H)",
    "H": "CLEE-selected ROIs in I_selected_rois (pipeline stage I)",
}


@dataclass(frozen=True)
class PredictionGeometry:
    roi_id: str
    wsi_key: str
    geometry: BaseGeometry
    area: float


@dataclass(frozen=True)
class ReferenceGeometry:
    reference: ReferenceROI
    geometry: BaseGeometry


class CoverageOracle:
    """Exact target coverage with a fast path for non-overlapping proposal intersections."""

    def __init__(self, predictions: Mapping[str, PredictionGeometry], targets: list[ReferenceGeometry]):
        self.targets = targets
        self.intersections: list[dict[str, BaseGeometry]] = []
        self.disjoint: list[bool] = []
        self.iogt: dict[str, list[float]] = defaultdict(list)
        for target_index, target in enumerate(targets):
            current: dict[str, BaseGeometry] = {}
            for roi_id, prediction in predictions.items():
                if prediction.wsi_key != target.reference.wsi_key or not prediction.geometry.intersects(target.geometry):
                    continue
                intersection = prediction.geometry.intersection(target.geometry)
                if not intersection.is_empty and intersection.area > 0:
                    current[roi_id] = intersection
            self.intersections.append(current)
            geometries = list(current.values())
            if geometries:
                merged = union_geometries(geometries)
                summed = sum(geometry.area for geometry in geometries)
                self.disjoint.append(merged is not None and abs(summed - merged.area) <= max(1e-6, merged.area * 1e-10))
            else:
                self.disjoint.append(True)
            for roi_id in predictions:
                while len(self.iogt[roi_id]) <= target_index:
                    self.iogt[roi_id].append(0.0)
                geometry = current.get(roi_id)
                if geometry is not None:
                    self.iogt[roi_id][target_index] = float(geometry.area / target.geometry.area)

    def coverage(self, ids: Iterable[str]) -> float:
        selected = set(ids)
        values: list[float] = []
        for target, intersections, disjoint in zip(self.targets, self.intersections, self.disjoint):
            geometries = [geometry for roi_id, geometry in intersections.items() if roi_id in selected]
            if not geometries:
                values.append(0.0)
            elif disjoint:
                values.append(float(sum(geometry.area for geometry in geometries) / target.geometry.area))
            else:
                merged = union_geometries(geometries)
                values.append(float(merged.area / target.geometry.area) if merged is not None else 0.0)
        return finite_mean(values) or 0.0

    def single_hit(self, ids: Iterable[str], threshold: float) -> int:
        return int(any(any(value >= threshold for value in self.iogt.get(roi_id, [])) for roi_id in ids))


def _wsi_key(stain: Mapping[str, Any]) -> str:
    return Path(str(stain.get("filename") or stain.get("filepath") or "")).name.casefold()


def _prediction_geometries(artifact: Mapping[str, Any]) -> tuple[dict[str, PredictionGeometry], list[dict[str, Any]]]:
    result: dict[str, PredictionGeometry] = {}
    errors: list[dict[str, Any]] = []
    for stain, roi in iter_rois(artifact):
        roi_id = str(roi.get("roi_id") or "")
        parsed = geometry_from_roi(roi)
        if parsed.geometry is None:
            errors.append({"roi_id": roi_id, "status": "invalid_geometry", "reason": parsed.error})
            continue
        if parsed.repaired or parsed.error:
            errors.append({"roi_id": roi_id, "status": "geometry_repaired_or_fallback", "geometry_source": parsed.source, "reason": parsed.error})
        result[roi_id] = PredictionGeometry(roi_id, _wsi_key(stain), parsed.geometry, float(parsed.geometry.area))
    return result, errors


def _reference_geometries(case: BracsCase) -> tuple[list[ReferenceGeometry], list[dict[str, Any]]]:
    result: list[ReferenceGeometry] = []
    errors: list[dict[str, Any]] = []
    for reference in case.rois:
        parsed = geometry_from_level0(reference.level0_info)
        if parsed.geometry is None:
            errors.append({"case_id": case.case_id, "reference_roi_id": reference.roi_id, "status": "invalid_gt_geometry", "reason": parsed.error})
            continue
        if parsed.repaired or parsed.error:
            errors.append({"case_id": case.case_id, "reference_roi_id": reference.roi_id, "status": "gt_geometry_repaired_or_fallback", "geometry_source": parsed.source, "reason": parsed.error})
        result.append(ReferenceGeometry(reference, parsed.geometry))
    return result, errors


def _unions(ids: Iterable[str], predictions: Mapping[str, PredictionGeometry]) -> dict[str, BaseGeometry]:
    grouped: dict[str, list[BaseGeometry]] = defaultdict(list)
    for roi_id in ids:
        prediction = predictions.get(roi_id)
        if prediction is not None:
            grouped[prediction.wsi_key].append(prediction.geometry)
    return {wsi: merged for wsi, geometries in grouped.items() if (merged := union_geometries(geometries)) is not None}


def _reference_measurements(
    references: list[ReferenceGeometry],
    stage_ids: Mapping[str, set[str]],
    predictions: Mapping[str, PredictionGeometry],
) -> list[dict[str, Any]]:
    stage_unions = {stage: _unions(ids, predictions) for stage, ids in stage_ids.items()}
    by_wsi = {
        stage: defaultdict(list)
        for stage in stage_ids
    }
    for stage, ids in stage_ids.items():
        for roi_id in ids:
            prediction = predictions.get(roi_id)
            if prediction is not None:
                by_wsi[stage][prediction.wsi_key].append(prediction.geometry)
    rows: list[dict[str, Any]] = []
    for item in references:
        row = {
            "reference_roi_id": item.reference.roi_id,
            "reference_class": item.reference.roi_class,
            "wsi_key": item.reference.wsi_key,
            "reference_area": float(item.geometry.area),
        }
        for stage in stage_ids:
            union = stage_unions[stage].get(item.reference.wsi_key)
            row[f"coverage_{stage.lower()}"] = coverage(union, item.geometry)
            best = best_overlap(by_wsi[stage].get(item.reference.wsi_key, []), item.geometry)
            row[f"best_iogt_{stage.lower()}"] = best["iogt"]
            row[f"best_iou_{stage.lower()}"] = best["iou"]
            row[f"best_iop_{stage.lower()}"] = best["iop"]
        rows.append(row)
    return rows


def _target_mean(rows: list[dict[str, Any]], case_class: str, field: str) -> float | None:
    return finite_mean(row.get(field) for row in rows if row["reference_class"] == case_class)


def _other_mean(rows: list[dict[str, Any]], case_class: str, field: str) -> float | None:
    return finite_mean(row.get(field) for row in rows if row["reference_class"] != case_class)


def _case_hit(rows: list[dict[str, Any]], case_class: str, stage: str, threshold: float, mode: str) -> int:
    field = f"best_iogt_{stage}" if mode == "single" else f"coverage_{stage}"
    return int(any(row[field] >= threshold for row in rows if row["reference_class"] == case_class))


def _case_hit_single_measure(rows: list[dict[str, Any]], case_class: str, stage: str, threshold: float, measure: str) -> int:
    """v1.2: single-ROI case hit with a chosen overlap measure (iogt / iop / iou).

    Same eligibility as ``_case_hit``: 1 if some single ROI of ``stage`` overlaps some target
    reference with ``measure >= threshold``; an empty stage set gives 0 (best overlap = 0).
    """

    field = f"best_{measure}_{stage}"
    return int(any(row[field] >= threshold for row in rows if row["reference_class"] == case_class))


def _budget_label(k: int | None) -> str:
    return "all" if k is None else str(k)


def _slide_dimension_estimates(level0_infos: Iterable[Mapping[str, Any]]) -> tuple[list[float], list[float]]:
    widths: list[float] = []
    heights: list[float] = []
    for info in level0_infos:
        xywh = info.get("xywh") if isinstance(info, Mapping) else None
        cxcywh = info.get("cxcywh") if isinstance(info, Mapping) else None
        if not (isinstance(xywh, (list, tuple)) and len(xywh) == 4 and isinstance(cxcywh, (list, tuple)) and len(cxcywh) == 4):
            continue
        try:
            width, height = float(xywh[2]), float(xywh[3])
            norm_width, norm_height = float(cxcywh[2]), float(cxcywh[3])
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(value) and value > 0 for value in (width, height, norm_width, norm_height)):
            widths.append(width / norm_width)
            heights.append(height / norm_height)
    return widths, heights


def _slide_dimensions(e_artifact: Mapping[str, Any], gt_case: BracsCase) -> dict[str, dict[str, Any]]:
    """v1.2: level-0 slide width/height per WSI, derived from ROI metadata (no WSI is opened).

    For every ROI with both ``level0_info.xywh`` (level-0 pixels) and ``level0_info.cxcywh``
    (normalised to the slide), W = w / w_norm and H = h / h_norm; the per-WSI estimate is the
    median over E candidates, falling back to the BRACS reference ROIs of the same WSI.
    ``relative_spread`` = (max - min) / median-based area of the per-ROI area estimates (QC).
    """

    sources: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: {"E_candidates": [], "bracs_reference_rois": []})
    for stain, roi in iter_rois(e_artifact):
        sources[_wsi_key(stain)]["E_candidates"].append(roi.get("level0_info", {}))
    for reference in gt_case.rois:
        sources[reference.wsi_key]["bracs_reference_rois"].append(reference.level0_info)
    result: dict[str, dict[str, Any]] = {}
    for wsi, by_source in sources.items():
        for source in ("E_candidates", "bracs_reference_rois"):
            widths, heights = _slide_dimension_estimates(by_source[source])
            if widths:
                width = float(np.median(widths))
                height = float(np.median(heights))
                areas = [w * h for w, h in zip(widths, heights)]
                result[wsi] = {
                    "width": width,
                    "height": height,
                    "area": width * height,
                    "method": f"median_level0_xywh_over_normalized_cxcywh:{source}",
                    "n_estimates": len(widths),
                    "relative_spread": float((max(areas) - min(areas)) / (width * height)) if width * height else None,
                }
                break
    return result


def _candidate_budget_diagnostics(
    f_ids: Iterable[str],
    predictions: Mapping[str, PredictionGeometry],
    oracle: CoverageOracle,
    slide_dimensions: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """v1.2 descriptive diagnostics: candidate extent and an area-ordered coverage-vs-budget curve.

    E has no ranking; candidates are ordered by level-0 area (descending, ties by roi_id) only to
    describe how much target coverage the largest k candidates carry.
    """

    ordered = sorted((roi_id for roi_id in f_ids if roi_id in predictions), key=lambda roi_id: (-predictions[roi_id].area, roi_id))
    wsis = {predictions[roi_id].wsi_key for roi_id in ordered} or set(slide_dimensions)
    dimensions_complete = bool(wsis) and all(wsi in slide_dimensions for wsi in wsis)
    slide_area = float(sum(slide_dimensions[wsi]["area"] for wsi in wsis)) if dimensions_complete else None

    def area_fraction(ids: list[str]) -> tuple[float | None, float]:
        union_area = float(sum(geometry.area for geometry in _unions(ids, predictions).values()))
        return (union_area / slide_area if slide_area else None), union_area

    fraction, union_area = area_fraction(ordered)
    methods = sorted({str(slide_dimensions[wsi]["method"]) for wsi in wsis if wsi in slide_dimensions})
    spreads = [slide_dimensions[wsi].get("relative_spread") for wsi in wsis if wsi in slide_dimensions]
    row: dict[str, Any] = {
        "f_candidate_union_area_level0": union_area,
        "f_slide_area_level0": slide_area,
        "f_candidate_area_fraction_of_slide": fraction,
        "f_slide_dimension_method": ";".join(methods) if methods else "unavailable",
        "f_slide_dimension_relative_spread": max((value for value in spreads if value is not None), default=None),
    }
    for k in CANDIDATE_BUDGET_K:
        label = _budget_label(k)
        kept = ordered if k is None else ordered[:k]
        row[f"f_area_ordered_top{label}_n"] = len(kept)
        row[f"f_area_ordered_top{label}_insufficient_candidates"] = k is not None and len(ordered) < k
        row[f"f_area_ordered_top{label}_target_coverage"] = oracle.coverage(kept)
        row[f"f_area_ordered_top{label}_area_fraction_of_slide"] = area_fraction(kept)[0]
    return row


def _coverage_for_ids(
    ids: Iterable[str], predictions: Mapping[str, PredictionGeometry], targets: list[ReferenceGeometry], oracle: CoverageOracle | None = None
) -> float:
    if oracle is not None:
        return oracle.coverage(ids)
    unions = _unions(ids, predictions)
    return finite_mean(coverage(unions.get(item.reference.wsi_key), item.geometry) for item in targets) or 0.0


def _single_hit_for_ids(
    ids: Iterable[str], predictions: Mapping[str, PredictionGeometry], targets: list[ReferenceGeometry], threshold: float, oracle: CoverageOracle | None = None
) -> int:
    if oracle is not None:
        return oracle.single_hit(ids, threshold)
    for roi_id in ids:
        prediction = predictions.get(roi_id)
        if prediction is None:
            continue
        for target in targets:
            if prediction.wsi_key == target.reference.wsi_key and overlap_metrics(prediction.geometry, target.geometry)["iogt"] >= threshold:
                return 1
    return 0


def _random_baseline(
    *,
    pool_ids: list[str],
    budget: int,
    predictions: Mapping[str, PredictionGeometry],
    targets: list[ReferenceGeometry],
    repetitions: int,
    seed: int,
    area_targets: list[float] | None = None,
    oracle: CoverageOracle | None = None,
) -> dict[str, Any]:
    usable = sorted({roi_id for roi_id in pool_ids if roi_id in predictions})
    budget = min(max(0, budget), len(usable))
    rng = np.random.default_rng(seed)
    hits: dict[float, list[int]] = {threshold: [] for threshold in HIT_THRESHOLDS}
    coverages: list[float] = []
    match_failures = 0
    area_bin_members: dict[int, list[str]] = {}
    area_target_bins: list[int] = []
    if area_targets and usable:
        log_areas = np.asarray([math.log(max(predictions[roi_id].area, 1.0)) for roi_id in usable])
        edges = np.unique(np.quantile(log_areas, np.linspace(0, 1, 6)))
        for roi_id, log_area in zip(usable, log_areas):
            area_bin_members.setdefault(int(np.searchsorted(edges[1:-1], log_area, side="right")), []).append(roi_id)
        area_target_bins = [
            int(np.searchsorted(edges[1:-1], math.log(max(area, 1.0)), side="right"))
            for area in area_targets[:budget]
        ]
    for _ in range(repetitions):
        if budget == 0:
            selected: list[str] = []
        elif area_targets:
            available = {bin_id: list(ids) for bin_id, ids in area_bin_members.items()}
            for ids in available.values():
                rng.shuffle(ids)
            selected = []
            target_bins = list(area_target_bins)
            rng.shuffle(target_bins)
            for target_bin in target_bins:
                nonempty = [bin_id for bin_id, ids in available.items() if ids]
                if not nonempty:
                    match_failures += 1
                    break
                chosen_bin = min(nonempty, key=lambda bin_id: (abs(bin_id - target_bin), bin_id))
                selected.append(available[chosen_bin].pop())
        else:
            selected = [usable[index] for index in rng.choice(len(usable), size=budget, replace=False)] if budget else []
        for threshold in HIT_THRESHOLDS:
            hits[threshold].append(_single_hit_for_ids(selected, predictions, targets, threshold, oracle))
        coverages.append(_coverage_for_ids(selected, predictions, targets, oracle))
    hit_summaries = {str(threshold): monte_carlo_mean(values) for threshold, values in hits.items()}
    coverage_summary = monte_carlo_mean(coverages)
    return {
        "pool_n": len(usable),
        "budget": budget,
        "repetitions": repetitions,
        "hit_mean": {threshold: summary["mean"] for threshold, summary in hit_summaries.items()},
        "hit_mean_mc_se": {threshold: summary["se"] for threshold, summary in hit_summaries.items()},
        "hit_mean_ci_95": {threshold: summary["ci_95"] for threshold, summary in hit_summaries.items()},
        "coverage_mean": coverage_summary["mean"],
        "coverage_mean_mc_se": coverage_summary["se"],
        "coverage_mean_ci_95": coverage_summary["ci_95"],
        "area_match_failures": match_failures,
        "area_target_shortfall": (max(0, budget - len(area_targets)) if area_targets is not None else 0),
        "area_matching_method": "five_log_area_quantile_bins" if area_targets else None,
    }


def _reference_class_concentration(
    selected_ids: set[str], predictions: Mapping[str, PredictionGeometry], references: list[ReferenceGeometry], case_class: str
) -> dict[str, float | None]:
    selected_by_wsi = _unions(selected_ids, predictions)
    target_by_wsi: dict[str, BaseGeometry] = {}
    other_by_wsi: dict[str, BaseGeometry] = {}
    for wsi in {item.reference.wsi_key for item in references}:
        target = union_geometries(item.geometry for item in references if item.reference.wsi_key == wsi and item.reference.roi_class == case_class)
        other = union_geometries(item.geometry for item in references if item.reference.wsi_key == wsi and item.reference.roi_class != case_class)
        if target is not None:
            target_by_wsi[wsi] = target
        if other is not None:
            other_by_wsi[wsi] = other
    target_area = other_area = conflict_area = selected_area = 0.0
    for wsi, selected in selected_by_wsi.items():
        selected_area += selected.area
        target = target_by_wsi.get(wsi)
        other = other_by_wsi.get(wsi)
        conflict = target.intersection(other) if target is not None and other is not None else None
        if conflict is not None:
            conflict_area += selected.intersection(conflict).area
        clear_target = target.difference(other) if target is not None and other is not None else target
        clear_other = other.difference(target) if target is not None and other is not None else other
        target_area += selected.intersection(clear_target).area if clear_target is not None else 0.0
        other_area += selected.intersection(clear_other).area if clear_other is not None else 0.0
    denominator = target_area + other_area
    return {
        "reference_class_concentration": target_area / denominator if denominator else None,
        "target_reference_overlap_area": target_area,
        "other_class_reference_overlap_area": other_area,
        "annotation_conflict_area": conflict_area,
        "unannotated_area": max(0.0, selected_area - target_area - other_area - conflict_area),
    }


def _hard_integrity_errors(
    *,
    e_index: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]],
    h_index: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]],
    i_index: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]],
    target_dx_id: str,
    has_matching: bool,
    g_ids: set[str],
    h_ids: set[str],
) -> list[str]:
    """Return hard stage-integrity violations that invalidate a case."""

    errors: list[str] = []
    f_ids = set(e_index)
    if set(h_index) != f_ids or set(i_index) != f_ids:
        errors.append("roi_identity_set_mismatch_across_stages")
    for roi_id, (_, roi) in i_index.items():
        crosscheck = validate_clee_crosscheck(roi, target_dx_id)
        if crosscheck and crosscheck != "missing_clee_event":
            errors.append(f"{crosscheck}:{roi_id}")
    if has_matching and not h_ids.issubset(g_ids):
        errors.append("H_not_subset_of_G")
    if not h_ids.issubset(f_ids) or (has_matching and not g_ids.issubset(f_ids)):
        errors.append("stage_subset_invariant_violation")
    return sorted(errors)


def _topk_diagnostics(
    *,
    submitted_ids: set[str],
    native_selected_ids: set[str],
    i_index: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]],
    predictions: Mapping[str, PredictionGeometry],
    target_references: list[ReferenceGeometry],
    oracle: CoverageOracle,
) -> dict[str, Any]:
    """Build fixed Top-K diagnostics only when every submitted ROI has a finite layer-0 score."""

    scored = [
        (roi_id, score)
        for roi_id in sorted(submitted_ids)
        if roi_id in i_index
        for score in [clee_score(i_index[roi_id][1])]
        if score is not None
    ]
    scored.sort(key=lambda item: (-float(item[1]), item[0]))
    score_complete = len(scored) == len(submitted_ids)
    result: dict[str, Any] = {
        "n_clee_layer0_scores": len(scored),
        "n_clee_layer0_missing_or_invalid_scores": len(submitted_ids) - len(scored),
        "topk_score_status": (
            "no_submitted_candidates"
            if not submitted_ids
            else ("available" if score_complete else "incomplete_score_data")
        ),
        "submitted_roi_ids_hash": stable_hash(sorted(submitted_ids)),
        "native_selected_roi_ids_hash": stable_hash(sorted(native_selected_ids)),
        "clee_layer0_score_hash": (
            stable_hash([[roi_id, float(score)] for roi_id, score in scored])
            if score_complete
            else None
        ),
    }
    for k in TOP_K:
        if submitted_ids and not score_complete:
            result[f"h_top{k}_n"] = None
            result[f"h_top{k}_insufficient_candidates"] = None
            for threshold in HIT_THRESHOLDS:
                result[f"h_top{k}_case_hit_single_iogt_{threshold}"] = None
            result[f"h_top{k}_target_coverage"] = None
            continue
        selected = {roi_id for roi_id, _ in scored[: min(k, len(scored))]}
        result[f"h_top{k}_n"] = len(selected)
        result[f"h_top{k}_insufficient_candidates"] = len(scored) < k
        for threshold in HIT_THRESHOLDS:
            result[f"h_top{k}_case_hit_single_iogt_{threshold}"] = _single_hit_for_ids(
                selected, predictions, target_references, threshold, oracle
            )
        result[f"h_top{k}_target_coverage"] = _coverage_for_ids(
            selected, predictions, target_references, oracle
        )
    return result


def evaluate_evidence_pipeline(
    *,
    experiment_id: str,
    run_root: str | Path,
    bracs_reference_path: str | Path,
    random_repetitions: int = 1000,
) -> dict[str, Any]:
    if experiment_id not in {"Exp-1", "Exp-2", "Exp-3"}:
        raise ValueError(f"Unsupported evidence experiment: {experiment_id}")
    has_matching = experiment_id != "Exp-3"
    root = Path(run_root)
    bracs = load_bracs(bracs_reference_path)
    statuses, manifest_errors = manifest_case_status(root, require_hpc=True)
    case_dirs = case_directories(root)
    per_case: list[dict[str, Any]] = []
    per_reference: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = [{"metric_code": "F/G/H", **item} for item in manifest_errors]
    e_result = None
    if has_matching:
        from .metric_attributes import evaluate_candidate_extraction

        e_result = evaluate_candidate_extraction(root)
        errors.extend(e_result["errors"])
    shared_hashes: dict[str, str] = {}
    effective_matching_policy: str | None = None

    for case_id, gt_case in sorted(bracs.items()):
        row: dict[str, Any] = {
            "case_id": case_id,
            "class": gt_case.case_class,
            "pipeline_status": statuses.get(case_id, "failed"),
            "status": "failed",
            "n_gt": len(gt_case.rois),
            "n_target_gt": len(gt_case.target_rois),
            "n_other_gt": len(gt_case.other_rois),
        }
        case_dir = case_dirs.get(case_id)
        if case_dir is None or statuses.get(case_id) != "completed":
            row["failure_reason"] = "missing_or_incomplete_hpc_case"
            per_case.append(row)
            continue
        try:
            d_artifact = load_artifact(case_dir / "D_dx_pairs.json", "D.DxPairs")
            e_artifact = load_artifact(case_dir / "E_rois.json", "E.ROIs")
            h_name = "H_matches.json" if has_matching else "H_ce_direct.json"
            h_artifact = load_artifact(case_dir / h_name, "H.MatchedROIs")
            i_artifact = load_artifact(case_dir / "I_selected_rois.json", "I.CLEESelectedROIs")
        except Exception as exc:
            row["status"] = "invalid_artifact"
            row["failure_reason"] = str(exc)
            errors.append({"case_id": case_id, "status": "invalid_artifact", "reason": str(exc)})
            per_case.append(row)
            continue
        if has_matching and effective_matching_policy is None:
            references = h_artifact.get("payload", {}).get("reference_versions", {})
            policy = (
                references.get("visual_attributes_matching_filter", {}).get("policy")
                # person_d <= 0.4.0 artifacts recorded the policy under this legacy key
                or references.get("visual_matching_filter", {}).get("selection_policy")
            )
            effective_matching_policy = str(policy) if policy else "unknown_from_artifact"
        target_dx_id = dx_pair_id(d_artifact)
        e_index = roi_index(e_artifact)
        h_index = roi_index(h_artifact)
        i_index = roi_index(i_artifact)
        shared_hashes[case_id] = identity_set_hash(e_artifact)
        predictions, geometry_errors = _prediction_geometries(e_artifact)
        for error in geometry_errors:
            errors.append({"case_id": case_id, "severity": "warning", **error})
        references, reference_errors = _reference_geometries(gt_case)
        errors.extend({"severity": "warning", **error} for error in reference_errors)
        target_references = [item for item in references if item.reference.roi_class == gt_case.case_class]
        if not target_references:
            row.update(status="no_gt", failure_reason="no_valid_target_reference_geometry")
            per_case.append(row)
            continue

        f_ids = set(e_index)
        g_ids = (
            {roi_id for roi_id, (_, roi) in h_index.items() if is_selected(roi, "visual_attributes_matching_filter", target_dx_id)}
            if has_matching
            else set()
        )
        h_ids = {roi_id for roi_id, (_, roi) in i_index.items() if is_selected(roi, "clee", target_dx_id)}
        submitted_ids = {
            roi_id
            for roi_id, (_, roi) in i_index.items()
            if selection_status(roi, "clee", target_dx_id) in {"selected", "rejected"}
        }
        hard_errors = _hard_integrity_errors(
            e_index=e_index,
            h_index=h_index,
            i_index=i_index,
            target_dx_id=target_dx_id,
            has_matching=has_matching,
            g_ids=g_ids,
            h_ids=h_ids,
        )
        if hard_errors:
            row.update(
                status="invalid_artifact",
                failure_reason=";".join(sorted(hard_errors)),
                n_f=len(f_ids),
                n_g=len(g_ids) if has_matching else None,
                n_submitted_to_clee=len(submitted_ids),
                n_selected_native=len(h_ids),
            )
            for reason in sorted(hard_errors):
                errors.append({"case_id": case_id, "severity": "hard", "status": "invalid_artifact", "reason": reason})
            per_case.append(row)
            continue

        stage_ids = {"F": f_ids, "H": h_ids}
        if has_matching:
            stage_ids["G"] = g_ids
        measurements = _reference_measurements(references, stage_ids, predictions)
        for measurement in measurements:
            per_reference.append({"case_id": case_id, "case_class": gt_case.case_class, **measurement})

        row.update(
            {
                "status": "evaluated",
                "n_f": len(f_ids),
                "n_f_valid_geometry": sum(roi_id in predictions for roi_id in f_ids),
                "n_g": len(g_ids) if has_matching else None,
                "n_submitted_to_clee": len(submitted_ids),
                "n_selected_native": len(h_ids),
                "selection_rate_h": len(h_ids) / len(submitted_ids) if submitted_ids else None,
                "coverage_f_all": finite_mean(item["coverage_f"] for item in measurements),
                "coverage_f_target": _target_mean(measurements, gt_case.case_class, "coverage_f"),
                "coverage_f_other": _other_mean(measurements, gt_case.case_class, "coverage_f"),
                "coverage_h_target": _target_mean(measurements, gt_case.case_class, "coverage_h"),
                "h_retention_given_f": safe_ratio(_target_mean(measurements, gt_case.case_class, "coverage_h") or 0.0, _target_mean(measurements, gt_case.case_class, "coverage_f") or 0.0)[0],
            }
        )
        for threshold in COVERAGE_THRESHOLDS:
            target_rows = [item for item in measurements if item["reference_class"] == gt_case.case_class]
            row[f"f_target_reference_hit_rate_{threshold}"] = finite_mean(int(item["coverage_f"] >= threshold) for item in target_rows)
            row[f"f_all_reference_hit_rate_{threshold}"] = finite_mean(int(item["coverage_f"] >= threshold) for item in measurements)
        for threshold in HIT_THRESHOLDS:
            row[f"h_case_hit_single_iogt_{threshold}"] = _case_hit(measurements, gt_case.case_class, "h", threshold, "single")
            row[f"h_case_hit_union_iogt_{threshold}"] = _case_hit(measurements, gt_case.case_class, "h", threshold, "union")

        if has_matching:
            coverage_f = _target_mean(measurements, gt_case.case_class, "coverage_f") or 0.0
            coverage_g = _target_mean(measurements, gt_case.case_class, "coverage_g") or 0.0
            has_other = any(item["reference_class"] != gt_case.case_class for item in measurements)
            other_f = (_other_mean(measurements, gt_case.case_class, "coverage_f") or 0.0) if has_other else None
            other_g = (_other_mean(measurements, gt_case.case_class, "coverage_g") or 0.0) if has_other else None
            row.update(
                {
                    "candidate_retention_g": len(g_ids) / len(f_ids) if f_ids else None,
                    "candidate_reduction_g": 1 - len(g_ids) / len(f_ids) if f_ids else None,
                    "coverage_g_target": coverage_g,
                    "coverage_g_other": other_g,
                    "cer_g_given_f_target": coverage_g / coverage_f if coverage_f else None,
                    "cer_g_given_f_other": other_g / other_f if other_f and other_g is not None else None,
                    "h_retention_given_g": (row["coverage_h_target"] or 0.0) / coverage_g if coverage_g else None,
                    "g_status": "upstream_unreachable" if not coverage_f else ("empty_prediction" if not g_ids else "evaluated"),
                }
            )
            for threshold in COVERAGE_THRESHOLDS:
                reachable = [item for item in measurements if item["reference_class"] == gt_case.case_class and item["coverage_f"] >= threshold]
                row[f"g_reference_hit_retention_{threshold}"] = finite_mean(int(item["coverage_g"] >= threshold) for item in reachable) if reachable else None
        for threshold in HIT_THRESHOLDS:
            row[f"stage_attribution_{threshold}"] = _stage_attribution(
                measurements, gt_case.case_class, threshold, has_matching
            )
        concentration = _reference_class_concentration(h_ids, predictions, references, gt_case.case_class)
        row.update(concentration)

        coverage_oracle = CoverageOracle(predictions, target_references)

        row.update(
            _topk_diagnostics(
                submitted_ids=submitted_ids,
                native_selected_ids=h_ids,
                i_index=i_index,
                predictions=predictions,
                target_references=target_references,
                oracle=coverage_oracle,
            )
        )

        native_areas = [predictions[roi_id].area for roi_id in h_ids if roi_id in predictions]
        if len(native_areas) != len(h_ids):
            errors.append({"case_id": case_id, "severity": "warning", "status": "area_matched_random_budget_shortfall",
                           "reason": f"{len(h_ids) - len(native_areas)} native H ROI(s) lack valid geometry"})
        conditional = _random_baseline(
            pool_ids=sorted(submitted_ids), budget=len(h_ids), predictions=predictions, targets=target_references,
            repetitions=random_repetitions, seed=SEED + int(case_id) if case_id.isdigit() else SEED,
            oracle=coverage_oracle,
        )
        system = _random_baseline(
            pool_ids=sorted(f_ids), budget=len(h_ids), predictions=predictions, targets=target_references,
            repetitions=random_repetitions, seed=SEED * 2 + (int(case_id) if case_id.isdigit() else 0),
            oracle=coverage_oracle,
        )
        area_matched = _random_baseline(
            pool_ids=sorted(submitted_ids), budget=len(h_ids), predictions=predictions, targets=target_references,
            repetitions=random_repetitions, seed=SEED * 3 + (int(case_id) if case_id.isdigit() else 0), area_targets=native_areas, oracle=coverage_oracle,
        )
        row["random_baselines"] = {"conditional_random": conditional, "system_random": system, "area_matched_conditional_random": area_matched}
        for name, baseline in (("conditional_random", conditional), ("system_random", system), ("area_matched_random", area_matched)):
            for threshold in HIT_THRESHOLDS:
                expected = baseline["hit_mean"][str(threshold)]
                observed = row[f"h_case_hit_single_iogt_{threshold}"]
                row[f"h_{name}_hit_mean_{threshold}"] = expected
                row[f"h_{name}_delta_{threshold}"] = observed - expected
                row[f"h_{name}_enrichment_{threshold}"] = observed / expected if expected else None
            row[f"h_{name}_coverage_mean"] = baseline["coverage_mean"]

        # ---- wlw_eval_v1.2 supplementary per-case fields (appended; existing fields unchanged) ----
        # (1) single-ROI case hit under IoGT / IoP / IoU for every evaluated stage set.
        for stage in stage_ids:
            stage_key = stage.lower()
            for measure in OVERLAP_MEASURES:
                for threshold in HIT_THRESHOLDS:
                    field = f"{stage_key}_case_hit_single_{measure}_{threshold}"
                    if field in row:  # h + iogt is the existing primary CaseHit; never overwritten
                        continue
                    row[field] = _case_hit_single_measure(measurements, gt_case.case_class, stage_key, threshold, measure)
        # (2) filter efficiency of the matching stage relative to the candidates.
        if has_matching:
            keep_rate = row.get("candidate_retention_g")
            for group in ("target", "other"):
                cer = row.get(f"cer_g_given_f_{group}")
                row[f"g_{group}_filter_efficiency"] = cer / keep_rate if keep_rate and cer is not None else None
        # (3) descriptive candidate extent / area-ordered budget curve.
        row.update(_candidate_budget_diagnostics(f_ids, predictions, coverage_oracle, _slide_dimensions(e_artifact, gt_case)))
        per_case.append(row)

    metrics = _aggregate_evidence_metrics(per_case, per_reference, has_matching)
    per_class = _per_class_evidence(per_case, has_matching)
    status_counts = dict(Counter(row["status"] for row in per_case))
    details = {
        "candidate_count_distribution": percentiles(row.get("n_f") for row in per_case),
        "native_selection_count_distribution": percentiles(row.get("n_selected_native") for row in per_case),
        "shared_C_artifact_hash": _combined_identity_hash(shared_hashes),
        "per_case_C_identity_hash": shared_hashes,
        "stage_subset_contract": "H subset G subset F" if has_matching else "H subset F; CE bridge is not G",
        "stage_attribution_counts": {
            str(threshold): dict(Counter(row.get(f"stage_attribution_{threshold}") for row in per_case if row.get("status") == "evaluated"))
            for threshold in HIT_THRESHOLDS
        },
        "stage_attribution_definition": "union coverage of target references; first of F/G/H where no target reaches the threshold",
        "random_seed": SEED,
        "random_repetitions": random_repetitions,
    }
    supplementary_metrics, budget_curve, supplementary_details = _supplementary_evidence_metrics(per_case, per_reference, has_matching)
    metrics.update(supplementary_metrics)
    details["supplementary_v1_2"] = supplementary_details
    if e_result is not None:
        metrics.update(e_result["metrics"])
        details["E"] = e_result["details"]
    return {
        "summary": {
            "experiment_id": experiment_id,
            "cohort": {"expected_case_count": 69, "observed_case_count": len(per_case)},
            "metrics": metrics,
            "status_counts": status_counts,
            "effective_matching_policy": effective_matching_policy if has_matching else "not_applicable_ce_bridge",
            "clee_run_mode": clee_run_mode(root),
        },
        "per_case": per_case,
        "per_roi": per_reference,
        "per_class": per_class,
        "metric_details": details,
        "errors": errors,
        "e_per_roi": e_result["per_roi"] if e_result else [],
        "candidate_budget_curve": budget_curve,
    }


def _bootstrap_record(
    name: str,
    values: list[float],
    *,
    aggregation: str,
    total_n: int,
    null_reason: str,
    unit: str = "fraction",
    count_numerator: bool = False,
) -> dict[str, Any]:
    """Case-mean metric record with a case-level percentile bootstrap CI (B=5000, seed 20261204)."""

    summary = bootstrap_mean(values, repetitions=BOOTSTRAP_REPETITIONS, seed=SEED)
    ci = summary.get("ci_95")
    return metric_record(
        name,
        summary.get("value"),
        aggregation=aggregation,
        unit=unit,
        numerator=sum(values) if count_numerator else None,
        denominator=len(values) if count_numerator else None,
        eligible_n=len(values),
        total_n=total_n,
        null_reason=null_reason,
        ci_low=ci[0] if isinstance(ci, list) else None,
        ci_high=ci[1] if isinstance(ci, list) else None,
    )


def _supplementary_evidence_metrics(
    rows: list[dict[str, Any]], reference_rows: list[dict[str, Any]], has_matching: bool
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """wlw_eval_v1.2 supplementary aggregates; kept apart from ``_aggregate_evidence_metrics``.

    The offline fairness regression re-runs ``_aggregate_evidence_metrics`` and compares it with the
    formal summary, so the v1.1 metric set and its values stay byte-for-byte unchanged.
    """

    evaluated = [row for row in rows if row.get("status") == "evaluated"]
    total_n = len(rows)
    metrics: dict[str, dict[str, Any]] = {}
    descriptive: list[str] = []
    stages = ("f", "g", "h") if has_matching else ("f", "h")

    def finite_values(field: str) -> list[float]:
        return [
            float(row[field])
            for row in evaluated
            if row.get(field) is not None and math.isfinite(float(row[field]))
        ]

    # (1) case-hit sensitivity to the overlap measure.
    for stage in stages:
        code = STAGE_METRIC_CODES[stage]
        for measure in OVERLAP_MEASURES:
            for threshold in HIT_THRESHOLDS:
                if stage == "h" and measure == "iogt":
                    continue  # existing H.case_hit_single_iogt_* (primary) is unchanged
                name = f"{code}.case_hit_single_{measure}_{str(threshold).replace('.', '_')}"
                metrics[name] = _bootstrap_record(
                    name, finite_values(f"{stage}_case_hit_single_{measure}_{threshold}"), aggregation="case_macro",
                    total_n=total_n, null_reason="no_eligible_cases", count_numerator=True,
                )

    # (2) filter efficiency and aggregate H|F, H|G coverage retention.
    if has_matching:
        for group in ("target", "other"):
            name = f"G.{group}_filter_efficiency"
            metrics[name] = _bootstrap_record(
                name, finite_values(f"g_{group}_filter_efficiency"), aggregation="case_macro", unit="ratio",
                total_n=total_n, null_reason="no_cases_with_positive_keep_rate_and_defined_cer",
            )
    retention_fields = [("given_f", "h_retention_given_f", "coverage_f")]
    if has_matching:
        retention_fields.append(("given_g", "h_retention_given_g", "coverage_g"))
    target_reference_rows = [row for row in reference_rows if row.get("reference_class") == row.get("case_class")]
    for suffix, field, upstream in retention_fields:
        name = f"H.target_coverage_retention_{suffix}"
        metrics[name] = _bootstrap_record(
            name, finite_values(field), aggregation="case_macro", unit="ratio",
            total_n=total_n, null_reason=f"no_cases_with_positive_target_{upstream}",
        )
        pooled_h = sum(float(row.get("coverage_h") or 0.0) for row in target_reference_rows)
        pooled_upstream = sum(float(row.get(upstream) or 0.0) for row in target_reference_rows)
        pooled_name = f"H.pooled_target_coverage_retention_{suffix}"
        metrics[pooled_name] = metric_record(
            pooled_name, pooled_h / pooled_upstream if pooled_upstream else None,
            aggregation="pooled_target_reference_coverage", unit="ratio", numerator=pooled_h, denominator=pooled_upstream,
            eligible_n=len(target_reference_rows), total_n=len(target_reference_rows),
            null_reason=f"all_target_references_have_zero_{upstream}",
        )

    # (3) descriptive candidate extent and area-ordered budget curve.
    name = "F.candidate_area_fraction_of_slide"
    metrics[name] = _bootstrap_record(
        name, finite_values("f_candidate_area_fraction_of_slide"), aggregation="case_macro_descriptive",
        total_n=total_n, null_reason="slide_dimensions_unavailable",
    )
    descriptive.append(name)
    curve: list[dict[str, Any]] = []
    for k in CANDIDATE_BUDGET_K:
        label = _budget_label(k)
        values = finite_values(f"f_area_ordered_top{label}_target_coverage")
        name = f"F.area_ordered_budget_target_coverage_top{label}"
        record = _bootstrap_record(
            name, values, aggregation="case_macro_descriptive_area_ordered_no_ranking",
            total_n=total_n, null_reason="no_eligible_cases",
        )
        metrics[name] = record
        descriptive.append(name)
        fractions = finite_values(f"f_area_ordered_top{label}_area_fraction_of_slide")
        curve.append(
            {
                "k": label,
                "ordering": "candidate level-0 area descending, ties by roi_id (descriptive; E has no ranking)",
                "eligible_cases": len(values),
                "total_cases": total_n,
                "mean_target_coverage": record["value"],
                "ci_95_low": record["ci_95"][0] if record["ci_95"] else None,
                "ci_95_high": record["ci_95"][1] if record["ci_95"] else None,
                "median_target_coverage": float(np.median(values)) if values else None,
                "mean_candidates_kept": finite_mean(row.get(f"f_area_ordered_top{label}_n") for row in evaluated),
                "cases_with_fewer_than_k_candidates": sum(bool(row.get(f"f_area_ordered_top{label}_insufficient_candidates")) for row in evaluated),
                "mean_area_fraction_of_slide": finite_mean(fractions),
                "area_fraction_eligible_cases": len(fractions),
            }
        )

    details = {
        "metric_version_added": "wlw_eval_v1.2",
        "stage_code_meaning": STAGE_PIPELINE_MEANING,
        "overlap_measures": {"iogt": "|P∩R|/|R|", "iop": "|P∩R|/|P|", "iou": "|P∩R|/|P∪R|"},
        "case_hit_definition": "1[exists one ROI P in the stage set and one target reference R with measure(P,R) >= tau]; empty stage set = 0",
        "filter_efficiency_definition": "per case CER_g_given_f_<group> / keep_rate, keep_rate = |G|/|F| = candidate_retention_g; N/A if keep_rate is 0/undefined or CER undefined",
        "filter_efficiency_distribution": {
            group: percentiles(row.get(f"g_{group}_filter_efficiency") for row in evaluated)
            for group in (("target", "other") if has_matching else ())
        },
        "coverage_retention_definition": "per case target Cov_H / target Cov_F (given_f) or Cov_H / Cov_G (given_g) = existing per-case h_retention_given_f/g; pooled = sum over target references",
        "slide_dimension_method": "per WSI median of level0 xywh width/height divided by normalized cxcywh width/height over E candidates (fallback: BRACS reference ROIs); tissue mask not used",
        "slide_dimension_method_counts": dict(Counter(row.get("f_slide_dimension_method") for row in evaluated)),
        "slide_dimension_relative_spread": percentiles(row.get("f_slide_dimension_relative_spread") for row in evaluated),
        "candidate_budget_k": [_budget_label(k) for k in CANDIDATE_BUDGET_K],
        "candidate_budget_ordering": "area-ordered, descriptive; E has no ranking",
        "descriptive_only_metrics": descriptive,
        "bootstrap": {"repetitions": BOOTSTRAP_REPETITIONS, "seed": SEED, "unit": "case", "interval": "percentile 95%"},
    }
    return metrics, curve, details


def _stage_attribution(
    measurements: list[dict[str, Any]], case_class: str, threshold: float, has_matching: bool
) -> str:
    """First stage at which every target reference falls below union coverage ``threshold``.

    ``hit`` = some target reference keeps coverage >= threshold through H; ``f_miss`` = no
    target is reached by the Person C union; ``g_drop`` = F reaches a target but the matching
    filter keeps none; ``h_miss`` = the CLEE input reaches a target but the native selection does not.
    """

    targets = [row for row in measurements if row["reference_class"] == case_class]
    if not any(row["coverage_f"] >= threshold for row in targets):
        return "f_miss"
    if has_matching and not any(row["coverage_g"] >= threshold for row in targets):
        return "g_drop"
    if not any(row["coverage_h"] >= threshold for row in targets):
        return "h_miss"
    return "hit"


def _combined_identity_hash(values: Mapping[str, str]) -> str:
    import hashlib
    import json

    return hashlib.sha256(json.dumps(dict(sorted(values.items())), separators=(",", ":")).encode()).hexdigest()


def _aggregate_evidence_metrics(
    rows: list[dict[str, Any]], reference_rows: list[dict[str, Any]], has_matching: bool
) -> dict[str, dict[str, Any]]:
    evaluated = [row for row in rows if row.get("status") == "evaluated"]
    total_n = len(rows)
    metrics: dict[str, dict[str, Any]] = {}
    fields = {
        "F.macro_target_coverage": "coverage_f_target",
        "F.macro_all_reference_coverage": "coverage_f_all",
        "H.native_target_coverage": "coverage_h_target",
        "H.reference_class_concentration": "reference_class_concentration",
        "H.selection_rate": "selection_rate_h",
    }
    if has_matching:
        fields.update(
            {
                "G.candidate_retention": "candidate_retention_g",
                "G.target_cer_given_f": "cer_g_given_f_target",
                "G.other_cer_given_f": "cer_g_given_f_other",
            }
        )
    for name, field in fields.items():
        usable = [row[field] for row in evaluated if row.get(field) is not None]
        metrics[name] = metric_record(name, finite_mean(usable), aggregation="case_macro", eligible_n=len(usable), total_n=total_n, null_reason="no_eligible_cases")
    metrics["F.micro_all_reference_coverage"] = metric_record(
        "F.micro_all_reference_coverage", finite_mean(row.get("coverage_f") for row in reference_rows), aggregation="reference_roi_micro", eligible_n=len(reference_rows), total_n=len(reference_rows), null_reason="no_valid_reference_geometry"
    )
    target_reference_rows = [row for row in reference_rows if row.get("reference_class") == row.get("case_class")]
    metrics["F.micro_target_reference_coverage"] = metric_record(
        "F.micro_target_reference_coverage", finite_mean(row.get("coverage_f") for row in target_reference_rows), aggregation="target_reference_roi_micro", eligible_n=len(target_reference_rows), total_n=len(target_reference_rows), null_reason="no_valid_target_reference_geometry"
    )
    for threshold in COVERAGE_THRESHOLDS:
        suffix = str(threshold).replace(".", "_")
        for group, case_field, refs in (
            ("target", f"f_target_reference_hit_rate_{threshold}", target_reference_rows),
            ("all", f"f_all_reference_hit_rate_{threshold}", reference_rows),
        ):
            case_values = [row.get(case_field) for row in evaluated if row.get(case_field) is not None]
            case_name = f"F.{group}_reference_hit_rate_{suffix}_case_macro"
            metrics[case_name] = metric_record(
                case_name,
                finite_mean(case_values),
                aggregation="case_macro",
                eligible_n=len(case_values),
                total_n=total_n,
                null_reason="no_eligible_cases",
            )
            hits = sum(float(row.get("coverage_f") or 0.0) >= threshold for row in refs)
            micro_name = f"F.{group}_reference_hit_rate_{suffix}_reference_micro"
            metrics[micro_name] = metric_record(
                micro_name,
                hits / len(refs) if refs else None,
                aggregation="reference_roi_micro",
                numerator=hits,
                denominator=len(refs),
                eligible_n=len(refs),
                total_n=len(refs),
                null_reason="no_valid_reference_geometry",
            )
    if has_matching:
        target = metrics["G.target_cer_given_f"]["value"]
        other = metrics["G.other_cer_given_f"]["value"]
        metrics["G.unpaired_macro_mean_difference_target_minus_other"] = metric_record(
            "G.unpaired_macro_mean_difference_target_minus_other", target - other if target is not None and other is not None else None, aggregation="difference_of_unpaired_case_macros", eligible_n=min(metrics["G.target_cer_given_f"]["eligible_n"], metrics["G.other_cer_given_f"]["eligible_n"]), total_n=total_n, null_reason="insufficient_target_or_other_reference_coverage"
        )
        paired_rows = [
            row
            for row in evaluated
            if row.get("cer_g_given_f_target") is not None and row.get("cer_g_given_f_other") is not None
        ]
        paired_deltas = [
            float(row["cer_g_given_f_target"]) - float(row["cer_g_given_f_other"])
            for row in paired_rows
        ]
        paired_summary = bootstrap_mean(paired_deltas, repetitions=5000, seed=SEED)
        paired_ci = paired_summary.get("ci_95")
        metrics["G.paired_reference_class_selectivity_delta"] = metric_record(
            "G.paired_reference_class_selectivity_delta",
            paired_summary.get("value"),
            aggregation="paired_case_delta_macro",
            eligible_n=len(paired_rows),
            total_n=total_n,
            null_reason="no_cases_with_both_target_and_other_cer",
            ci_low=paired_ci[0] if isinstance(paired_ci, list) else None,
            ci_high=paired_ci[1] if isinstance(paired_ci, list) else None,
        )
        pooled_f = sum(float(row.get("coverage_f") or 0.0) for row in target_reference_rows)
        pooled_g = sum(float(row.get("coverage_g") or 0.0) for row in target_reference_rows)
        metrics["G.pooled_target_cer_given_f"] = metric_record(
            "G.pooled_target_cer_given_f", pooled_g / pooled_f if pooled_f else None, aggregation="pooled_target_reference_coverage", numerator=pooled_g, denominator=pooled_f, eligible_n=len(target_reference_rows), total_n=len(target_reference_rows), null_reason="all_target_references_upstream_unreachable"
        )
        for threshold in COVERAGE_THRESHOLDS:
            eligible_refs = [row for row in target_reference_rows if row.get("coverage_f", 0.0) >= threshold]
            retained = sum(row.get("coverage_g", 0.0) >= threshold for row in eligible_refs)
            name = f"G.reference_hit_retention_{str(threshold).replace('.', '_')}"
            metrics[name] = metric_record(
                name, retained / len(eligible_refs) if eligible_refs else None, aggregation="reachable_target_reference_micro", numerator=retained, denominator=len(eligible_refs), eligible_n=len(eligible_refs), total_n=len(target_reference_rows), null_reason="no_F_reachable_target_references"
            )
    for threshold in HIT_THRESHOLDS:
        for mode in ("single", "union"):
            field = f"h_case_hit_{mode}_iogt_{threshold}"
            name = f"H.case_hit_{mode}_iogt_{str(threshold).replace('.', '_')}"
            usable = [row[field] for row in evaluated if row.get(field) is not None]
            metrics[name] = metric_record(name, finite_mean(usable), aggregation="case_macro", numerator=sum(usable), denominator=len(usable), eligible_n=len(usable), total_n=total_n, null_reason="no_eligible_cases")
    for k in TOP_K:
        field = f"h_top{k}_case_hit_single_iogt_0.5"
        usable = [row[field] for row in evaluated if row.get(field) is not None]
        metrics[f"H.case_hit_single_iogt_0_5_top{k}"] = metric_record(
            f"H.case_hit_single_iogt_0_5_top{k}", finite_mean(usable), aggregation="case_macro", numerator=sum(usable), denominator=len(usable), eligible_n=len(usable), total_n=total_n, null_reason="missing_score_data"
        )
    for baseline in ("conditional_random", "system_random", "area_matched_random"):
        expected_field = f"h_{baseline}_hit_mean_0.5"
        delta_field = f"h_{baseline}_delta_0.5"
        enrichment_field = f"h_{baseline}_enrichment_0.5"
        for suffix, field in (("expected_hit", expected_field), ("mean_case_enrichment_given_positive_expectation", enrichment_field)):
            usable = [row.get(field) for row in evaluated if row.get(field) is not None]
            unit = "ratio" if "enrichment" in suffix else "fraction"
            metrics[f"H.{baseline}_{suffix}_iogt_0_5"] = metric_record(
                f"H.{baseline}_{suffix}_iogt_0_5", finite_mean(usable), aggregation="case_macro", unit=unit, eligible_n=len(usable), total_n=total_n, null_reason="no_eligible_random_baseline_cases"
            )
        delta_values = [row.get(delta_field) for row in evaluated if row.get(delta_field) is not None]
        delta_summary = bootstrap_mean(delta_values, repetitions=5000, seed=SEED)
        delta_ci = delta_summary.get("ci_95")
        metrics[f"H.{baseline}_paired_delta_iogt_0_5"] = metric_record(
            f"H.{baseline}_paired_delta_iogt_0_5",
            delta_summary.get("value"),
            aggregation="paired_case_delta_macro",
            eligible_n=len(delta_values),
            total_n=total_n,
            null_reason="no_eligible_random_baseline_cases",
            ci_low=delta_ci[0] if isinstance(delta_ci, list) else None,
            ci_high=delta_ci[1] if isinstance(delta_ci, list) else None,
        )
        pooled_rows = [
            row
            for row in evaluated
            if row.get(expected_field) is not None and row.get("h_case_hit_single_iogt_0.5") is not None
        ]
        observed_sum = sum(float(row["h_case_hit_single_iogt_0.5"]) for row in pooled_rows)
        expected_sum = sum(float(row[expected_field]) for row in pooled_rows)
        metrics[f"H.{baseline}_aggregate_hit_rate_ratio_iogt_0_5"] = metric_record(
            f"H.{baseline}_aggregate_hit_rate_ratio_iogt_0_5",
            observed_sum / expected_sum if expected_sum else None,
            aggregation="ratio_of_case_macro_hit_rates",
            unit="ratio",
            numerator=observed_sum,
            denominator=expected_sum,
            eligible_n=len(pooled_rows),
            total_n=total_n,
            null_reason="zero_aggregate_random_expectation",
        )
    return metrics


def _per_class_evidence(rows: list[dict[str, Any]], has_matching: bool) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for class_name in SEVEN_CLASSES:
        subset = [row for row in rows if row.get("class") == class_name]
        evaluated = [row for row in subset if row.get("status") == "evaluated"]
        result.append(
            {
                "group": class_name,
                "support": len(subset),
                "evaluated_n": len(evaluated),
                "f_target_coverage": finite_mean(row.get("coverage_f_target") for row in evaluated),
                "g_target_cer": finite_mean(row.get("cer_g_given_f_target") for row in evaluated) if has_matching else None,
                "h_case_hit_single_iogt_0_5": finite_mean(row.get("h_case_hit_single_iogt_0.5") for row in evaluated),
                "h_selected_n": finite_mean(row.get("n_selected_native") for row in evaluated),
            }
        )
    subset = [row for row in rows if row.get("class") in FIVE_CLASSES]
    evaluated = [row for row in subset if row.get("status") == "evaluated"]
    result.append(
        {
            "group": "five_class_subset",
            "support": len(subset),
            "evaluated_n": len(evaluated),
            "f_target_coverage": finite_mean(row.get("coverage_f_target") for row in evaluated),
            "g_target_cer": finite_mean(row.get("cer_g_given_f_target") for row in evaluated) if has_matching else None,
            "h_case_hit_single_iogt_0_5": finite_mean(row.get("h_case_hit_single_iogt_0.5") for row in evaluated),
            "h_selected_n": finite_mean(row.get("n_selected_native") for row in evaluated),
        }
    )
    return result


def compare_frameworks(evaluation_dirs: Mapping[str, str | Path], bootstrap_repetitions: int = 5000) -> dict[str, Any]:
    rows_by_exp: dict[str, dict[str, dict[str, str]]] = {}
    for experiment, directory in evaluation_dirs.items():
        rows_by_exp[experiment] = {row["case_id"]: row for row in read_csv(Path(directory) / "per_case.csv")}
    comparisons: dict[str, Any] = {}
    identity_checks: dict[str, Any] = {}
    fields = (
        "h_case_hit_single_iogt_0.1",
        "h_case_hit_single_iogt_0.5",
        "coverage_h_target",
        "reference_class_concentration",
        "n_selected_native",
    )
    for left, right in (("Exp-1", "Exp-2"), ("Exp-2", "Exp-3"), ("Exp-1", "Exp-3")):
        if left not in rows_by_exp or right not in rows_by_exp:
            continue
        pair_result: dict[str, Any] = {}
        for field in fields:
            def values(experiment: str) -> dict[str, float | None]:
                result: dict[str, float | None] = {}
                for case_id, row in rows_by_exp[experiment].items():
                    raw = row.get(field)
                    try:
                        result[case_id] = float(raw) if raw not in (None, "", "None") else None
                    except ValueError:
                        result[case_id] = None
                return result

            pair_result[field] = paired_bootstrap(values(left), values(right), repetitions=bootstrap_repetitions)
        comparisons[f"{left}_minus_{right}"] = pair_result
        common_cases = sorted(set(rows_by_exp[left]) & set(rows_by_exp[right]))
        checks: dict[str, Any] = {"paired_n": len(common_cases)}
        for field in (
            "submitted_roi_ids_hash",
            "clee_layer0_score_hash",
            "native_selected_roi_ids_hash",
        ):
            mismatches = [
                case_id
                for case_id in common_cases
                if rows_by_exp[left][case_id].get(field) != rows_by_exp[right][case_id].get(field)
            ]
            checks[field] = {
                "match_n": len(common_cases) - len(mismatches),
                "mismatch_n": len(mismatches),
                "mismatch_case_ids": mismatches,
            }
        identity_checks[f"{left}_vs_{right}"] = checks
    attribution_rows: list[dict[str, Any]] = []
    all_cases = sorted({case_id for rows in rows_by_exp.values() for case_id in rows})
    for case_id in all_cases:
        entry: dict[str, Any] = {"case_id": case_id}
        for experiment, rows in sorted(rows_by_exp.items()):
            row = rows.get(case_id, {})
            entry.setdefault("class", row.get("class"))
            entry[f"{experiment}.status"] = row.get("status")
            for threshold in HIT_THRESHOLDS:
                entry[f"{experiment}.stage_attribution_{threshold}"] = row.get(f"stage_attribution_{threshold}")
        attribution_rows.append(entry)
    return {
        "per_case_stage_attribution": attribution_rows,
        "paired_comparisons": comparisons,
        "artifact_identity_checks": identity_checks,
        "bootstrap_repetitions": bootstrap_repetitions,
        "seed": SEED,
    }

