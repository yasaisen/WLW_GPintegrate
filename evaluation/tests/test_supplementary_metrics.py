"""Unit tests for the wlw_eval_v1.2 supplementary metrics (synthetic geometry / small fixtures)."""

from __future__ import annotations

import math

import pytest
from shapely.geometry import box

from evaluation import METRIC_VERSION
from evaluation.common.gt_loaders import BracsCase, ReferenceROI
from evaluation.common.label_mapping import LabelMap
from evaluation.common.metric_attributes import (
    _evaluate_image_attribute,
    _score_uncertainty,
    _score_uncertainty_metrics,
)
from evaluation.common.metric_evidence import (
    CoverageOracle,
    PredictionGeometry,
    ReferenceGeometry,
    _aggregate_evidence_metrics,
    _candidate_budget_diagnostics,
    _case_hit_single_measure,
    _reference_measurements,
    _slide_dimensions,
    _supplementary_evidence_metrics,
)


def _target(wsi: str = "wsi", geometry=None) -> ReferenceGeometry:
    return ReferenceGeometry(ReferenceROI("c", wsi, "s", "c:wsi:0", 0, "ADH", {}, {}), geometry or box(0, 0, 10, 10))


def _prediction(roi_id: str, geometry, wsi: str = "wsi") -> PredictionGeometry:
    return PredictionGeometry(roi_id, wsi, geometry, float(geometry.area))


def test_metric_version_is_v1_2() -> None:
    assert METRIC_VERSION == "wlw_eval_v1.2"


# ---------------------------------------------------------------- (1) overlap-measure case hit
def test_case_hit_depends_on_overlap_measure() -> None:
    reference = _target()
    predictions = {
        # contains the whole GT: IoGT = 1, IoP = IoU = 100/400 = 0.25
        "big": _prediction("big", box(0, 0, 20, 20)),
        # inside the GT: IoP = 1, IoGT = IoU = 4/100 = 0.04
        "small": _prediction("small", box(0, 0, 2, 2)),
    }
    rows = _reference_measurements([reference], {"F": {"big", "small"}, "G": {"small"}, "H": {"big"}}, predictions)
    assert _case_hit_single_measure(rows, "ADH", "h", 0.5, "iogt") == 1
    assert _case_hit_single_measure(rows, "ADH", "h", 0.5, "iop") == 0
    assert _case_hit_single_measure(rows, "ADH", "h", 0.5, "iou") == 0
    assert _case_hit_single_measure(rows, "ADH", "h", 0.1, "iou") == 1
    assert _case_hit_single_measure(rows, "ADH", "g", 0.5, "iop") == 1
    assert _case_hit_single_measure(rows, "ADH", "g", 0.1, "iogt") == 0
    # F takes the best single ROI per measure
    for measure in ("iogt", "iop"):
        assert _case_hit_single_measure(rows, "ADH", "f", 0.5, measure) == 1
    assert _case_hit_single_measure(rows, "ADH", "f", 0.5, "iou") == 0


def test_case_hit_empty_stage_is_zero_and_other_class_ignored() -> None:
    other = ReferenceGeometry(ReferenceROI("c", "wsi", "s", "c:wsi:1", 1, "IC", {}, {}), box(50, 50, 60, 60))
    predictions = {"p": _prediction("p", box(50, 50, 60, 60))}
    rows = _reference_measurements([_target(), other], {"F": {"p"}, "H": set()}, predictions)
    assert _case_hit_single_measure(rows, "ADH", "h", 0.1, "iou") == 0  # empty stage -> observed 0
    assert _case_hit_single_measure(rows, "ADH", "f", 0.1, "iou") == 0  # perfect overlap with other-class ROI only


def _evaluated_row(**fields):
    base = {"status": "evaluated", "class": "ADH"}
    base.update(fields)
    return base


def test_supplementary_case_hit_aggregate_has_counts_and_bootstrap_ci() -> None:
    rows = [
        _evaluated_row(**{"f_case_hit_single_iop_0.5": 1, "h_case_hit_single_iou_0.1": 1}),
        _evaluated_row(**{"f_case_hit_single_iop_0.5": 0, "h_case_hit_single_iou_0.1": 0}),
        {"status": "failed", "class": "ADH"},
    ]
    metrics, _, _ = _supplementary_evidence_metrics(rows, [], has_matching=False)
    record = metrics["F.case_hit_single_iop_0_5"]
    assert record["value"] == 0.5
    assert (record["numerator"], record["denominator"], record["eligible_n"], record["total_n"]) == (1, 2, 2, 3)
    assert record["ci_95"] is not None and 0.0 <= record["ci_95"][0] <= record["ci_95"][1] <= 1.0
    assert "H.case_hit_single_iogt_0_5" not in metrics  # the primary metric is not redefined here
    assert "G.case_hit_single_iop_0_5" not in metrics  # Exp-3 has no matching stage
    # a measure with no eligible values is N/A with a reason, not 0
    assert metrics["F.case_hit_single_iou_0_1"]["value"] is None
    assert metrics["F.case_hit_single_iou_0_1"]["null_reason"] == "no_eligible_cases"


def test_supplementary_metrics_do_not_change_existing_aggregates() -> None:
    rows = [_evaluated_row(coverage_f_target=0.5, h_retention_given_f=0.4, **{"h_case_hit_single_iogt_0.5": 1})]
    before = _aggregate_evidence_metrics(rows, [], has_matching=False)
    supplementary, _, _ = _supplementary_evidence_metrics(rows, [], has_matching=False)
    assert not set(before) & set(supplementary)


# ---------------------------------------------------------------- (2) filter efficiency and retention
def test_filter_efficiency_and_undefined_cases() -> None:
    rows = [
        _evaluated_row(candidate_retention_g=0.5, cer_g_given_f_target=0.8, g_target_filter_efficiency=1.6,
                       g_other_filter_efficiency=0.4, h_retention_given_f=0.5, h_retention_given_g=0.625),
        _evaluated_row(candidate_retention_g=0.0, cer_g_given_f_target=0.0, g_target_filter_efficiency=None,
                       g_other_filter_efficiency=None, h_retention_given_f=0.0, h_retention_given_g=None),
        _evaluated_row(candidate_retention_g=0.25, cer_g_given_f_target=None, g_target_filter_efficiency=None,
                       g_other_filter_efficiency=None, h_retention_given_f=None, h_retention_given_g=None),
    ]
    references = [
        {"case_class": "ADH", "reference_class": "ADH", "coverage_f": 1.0, "coverage_g": 0.8, "coverage_h": 0.5},
        {"case_class": "ADH", "reference_class": "ADH", "coverage_f": 1.0, "coverage_g": 0.0, "coverage_h": 0.0},
        {"case_class": "ADH", "reference_class": "IC", "coverage_f": 1.0, "coverage_g": 1.0, "coverage_h": 1.0},
    ]
    metrics, _, details = _supplementary_evidence_metrics(rows, references, has_matching=True)
    target = metrics["G.target_filter_efficiency"]
    assert target["value"] == pytest.approx(1.6)
    assert target["eligible_n"] == 1 and target["total_n"] == 3 and target["unit"] == "ratio"
    assert target["ci_95"] == [pytest.approx(1.6), pytest.approx(1.6)]
    assert metrics["H.target_coverage_retention_given_f"]["value"] == pytest.approx(0.25)
    assert metrics["H.target_coverage_retention_given_f"]["eligible_n"] == 2
    assert metrics["H.target_coverage_retention_given_g"]["value"] == pytest.approx(0.625)
    pooled = metrics["H.pooled_target_coverage_retention_given_f"]
    assert pooled["value"] == pytest.approx(0.25)  # other-class references excluded
    assert (pooled["numerator"], pooled["denominator"]) == (pytest.approx(0.5), pytest.approx(2.0))
    assert metrics["H.pooled_target_coverage_retention_given_g"]["value"] == pytest.approx(0.5 / 0.8)
    assert details["filter_efficiency_distribution"]["target"]["median"] == pytest.approx(1.6)


def test_filter_efficiency_all_undefined_is_null_with_reason() -> None:
    rows = [_evaluated_row(candidate_retention_g=0.0, g_target_filter_efficiency=None, g_other_filter_efficiency=None)]
    metrics, _, _ = _supplementary_evidence_metrics(rows, [], has_matching=True)
    assert metrics["G.target_filter_efficiency"]["value"] is None
    assert metrics["G.target_filter_efficiency"]["null_reason"] == "no_cases_with_positive_keep_rate_and_defined_cer"
    assert metrics["H.pooled_target_coverage_retention_given_f"]["value"] is None


# ---------------------------------------------------------------- (3) candidate extent / budget curve
def _level0(x: float, y: float, w: float, h: float, slide_w: float = 1000.0, slide_h: float = 500.0) -> dict:
    return {"xywh": [x, y, w, h], "cxcywh": [(x + w / 2) / slide_w, (y + h / 2) / slide_h, w / slide_w, h / slide_h]}


def _e_artifact(rois: list[dict]) -> dict:
    return {"tissue_blocks": [{"stains": [{"filename": "WSI", "roi_list": rois}]}]}


def test_slide_dimensions_from_normalized_boxes_with_reference_fallback() -> None:
    case = BracsCase("c", "ADH", [ReferenceROI("c", "wsi", "s", "c:wsi:0", 0, "ADH", _level0(0, 0, 10, 10, 2000, 400), {})], {})
    dims = _slide_dimensions(_e_artifact([{"roi_id": "a", "level0_info": _level0(0, 0, 100, 50)}]), case)
    assert dims["wsi"]["width"] == pytest.approx(1000.0) and dims["wsi"]["height"] == pytest.approx(500.0)
    assert dims["wsi"]["method"].endswith(":E_candidates")
    fallback = _slide_dimensions(_e_artifact([{"roi_id": "a", "level0_info": {"xywh": [0, 0, 1, 1]}}]), case)
    assert fallback["wsi"]["area"] == pytest.approx(2000.0 * 400.0)
    assert fallback["wsi"]["method"].endswith(":bracs_reference_rois")


def test_candidate_area_fraction_and_area_ordered_budget_curve() -> None:
    reference = _target(geometry=box(0, 0, 10, 10))
    predictions = {
        "large": _prediction("large", box(100, 100, 200, 200)),  # area 10000, misses the target
        "mid": _prediction("mid", box(0, 0, 10, 5)),  # area 50, covers half of the target
        "small": _prediction("small", box(0, 5, 10, 10)),  # area 50, covers the other half
    }
    oracle = CoverageOracle(predictions, [reference])
    dims = {"wsi": {"width": 1000.0, "height": 1000.0, "area": 1e6, "method": "test", "relative_spread": 0.0}}
    row = _candidate_budget_diagnostics(set(predictions), predictions, oracle, dims)
    assert row["f_candidate_union_area_level0"] == pytest.approx(10100.0)
    assert row["f_candidate_area_fraction_of_slide"] == pytest.approx(0.0101)
    assert row["f_area_ordered_top1_target_coverage"] == 0.0
    assert row["f_area_ordered_top1_area_fraction_of_slide"] == pytest.approx(0.01)
    assert row["f_area_ordered_top5_target_coverage"] == pytest.approx(1.0)
    assert row["f_area_ordered_top5_insufficient_candidates"] is True
    assert row["f_area_ordered_topall_target_coverage"] == pytest.approx(1.0)
    assert row["f_area_ordered_topall_n"] == 3


def test_candidate_area_fraction_is_null_without_slide_dimensions() -> None:
    predictions = {"p": _prediction("p", box(0, 0, 5, 5))}
    row = _candidate_budget_diagnostics({"p"}, predictions, CoverageOracle(predictions, [_target()]), {})
    assert row["f_candidate_area_fraction_of_slide"] is None
    assert row["f_slide_dimension_method"] == "unavailable"
    assert row["f_area_ordered_topall_target_coverage"] == pytest.approx(0.25)


def test_budget_curve_rows_and_descriptive_labels() -> None:
    rows = [
        _evaluated_row(f_candidate_area_fraction_of_slide=0.1, **{f"f_area_ordered_top{k}_target_coverage": 0.2 for k in ("1", "5", "10", "20", "50", "all")}),
        _evaluated_row(f_candidate_area_fraction_of_slide=None, **{f"f_area_ordered_top{k}_target_coverage": 0.4 for k in ("1", "5", "10", "20", "50", "all")}),
    ]
    metrics, curve, details = _supplementary_evidence_metrics(rows, [], has_matching=False)
    assert [row["k"] for row in curve] == ["1", "5", "10", "20", "50", "all"]
    assert curve[0]["mean_target_coverage"] == pytest.approx(0.3)
    assert "descriptive" in metrics["F.area_ordered_budget_target_coverage_top1"]["aggregation"]
    assert "no_ranking" in metrics["F.area_ordered_budget_target_coverage_topall"]["aggregation"]
    area = metrics["F.candidate_area_fraction_of_slide"]
    assert area["value"] == pytest.approx(0.1) and area["eligible_n"] == 1 and area["total_n"] == 2
    assert "F.candidate_area_fraction_of_slide" in details["descriptive_only_metrics"]


# ---------------------------------------------------------------- (4) Exp-6 score uncertainty
def test_score_uncertainty_entropy_and_margin() -> None:
    uniform = _score_uncertainty({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25})
    assert uniform["entropy"] == pytest.approx(1.0) and uniform["margin"] == pytest.approx(0.0)
    onehot = _score_uncertainty({"A": 1.0, "B": 0.0, "C": 0.0})
    assert onehot["entropy"] == pytest.approx(0.0) and onehot["margin"] == pytest.approx(1.0)
    unnormalized = _score_uncertainty({"A": 3.0, "B": 1.0})
    expected = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)) / math.log(2)
    assert unnormalized["entropy"] == pytest.approx(expected) and unnormalized["margin"] == pytest.approx(0.5)
    assert _score_uncertainty({})["null_reason"] == "missing_score_data"
    assert _score_uncertainty({"A": 1.0})["null_reason"] == "fewer_than_two_scored_options"
    assert _score_uncertainty({"A": -1.0, "B": 2.0})["null_reason"] == "negative_or_zero_score_mass"
    assert _score_uncertainty({"A": -1.0, "B": 2.0})["entropy"] is None


def test_image_attribute_row_carries_uncertainty_fields() -> None:
    label_map = LabelMap.from_document({"criteria_version": "t", "global_aliases": {}, "attribute_aliases": {}})
    rows = _evaluate_image_attribute(
        dataset="golden", image_id="img", case_id=None, case_class="ADH", strata={},
        reference_attrs={"Attribute": ["A"]},
        prediction_roi={
            "visualAttrs": {"Category": {"Attribute": ["A"]}},
            "visualAttrs_info": {"models": {"CONCH": {"Category": {"Attribute": {"prediction": ["A"], "scores": {"A": 0.6, "B": 0.4}}}}}},
        },
        categories={"Attribute": "Category"}, label_map=label_map, options={"Attribute": {"A", "B"}},
    )
    row = rows[0]
    assert row["conch_score_margin_top1_top2"] == pytest.approx(0.2)
    assert row["conch_score_uncertainty_null_reason"] is None
    assert row["plip_score_normalized_entropy"] is None
    assert row["plip_score_uncertainty_null_reason"] == "missing_score_data"


def _field(margin: float | None, hit1: int | None, any_hit: int, entropy: float | None = 0.5) -> dict:
    return {
        "dataset": "golden",
        "conch_score_margin_top1_top2": margin,
        "conch_score_normalized_entropy": entropy if margin is not None else None,
        "conch_score_uncertainty_null_reason": None if margin is not None else "missing_score_data",
        "conch_hit_at_1": hit1,
        "final_output_any_hit": any_hit,
        "plip_score_margin_top1_top2": None,
        "plip_score_normalized_entropy": None,
        "plip_score_uncertainty_null_reason": "missing_score_data",
    }


def test_margin_tertile_stratification_records_cut_points() -> None:
    golden = [
        _field(0.0, 0, 0), _field(0.1, 0, 1), _field(0.2, 1, 1),
        _field(0.3, 1, 1), _field(0.6, 1, 1), _field(0.9, 1, 1),
        _field(None, None, 1),
    ]
    metrics, strata, details = _score_uncertainty_metrics({"golden": golden, "bracs_pseudo": []})
    cuts = details["cut_points"]["D.conch"]
    assert cuts["eligible_fields"] == 6
    assert cuts["q1_3"] == pytest.approx(0.1 + (0.2 - 0.1) * (5 / 3 - 1))
    assert metrics["D.conch_score_margin_top1_top2_mean"]["eligible_n"] == 6
    assert metrics["D.conch_score_margin_top1_top2_mean"]["total_n"] == 7
    assert "descriptive" in metrics["D.conch_score_normalized_entropy_mean"]["aggregation"]
    low = metrics["D.conch_hit_at_1_margin_tertile_low"]
    high = metrics["D.conch_hit_at_1_margin_tertile_high"]
    assert (low["numerator"], low["denominator"]) == (0, 2)
    assert (high["numerator"], high["denominator"]) == (2, 2)
    assert metrics["D.final_output_any_hit_conch_margin_tertile_low"]["value"] == pytest.approx(0.5)
    assert sum(row["n_fields"] for row in strata if row["metric_code"] == "D" and row["model"] == "conch") == 6
    assert details["ineligible_reason_counts"]["D.conch"] == {"missing_score_data": 1}
    # absent model / dataset -> N/A with reason, never 0
    assert metrics["D.plip_hit_at_1_margin_tertile_low"]["value"] is None
    assert metrics["D.plip_hit_at_1_margin_tertile_low"]["null_reason"] == "missing_score_data"
    assert metrics["I.conch_score_normalized_entropy_mean"]["value"] is None
