from __future__ import annotations

from collections import Counter

import pytest
from shapely.geometry import box

from evaluation.common.artifacts import is_selected, selection_status
from evaluation.common.gt_loaders import ReferenceROI
from evaluation.common.metric_evidence import (
    CoverageOracle,
    PredictionGeometry,
    ReferenceGeometry,
    _aggregate_evidence_metrics,
    _random_baseline,
)
from evaluation.common.metric_retrieval import _flatten_conditions, _judgment
from evaluation.common.metric_text import _match_multisets, _numeric_value_rows, _numeric_values
from evaluation.common.statistics import paired_bootstrap, prf, safe_ratio
from evaluation.common.io_utils import sha256_text


def test_zero_denominator_is_null() -> None:
    assert safe_ratio(0, 0) == (None, "zero_denominator")


def test_prf_empty_prediction_with_positive_reference_is_zero() -> None:
    assert prf(0, 0, 4) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_occurrence_matching_is_one_to_one_and_uses_taxonomy() -> None:
    gt = [
        {"DxResultCls": "Invasive breast carcinoma of no special type", "DxResultTxt": "IDC"},
        {"DxResultCls": "Invasive breast carcinoma of no special type", "DxResultTxt": "IDC"},
    ]
    prediction = [{"DxResultCls": "Invasive Carcinoma(IC)", "DxResultTxt": "IDC"}]
    matched, unmatched_gt, unmatched_pred, _ = _match_multisets(
        gt,
        prediction,
        "Histologic_Type",
        {"Invasive breast carcinoma of no special type": "Invasive Carcinoma(IC)"},
    )
    assert matched == 1
    assert len(unmatched_gt) == 1
    assert not unmatched_pred


def test_numeric_unit_normalization() -> None:
    assert _numeric_values({"DxResultTxt": "size 1.2 cm"}) == [(12.0, "mm")]
    assert _numeric_values({"DxResultTxt": "size 12 mm"}) == [(12.0, "mm")]


def test_numeric_evaluation_is_independent_of_exact_text_matching() -> None:
    gt = [{"has_numericalData": True, "DxResultCls": "Size", "DxResultTxt": "size 12 mm"}]
    different = _numeric_value_rows(
        case_id="case", hospital="hospital", dx_item="Tumor_Size", gt=gt,
        prediction=[{"DxResultCls": "Size", "DxResultTxt": "size 13 mm"}],
    )
    converted = _numeric_value_rows(
        case_id="case", hospital="hospital", dx_item="Tumor_Size", gt=gt,
        prediction=[{"DxResultCls": "Size", "DxResultTxt": "size 1.2 cm"}],
    )
    missing = _numeric_value_rows(
        case_id="case", hospital="hospital", dx_item="Tumor_Size", gt=gt, prediction=[]
    )
    assert different[0]["status"] == "comparable"
    assert different[0]["absolute_error"] == 1.0
    assert converted[0]["absolute_error"] == 0.0
    assert missing[0]["status"] == "missing_prediction_occurrence"


def test_hash_judgment_primary_fallback_and_missing() -> None:
    text = "Header Content: morphology"
    content = "morphology"
    query = "Histologic_Type:ADH"
    index = {
        ("fallback:" + query, sha256_text(content)): {"grade": 2},
    }
    item, matched_by, _, _ = _judgment(index, query, text)
    assert item == {"grade": 2}
    assert matched_by == "content_only_sha256"
    missing, matched_by, _, _ = _judgment(index, "Histologic_Type:IC", text)
    assert missing is None and matched_by is None


def test_condition_flatten_does_not_fill_missing_options() -> None:
    criteria = {
        "visualAttrs": {
            "Architecture": {
                "Pattern": {"options": ["Solid", "Cribriform"], "conditions": {"Solid": "Must_True"}}
            }
        }
    }
    assert _flatten_conditions(criteria) == {("Architecture", "Pattern", "Solid"): "Must_True"}


def test_multiple_query_events_use_set_or_and_statuses() -> None:
    roi = {
        "selection_history": [
            {"stage": "visual_attributes_matching_filter", "query_id": "q1", "dx_pair_id": "d1", "selected": False, "status": "rejected"},
            {"stage": "visual_attributes_matching_filter", "query_id": "q2", "dx_pair_id": "d1", "selected": True, "status": "selected"},
        ]
    }
    assert is_selected(roi, "visual_attributes_matching_filter", "d1")
    assert selection_status(roi, "visual_attributes_matching_filter", "d1") == "selected"


def _reference() -> ReferenceGeometry:
    ref = ReferenceROI("c", "wsi", "s", "r", 0, "ADH", {}, {})
    return ReferenceGeometry(ref, box(0, 0, 10, 10))


def test_coverage_oracle_exact_union_and_single_hit() -> None:
    predictions = {
        "a": PredictionGeometry("a", "wsi", box(0, 0, 7, 10), 70),
        "b": PredictionGeometry("b", "wsi", box(3, 0, 10, 10), 70),
        "wrong-wsi": PredictionGeometry("wrong-wsi", "other", box(0, 0, 10, 10), 100),
    }
    oracle = CoverageOracle(predictions, [_reference()])
    assert oracle.coverage(["a", "b"]) == 1.0
    assert oracle.single_hit(["a"], 0.5) == 1
    assert oracle.single_hit(["wrong-wsi"], 0.1) == 0


def test_random_baseline_is_reproducible_and_does_not_use_gt_to_sample() -> None:
    predictions = {
        "a": PredictionGeometry("a", "wsi", box(0, 0, 5, 10), 50),
        "b": PredictionGeometry("b", "wsi", box(5, 0, 10, 10), 50),
    }
    oracle = CoverageOracle(predictions, [_reference()])
    kwargs = dict(pool_ids=["a", "b"], budget=1, predictions=predictions, targets=[_reference()], repetitions=20, seed=7, oracle=oracle)
    assert _random_baseline(**kwargs) == _random_baseline(**kwargs)


def test_random_baseline_reports_uncertainty_of_the_mean() -> None:
    predictions = {
        "hit": PredictionGeometry("hit", "wsi", box(0, 0, 10, 10), 100),
        "miss": PredictionGeometry("miss", "wsi", box(20, 0, 30, 10), 100),
    }
    result = _random_baseline(
        pool_ids=["hit", "miss"], budget=1, predictions=predictions, targets=[_reference()],
        repetitions=1000, seed=7,
    )
    low, high = result["hit_mean_ci_95"]["0.5"]
    assert 0.0 < low < high < 1.0
    assert result["hit_mean_mc_se"]["0.5"] > 0.0
    assert "hit_ci_95" not in result


def test_selectivity_is_paired_before_aggregation_and_random_ratio_is_explicit() -> None:
    rows = []
    for case_id, target, other, observed, expected in (
        ("a", 1.0, 0.0, 1, 0.5),
        ("b", 0.0, 1.0, 0, 0.5),
        ("c", 1.0, None, 1, 0.0),
        ("d", None, 0.0, 0, 0.0),
    ):
        row = {
            "case_id": case_id,
            "status": "evaluated",
            "coverage_f_target": 1.0,
            "coverage_f_all": 1.0,
            "coverage_h_target": 1.0,
            "reference_class_concentration": 1.0,
            "selection_rate_h": 1.0,
            "candidate_retention_g": 1.0,
            "cer_g_given_f_target": target,
            "cer_g_given_f_other": other,
        }
        for threshold in (0.1, 0.5):
            row[f"h_case_hit_single_iogt_{threshold}"] = observed
            row[f"h_case_hit_union_iogt_{threshold}"] = observed
        for baseline in ("conditional_random", "system_random", "area_matched_random"):
            row[f"h_{baseline}_hit_mean_0.5"] = expected
            row[f"h_{baseline}_delta_0.5"] = observed - expected
            row[f"h_{baseline}_enrichment_0.5"] = observed / expected if expected else None
        rows.append(row)
    metrics = _aggregate_evidence_metrics(rows, [], has_matching=True)
    assert metrics["G.paired_reference_class_selectivity_delta"]["value"] == 0.0
    assert metrics["G.paired_reference_class_selectivity_delta"]["eligible_n"] == 2
    assert metrics["G.unpaired_macro_mean_difference_target_minus_other"]["value"] == pytest.approx(1 / 3)
    assert metrics["H.conditional_random_aggregate_hit_rate_ratio_iogt_0_5"]["value"] == 2.0


def test_paired_bootstrap_resamples_cases_not_rois() -> None:
    result = paired_bootstrap({"a": 1, "b": 0}, {"a": 0, "b": 0}, repetitions=100, seed=3)
    assert result["paired_n"] == 2
    assert result["delta"] == 0.5

