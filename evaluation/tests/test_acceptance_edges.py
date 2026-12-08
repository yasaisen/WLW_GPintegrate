from __future__ import annotations

import json

import pytest
from shapely.affinity import scale
from shapely.geometry import box

from contracts.runtime import ContractError
from evaluation.common.artifacts import (
    clee_score,
    load_artifact,
    manifest_case_status,
    selection_status,
    validate_clee_crosscheck,
)
from evaluation.common.constants import CONDITION_LABELS
from evaluation.common.geometry import overlap_metrics
from evaluation.common.gt_loaders import ReferenceROI
from evaluation.common.metric_attributes import _evaluate_image_attribute
from evaluation.common.metric_evidence import (
    CoverageOracle,
    PredictionGeometry,
    ReferenceGeometry,
    _hard_integrity_errors,
    _per_class_evidence,
    _random_baseline,
    _topk_diagnostics,
    compare_frameworks,
)
from evaluation.common.io_utils import write_csv
from evaluation.common.label_mapping import LabelMap
from evaluation.common.metric_retrieval import (
    _failed_condition_row,
    _flatten_conditions,
    _ndcg_at_k,
)
from evaluation.common.metric_text import _class_multiset_counts, _match_multisets, _numeric_values
from evaluation.common.reporting import _fraction_axis_limits
from evaluation.common.statistics import confusion_matrix, safe_ratio


def _reference() -> ReferenceGeometry:
    reference = ReferenceROI("c", "wsi", "s", "r", 0, "ADH", {}, {})
    return ReferenceGeometry(reference, box(0, 0, 10, 10))


def _label_map() -> LabelMap:
    return LabelMap.from_document(
        {
            "criteria_version": "test",
            "global_aliases": {},
            "attribute_aliases": {},
        }
    )


def test_overlap_is_invariant_when_both_geometries_use_same_scale() -> None:
    prediction = box(0, 0, 5, 10)
    reference = box(0, 0, 10, 10)
    base = overlap_metrics(prediction, reference)
    transformed = overlap_metrics(
        scale(prediction, xfact=8, yfact=8, origin=(0, 0)),
        scale(reference, xfact=8, yfact=8, origin=(0, 0)),
    )
    assert transformed["iou"] == pytest.approx(base["iou"])
    assert transformed["iogt"] == pytest.approx(base["iogt"])


def test_single_hit_and_union_hit_are_distinct() -> None:
    predictions = {
        "left": PredictionGeometry("left", "wsi", box(0, 0, 5, 10), 50),
        "right": PredictionGeometry("right", "wsi", box(5, 0, 10, 10), 50),
    }
    oracle = CoverageOracle(predictions, [_reference()])
    assert oracle.single_hit(predictions, 0.6) == 0
    assert oracle.coverage(predictions) == 1.0


def test_random_baseline_handles_zero_and_clips_budget_to_candidates() -> None:
    empty = _random_baseline(
        pool_ids=[],
        budget=10,
        predictions={},
        targets=[_reference()],
        repetitions=5,
        seed=1,
    )
    assert empty["budget"] == 0
    assert empty["hit_mean"]["0.5"] == 0.0

    predictions = {"only": PredictionGeometry("only", "wsi", box(0, 0, 10, 10), 100)}
    clipped = _random_baseline(
        pool_ids=["only"],
        budget=10,
        predictions=predictions,
        targets=[_reference()],
        repetitions=5,
        seed=1,
    )
    assert clipped["budget"] == 1
    assert clipped["hit_mean"]["0.5"] == 1.0


def test_g_zero_upstream_coverage_is_undefined_not_epsilon() -> None:
    assert safe_ratio(0, 0) == (None, "zero_denominator")


def test_selection_status_preserves_rejected_and_skipped() -> None:
    rejected = {"selection_history": [{"stage": "filter", "selected": False, "status": "rejected"}]}
    skipped = {"selection_history": [{"stage": "filter", "selected": False, "status": "skipped"}]}
    assert selection_status(rejected, "filter") == "rejected"
    assert selection_status(skipped, "filter") == "skipped"


def test_clee_crosscheck_and_score_use_native_selection_and_layer_zero() -> None:
    roi = {
        "selection_history": [
            {"stage": "clee", "dx_pair_id": "d", "selected": True, "assigned_as_ref": False}
        ],
        "pseudo_DxPair": {
            "0": {"Histologic_Type": {"importance": 0.25}},
            "1": {"Histologic_Type": {"importance": 0.99}},
        },
    }
    assert clee_score(roi) == 0.25
    assert validate_clee_crosscheck(roi, "d") == "clee_selection_assigned_as_ref_mismatch"


def test_clee_score_rejects_boolean_and_nonfinite_values() -> None:
    assert clee_score({"pseudo_DxPair": {"0": {"Histologic_Type": {"importance": True}}}}) is None
    assert clee_score({"pseudo_DxPair": {"0": {"Histologic_Type": {"importance": float("nan")}}}}) is None


def test_incomplete_submitted_scores_make_every_fixed_topk_metric_undefined() -> None:
    predictions = {
        "a": PredictionGeometry("a", "wsi", box(0, 0, 10, 10), 100),
        "b": PredictionGeometry("b", "wsi", box(20, 0, 30, 10), 100),
    }
    i_index = {
        "a": ({}, {"pseudo_DxPair": {"0": {"Histologic_Type": {"importance": 0.8}}}}),
        "b": ({}, {"pseudo_DxPair": {}}),
    }
    targets = [_reference()]
    result = _topk_diagnostics(
        submitted_ids={"a", "b"}, native_selected_ids={"a"}, i_index=i_index,
        predictions=predictions, target_references=targets, oracle=CoverageOracle(predictions, targets),
    )
    assert result["topk_score_status"] == "incomplete_score_data"
    assert result["n_clee_layer0_missing_or_invalid_scores"] == 1
    for k in (1, 3, 5, 10):
        assert result[f"h_top{k}_n"] is None
        assert result[f"h_top{k}_case_hit_single_iogt_0.5"] is None
        assert result[f"h_top{k}_target_coverage"] is None


def test_hard_stage_integrity_violation_is_detected() -> None:
    index = {"a": ({}, {})}
    errors = _hard_integrity_errors(
        e_index=index, h_index=index, i_index=index, target_dx_id="d",
        has_matching=True, g_ids=set(), h_ids={"a"},
    )
    assert "H_not_subset_of_G" in errors


def test_report_occurrence_same_class_but_different_text_does_not_match() -> None:
    gt = [{"DxResultCls": "Margin", "DxResultTxt": "positive"}]
    prediction = [{"DxResultCls": "Margin", "DxResultTxt": "negative"}]
    matched, unmatched_gt, unmatched_prediction, _ = _match_multisets(
        gt, prediction, "Margin_Status", {}
    )
    assert matched == 0
    assert unmatched_gt == [0]
    assert unmatched_prediction == [0]


def test_histologic_class_match_is_distinct_from_exact_text_match() -> None:
    gt = [{"DxResultCls": "Invasive Carcinoma(IC)", "DxResultTxt": "ductal carcinoma"}]
    prediction = [{"DxResultCls": "Invasive Carcinoma(IC)", "DxResultTxt": "invasive carcinoma"}]
    exact, _, _, _ = _match_multisets(gt, prediction, "Histologic_Type", {})
    assert exact == 0
    assert _class_multiset_counts(gt, prediction, "Histologic_Type", {}) == (1, 0, 0)


def test_numeric_normalization_preserves_unitless_and_equates_cm_mm() -> None:
    assert _numeric_values({"DxResultTxt": "1.2 cm"}) == [(12.0, "mm")]
    assert _numeric_values({"DxResultTxt": "12 mm"}) == [(12.0, "mm")]
    assert _numeric_values({"DxResultTxt": "12"}) == [(12.0, None)]


def test_ndcg_zero_idcg_and_incomplete_judgments_are_undefined() -> None:
    assert _ndcg_at_k([0, 0, 0], [0, 0, 0], 3) is None
    assert _ndcg_at_k([2, None, 0], [2, 1, 0], 3) is None
    assert _ndcg_at_k([2, 1, 0], [2, 1, 0], 3) == pytest.approx(1.0)


def test_condition_labels_keep_all_six_classes_distinct() -> None:
    pairs = list(zip(CONDITION_LABELS, CONDITION_LABELS))
    matrix = confusion_matrix(CONDITION_LABELS, pairs)
    assert matrix["labels"] == list(CONDITION_LABELS)
    assert sum(matrix["matrix"][index][index] for index in range(6)) == 6
    assert CONDITION_LABELS.index("Negligible") != CONDITION_LABELS.index("Not_Mentioned")
    assert CONDITION_LABELS.index("Low_Possibly_True") != CONDITION_LABELS.index("Must_False")


def test_missing_condition_options_are_not_imputed_and_failures_score_zero() -> None:
    flattened = _flatten_conditions(
        {
            "visualAttrs": {
                "Category": {
                    "Attribute": {
                        "options": ["one", "two"],
                        "conditions": {"one": "Must_True"},
                    }
                }
            }
        }
    )
    assert ("Category", "Attribute", "two") not in flattened
    failure = _failed_condition_row(5, "DCIS", "generation_failed")
    assert failure["status"] == "failed"
    assert failure["exact_accuracy"] == 0.0
    assert failure["informative_f1"] == 0.0


def test_sparse_multilabel_attribute_and_missing_scores() -> None:
    rows = _evaluate_image_attribute(
        dataset="golden",
        image_id="image",
        case_id=None,
        case_class="ADH",
        strata={},
        reference_attrs={"Attribute": ["A", "B"]},
        prediction_roi={
            "visualAttrs": {"Category": {"Attribute": ["A"]}},
            "visualAttrs_info": {},
        },
        categories={"Attribute": "Category"},
        label_map=_label_map(),
        options={"Attribute": {"A", "B"}},
    )
    assert len(rows) == 1
    assert rows[0]["recall"] == 0.5
    assert rows[0]["f1"] == pytest.approx(2 / 3)
    assert rows[0]["consensus_any_hit"] == 1
    assert rows[0]["consensus_top1_hit"] is None
    assert rows[0]["plip_hit_at_3"] is None
    assert rows[0]["conch_hit_at_3"] is None


def test_single_model_attribute_is_not_reported_as_consensus_or_model_agreement() -> None:
    rows = _evaluate_image_attribute(
        dataset="golden",
        image_id="image",
        case_id=None,
        case_class="ADH",
        strata={},
        reference_attrs={"Attribute": ["A"]},
        prediction_roi={
            "visualAttrs": {"Category": {"Attribute": ["A"]}},
            "visualAttrs_info": {
                "models": {
                    "CONCH": {
                        "Category": {
                            "Attribute": {
                                "prediction": ["A"],
                                "scores": {"A": 0.9, "B": 0.1},
                            }
                        }
                    }
                }
            },
        },
        categories={"Attribute": "Category"},
        label_map=_label_map(),
        options={"Attribute": {"A", "B"}},
        consensus_available=False,
    )
    assert rows[0]["final_output_any_hit"] == 1
    assert rows[0]["consensus_any_hit"] is None
    assert rows[0]["plip_abstention"] is None
    assert rows[0]["conch_abstention"] is False
    assert rows[0]["plip_conch_agree"] is None


def test_attribute_missing_prediction_unable_to_confirm_and_unsupported() -> None:
    missing = _evaluate_image_attribute(
        dataset="bracs_pseudo",
        image_id="roi",
        case_id="case",
        case_class="ADH",
        strata={},
        reference_attrs={"Attribute": "A"},
        prediction_roi=None,
        categories={"Attribute": "Category"},
        label_map=_label_map(),
        options={"Attribute": {"A"}},
    )
    assert missing[0]["status"] == "missing_prediction"

    unable = _evaluate_image_attribute(
        dataset="bracs_pseudo",
        image_id="roi",
        case_id="case",
        case_class="ADH",
        strata={},
        reference_attrs={"Attribute": "A"},
        prediction_roi={"visualAttrs": {"Category": {"Attribute": "Unable to confirm"}}},
        categories={"Attribute": "Category"},
        label_map=_label_map(),
        options={"Attribute": {"A", "Unable to confirm"}},
    )
    assert unable[0]["unable_to_confirm"] is True
    assert unable[0]["f1"] == 0.0

    unverified = _evaluate_image_attribute(
        dataset="bracs_pseudo",
        image_id="roi",
        case_id="case",
        case_class="ADH",
        strata={},
        reference_attrs={"Attribute": "Unable to confirm"},
        prediction_roi={"visualAttrs": {"Category": {"Attribute": "Unable to confirm"}}},
        categories={"Attribute": "Category"},
        label_map=_label_map(),
        options={"Attribute": {"A", "Unable to confirm"}},
    )
    assert unverified[0]["status"] == "reference_unverified"
    assert "f1" not in unverified[0]

    unsupported = _evaluate_image_attribute(
        dataset="golden",
        image_id="image",
        case_id=None,
        case_class="ADH",
        strata={},
        reference_attrs={"UnknownAttribute": "A"},
        prediction_roi={"visualAttrs": {}},
        categories={},
        label_map=_label_map(),
        options={"UnknownAttribute": {"A"}},
    )
    assert unsupported[0]["status"] == "unsupported"


def test_per_class_keeps_seven_classes_and_five_class_subset() -> None:
    rows = [
        {
            "class": class_name,
            "status": "evaluated",
            "coverage_f_target": 1.0,
            "coverage_h_target": 1.0,
            "reference_class_concentration": 1.0,
            "selection_rate_h": 1.0,
            "h_case_hit_single_iogt_0.5": 1,
            "n_selected_native": 1,
        }
        for class_name in ("N", "PB", "UDH", "FEA", "ADH", "DCIS", "IC")
    ]
    grouped = _per_class_evidence(rows, has_matching=False)
    assert len(grouped) == 8
    assert grouped[-1]["group"] == "five_class_subset"
    assert grouped[-1]["support"] == 5


def test_hpc_partial_completion_is_not_promoted_to_completed(tmp_path) -> None:
    (tmp_path / "run_manifest.json").write_text(
        json.dumps({"passed_cases": [{"case_id": "a"}, {"case_id": "b"}]}),
        encoding="utf-8",
    )
    (tmp_path / "E_run_manifest.json").write_text(
        json.dumps({"completed_cases": [{"case_id": "a"}]}),
        encoding="utf-8",
    )
    statuses, _ = manifest_case_status(tmp_path, require_hpc=True)
    assert statuses == {"a": "completed", "b": "failed"}


def test_artifact_loader_performs_contract_validation(tmp_path) -> None:
    path = tmp_path / "D_dx_pairs.json"
    path.write_text(json.dumps({"contract": "D.DxPairs", "payload": {}}), encoding="utf-8")
    with pytest.raises(ContractError):
        load_artifact(path, "D.DxPairs")


def test_fraction_axis_includes_negative_deltas_and_zero_baseline() -> None:
    low, high = _fraction_axis_limits([-0.25, 0.5])
    assert low < -0.25
    assert high > 0.5
    assert low < 0 < high


def test_framework_comparison_reports_submitted_score_and_native_identity(tmp_path) -> None:
    row = {
        "case_id": "case",
        "h_case_hit_single_iogt_0.1": 1,
        "h_case_hit_single_iogt_0.5": 1,
        "coverage_h_target": 0.5,
        "reference_class_concentration": 0.75,
        "n_selected_native": 2,
        "submitted_roi_ids_hash": "submitted",
        "clee_layer0_score_hash": "scores",
        "native_selected_roi_ids_hash": "native",
    }
    directories = {}
    for experiment in ("Exp-2", "Exp-3"):
        directory = tmp_path / experiment
        directory.mkdir()
        write_csv(directory / "per_case.csv", [row])
        directories[experiment] = directory
    comparison = compare_frameworks(directories, bootstrap_repetitions=10)
    checks = comparison["artifact_identity_checks"]["Exp-2_vs_Exp-3"]
    assert checks["paired_n"] == 1
    for field in (
        "submitted_roi_ids_hash", "clee_layer0_score_hash", "native_selected_roi_ids_hash"
    ):
        assert checks[field]["match_n"] == 1
        assert checks[field]["mismatch_n"] == 0
