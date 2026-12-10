"""Regression tests for the 2026-12-09 closing audit fixes."""

from __future__ import annotations

from evaluation.common.artifacts import is_selected, selection_events
from evaluation.common.metric_text import _numeric_values


def _values(text: str) -> list[tuple[float, str | None]]:
    return _numeric_values({"DxResultTxt": text})


def test_numeric_dimensions_share_trailing_unit() -> None:
    assert _values("1.5x1.2 cm") == [(15.0, "mm"), (12.0, "mm")]
    assert _values("0.8cmx0.5cm") == [(8.0, "mm"), (5.0, "mm")]
    assert _values("2.1 × 1.0 × 0.4 cm") == [(21.0, "mm"), (10.0, "mm"), (4.0, "mm")]


def test_numeric_ignores_digits_inside_identifiers() -> None:
    assert _values("Ki-67: 20%") == [(20.0, "%")]
    assert _values("pT1c N0") == []
    assert _values("12 mm") == [(12.0, "mm")]
    assert _values("1.2 cm") == [(12.0, "mm")]


def test_events_of_another_dx_pair_never_count_for_the_target() -> None:
    roi = {
        "selection_history": [
            {"stage": "visual_attributes_matching_filter", "dx_pair_id": "dx-other", "selected": True, "status": "selected"},
        ]
    }
    assert selection_events(roi, "visual_attributes_matching_filter", "dx-target") == []
    assert not is_selected(roi, "visual_attributes_matching_filter", "dx-target")
    bridge = {"selection_history": [{"stage": "visual_attributes_matching_filter", "selected": True, "status": "selected"}]}
    assert is_selected(bridge, "visual_attributes_matching_filter", "dx-target")


def test_stage_attribution_reports_first_losing_stage() -> None:
    from evaluation.common.metric_evidence import _stage_attribution

    def ref(cls, f, g, h):
        return {"reference_class": cls, "coverage_f": f, "coverage_g": g, "coverage_h": h}

    assert _stage_attribution([ref("IC", 0.0, 0.0, 0.0), ref("N", 1.0, 1.0, 1.0)], "IC", 0.1, True) == "f_miss"
    assert _stage_attribution([ref("IC", 0.8, 0.0, 0.0)], "IC", 0.1, True) == "g_drop"
    assert _stage_attribution([ref("IC", 0.8, 0.8, 0.05)], "IC", 0.1, True) == "h_miss"
    assert _stage_attribution([ref("IC", 0.8, 0.8, 0.6)], "IC", 0.5, True) == "hit"
    # CE (no matching stage) never reports g_drop
    assert _stage_attribution([ref("IC", 0.8, 0.0, 0.0)], "IC", 0.1, False) == "h_miss"


def test_exp7_policies_follow_their_definitions() -> None:
    from evaluation.common.metric_policy import POLICIES

    criteria = {"visualAttrs": {"C": {
        "A": {"conditions": {"req": "Must_True", "pos": "High_Possibly_True"}},
        "B": {"conditions": {"bad": "Must_False", "ok": "Low_Possibly_True"}},
    }}}
    positive_and_forbidden = {"C": {"A": ["pos"], "B": ["bad"]}}
    all_must = {"C": {"A": ["req"], "B": ["ok"]}}
    neutral = {"C": {"A": ["Unable to confirm"], "B": ["Unable to confirm"]}}
    assert POLICIES["any_positive_condition_hit"](positive_and_forbidden, criteria)
    assert POLICIES["positive_non_null_condition_hit"](positive_and_forbidden, criteria)
    assert not POLICIES["positive_hit_and_no_must_false"](positive_and_forbidden, criteria)
    assert not POLICIES["strict_must_true_and_must_false"](positive_and_forbidden, criteria)
    assert POLICIES["strict_must_true_and_must_false"](all_must, criteria)
    assert not POLICIES["any_positive_condition_hit"](neutral, criteria)
    assert POLICIES["no_filter"](neutral, criteria)
    # null (exclusion-type) options only count for Normal(N) criteria
    null_criteria = {"DxResult": "Invasive Carcinoma(IC)", "visualAttrs": {"Special_Features": {
        "Necrosis": {"conditions": {"Absent": "Must_True", "Comedonecrosis": "High_Possibly_True"}}}}}
    only_null = {"Special_Features": {"Necrosis": ["Absent"]}}
    assert POLICIES["any_positive_condition_hit"](only_null, null_criteria)
    assert not POLICIES["positive_non_null_condition_hit"](only_null, null_criteria)
    assert POLICIES["positive_non_null_condition_hit"](only_null, {**null_criteria, "DxResult": "Normal(N)"})
    # (b)/(c): normal but non-null options (Fibrofatty stroma) do not select under (b); (c) needs MT/HPT
    stroma = {"DxResult": "Invasive Carcinoma(IC)", "visualAttrs": {"Special_Features": {"Stromal_Characteristics": {"conditions": {
        "Fibrofatty/Loose Intralobular": "Low_Possibly_True", "Desmoplastic/Fibrotic": "High_Possibly_True"}}}}}
    fibrofatty = {"Special_Features": {"Stromal_Characteristics": ["Fibrofatty/Loose Intralobular"]}}
    desmoplastic = {"Special_Features": {"Stromal_Characteristics": ["Desmoplastic/Fibrotic"]}}
    assert POLICIES["positive_non_null_condition_hit"](fibrofatty, stroma)
    assert not POLICIES["positive_non_normal_condition_hit"](fibrofatty, stroma)
    assert not POLICIES["tiered_normal_condition_hit"](fibrofatty, stroma)
    hpt_normal = {**stroma, "visualAttrs": {"Special_Features": {"Stromal_Characteristics": {"conditions": {
        "Fibrofatty/Loose Intralobular": "High_Possibly_True"}}}}}
    assert POLICIES["tiered_normal_condition_hit"](fibrofatty, hpt_normal)
    assert not POLICIES["positive_non_normal_condition_hit"](fibrofatty, hpt_normal)
    for name in ("positive_non_normal_condition_hit", "tiered_normal_condition_hit"):
        assert POLICIES[name](desmoplastic, stroma)
        assert POLICIES[name](fibrofatty, {**stroma, "DxResult": "Normal(N)"})


def test_nontrivial_hit_at_k_excludes_fields_with_at_most_k_options() -> None:
    from evaluation.common.label_mapping import LabelMap
    from evaluation.common.metric_attributes import _evaluate_image_attribute

    def roi(scores):
        return {
            "visualAttrs": {"Special_Features": {"Apical_Snout": [max(scores, key=scores.get)]}},
            "visualAttrs_info": {"models": {"CONCH": {"Special_Features": {"Apical_Snout": {
                "prediction": [max(scores, key=scores.get)], "scores": scores}}}}},
        }

    options = {("Special_Features", "Apical_Snout"): {"Absent", "Present", "Unable to confirm"}}
    from evaluation.common.label_mapping import EMPTY_LABEL_MAP

    label_map = LabelMap.from_document(EMPTY_LABEL_MAP)
    rows = _evaluate_image_attribute(
        dataset="golden", image_id="img", case_id=None, case_class="UDH", strata={},
        reference_attrs={"Apical_Snout": ["Present"]},
        prediction_roi=roi({"Absent": 0.5, "Unable to confirm": 0.3, "Present": 0.2}),
        categories={"Apical_Snout": "Special_Features"}, label_map=label_map, options=options,
        consensus_available=False,
    )
    row = rows[0]
    assert row["conch_hit_at_3"] == 1
    assert row["conch_hit_at_3_nontrivial"] is None
    assert row["conch_hit_at_2"] == 0
    assert row["conch_hit_at_2_nontrivial"] == 0


def test_local_clee_run_needs_no_hpc_manifest(tmp_path) -> None:
    import json

    import pytest

    from evaluation.common.artifacts import manifest_case_status

    (tmp_path / "run_manifest.json").write_text(json.dumps({"completed_cases": [{"case_id": "1"}]}), encoding="utf-8")
    assert manifest_case_status(tmp_path, require_hpc=True)[0] == {"1": "completed"}
    (tmp_path / "run_manifest.json").write_text(json.dumps({"passed_cases": [{"case_id": "1"}]}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        manifest_case_status(tmp_path, require_hpc=True)


def test_clee_run_mode_marks_local_single_gpu_runs_provisional(tmp_path) -> None:
    import json

    from evaluation.common.artifacts import clee_run_mode

    local = {"clee_configuration": {"effective_max_roi_dxitem_inputs_per_forward": 8,
                                    "effective_pp_num_gpus": 1, "effective_attention_implementation": "sdpa"}}
    (tmp_path / "run_manifest.json").write_text(json.dumps(local), encoding="utf-8")
    mode = clee_run_mode(tmp_path)
    assert mode["source"] == "local_run_manifest" and mode["provisional"]
    hpc = {"max_roi_dxitem_inputs_per_forward": 500, "pp_num_gpus": 4, "attention_implementation": "flash_attention_3"}
    (tmp_path / "E_run_manifest.json").write_text(json.dumps(hpc), encoding="utf-8")
    mode = clee_run_mode(tmp_path)
    assert mode["source"] == "hpc_e_manifest" and not mode["provisional"]
