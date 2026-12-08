from __future__ import annotations

import csv

from evaluation.analysis.fairness_exp123_offline import (
    Variant,
    _class_summary,
    _metric_regression,
    paired_comparison,
    read_typed_csv,
)


def test_typed_csv_preserves_ids_nulls_booleans_and_json(tmp_path) -> None:
    path = tmp_path / "rows.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("case_id", "n_selected_native", "selection_rate_h", "flag", "random_baselines"),
        )
        writer.writeheader()
        writer.writerow(
            {
                "case_id": "00123",
                "n_selected_native": "2",
                "selection_rate_h": "",
                "flag": "False",
                "random_baselines": '{"expected": 0.5}',
            }
        )
    row = read_typed_csv(path)[0]
    assert row["case_id"] == "00123"
    assert row["n_selected_native"] == 2
    assert row["selection_rate_h"] is None
    assert row["flag"] is False
    assert row["random_baselines"] == {"expected": 0.5}


def test_metric_regression_checks_denominators_and_values() -> None:
    expected = {
        "metric": {
            "value": 0.5,
            "numerator": 1,
            "denominator": 2,
            "eligible_n": 2,
            "total_n": 2,
            "null_reason": None,
        }
    }
    assert _metric_regression(expected, expected)["status"] == "PASS"
    changed = {"metric": {**expected["metric"], "denominator": 3}}
    result = _metric_regression(expected, changed)
    assert result["status"] == "FAIL"
    assert result["failures"][0]["field"] == "denominator"


def _variant(name: str, values: tuple[float, float], *, has_matching: bool = True) -> Variant:
    rows = []
    for index, value in enumerate(values):
        row = {
            "case_id": str(index),
            "status": "evaluated",
            "h_case_hit_single_iogt_0.1": value,
            "h_case_hit_single_iogt_0.5": value,
            "coverage_h_target": value,
            "reference_class_concentration": value,
            "n_selected_native": value,
            "h_case_hit_union_iogt_0.5": value,
            "h_top10_case_hit_single_iogt_0.5": value,
            "candidate_retention_g": value if has_matching else None,
        }
        rows.append(row)
    return Variant(
        variant_id=name,
        cohort_id="cohort",
        rows=rows,
        references=[],
        has_matching=has_matching,
        summary={"metrics": {}},
        per_class=[],
        metric_details={},
        source_sha256=name,
    )


def test_paired_comparison_uses_identical_cases_and_case_bootstrap() -> None:
    result = paired_comparison(_variant("left", (1.0, 0.0)), _variant("right", (0.0, 0.0)), repetitions=50, seed=3)
    metric = result["metrics"]["h_case_hit_single_iogt_0.5"]
    assert metric["delta"] == 0.5
    assert metric["paired_n"] == 2
    assert metric["cohort_case_n"] == 2
    assert metric["missing_left_case_ids"] == []


def test_class_summary_keeps_all_rejected_udh_cases() -> None:
    rows = [
        {
            "case_id": str(index),
            "class": "UDH",
            "status": "evaluated",
            "n_f": 10,
            "n_g": 0,
            "n_selected_native": 0,
            "h_case_hit_single_iogt_0.5": 0,
            "h_case_hit_union_iogt_0.5": 0,
            "coverage_h_target": 0.0,
        }
        for index in range(9)
    ]
    udh = next(row for row in _class_summary(rows, has_matching=True) if row["group"] == "UDH")
    assert udh["support"] == 9
    assert udh["g_all_rejected_cases"] == 9
    assert udh["h_case_hit_single_iogt_0_5"] == 0.0
    assert udh["empty_selected_cases"] == 9

