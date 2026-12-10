from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

from .artifacts import load_artifact, single_case
from .gt_loaders import load_report_reference
from .io_utils import load_json, metric_record
from .statistics import finite_mean, prf

# A number must not continue an identifier/number ("Ki-67", "pT1c", "1.2"), except after a
# dimension separator ("1.5x1.2 cm", "0.8cm×0.5cm").
_NUMBER_UNIT = re.compile(
    r"(?:(?<=[x×X*])|(?<![\w.\-+]))(\d+(?:\.\d+)?)\s*(mm|cm|%|毫米|公分)?(?!(?![x×X*])[\w.])",
    re.IGNORECASE,
)
_DIMENSION_SEPARATOR = re.compile(r"^\s*[x×X*]\s*$")


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.casefold().strip()
    text = re.sub(r"[\s\u3000]+", " ", text)
    text = re.sub(r"\s*([,;:/()\[\]])\s*", r"\1", text)
    return text.strip(" .;,:")


def _occurrences(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, list):
        result: list[dict[str, Any]] = []
        for item in value:
            result.extend(_occurrences(item))
        return result
    if isinstance(value, Mapping):
        if not value:
            return []
        return [dict(value)]
    return [{"DxResultTxt": value, "DxResultCls": value}]


def _normalized_occurrence(
    dx_item: str, occurrence: Mapping[str, Any], taxonomy: Mapping[str, str]
) -> tuple[str, str, str]:
    raw_cls = occurrence.get("DxResultCls")
    if dx_item == "Histologic_Type" and isinstance(raw_cls, str) and raw_cls in taxonomy:
        raw_cls = taxonomy[str(raw_cls)]
    cls = normalize_text(raw_cls)
    text = normalize_text(occurrence.get("DxResultTxt"))
    if dx_item == "Histologic_Type":
        # Histologic_Type is already canonicalized by the pipeline contract. Preserve the text
        # component for exact DxPair matching while allowing missing raw text.
        cls = normalize_text(raw_cls or occurrence.get("DxResultTxt"))
    return dx_item, cls, text


def _numeric_values(occurrence: Mapping[str, Any]) -> list[tuple[float, str | None]]:
    source = occurrence.get("DxResultTxt") or occurrence.get("DxResultRawTxt") or ""
    text = str(source)
    matches = list(_NUMBER_UNIT.finditer(text))
    raw: list[tuple[float, str | None]] = [
        (float(match.group(1)), match.group(2).casefold() if match.group(2) else None) for match in matches
    ]
    # "1.5 x 1.2 cm": a unitless dimension shares the unit of the next dimension of the same expression.
    for index in range(len(raw) - 2, -1, -1):
        between = text[matches[index].end():matches[index + 1].start()]
        if raw[index][1] is None and raw[index + 1][1] is not None and _DIMENSION_SEPARATOR.match(between):
            raw[index] = (raw[index][0], raw[index + 1][1])
    result: list[tuple[float, str | None]] = []
    for value, unit in raw:
        if unit in {"cm", "公分"}:
            value *= 10.0
            unit = "mm"
        elif unit in {"毫米"}:
            unit = "mm"
        result.append((value, unit))
    return result


def _numeric_template(occurrence: Mapping[str, Any]) -> str:
    source = occurrence.get("DxResultTxt") or occurrence.get("DxResultRawTxt") or ""
    return normalize_text(_NUMBER_UNIT.sub(" <number> ", str(source)))


def _numeric_identifier(occurrence: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        normalize_text(occurrence.get("DxResultCls")),
        normalize_text(occurrence.get("target")),
        normalize_text(occurrence.get("referenceBlock")),
        _numeric_template(occurrence),
    )


def _numeric_pair_cost(
    gt: Mapping[str, Any], prediction: Mapping[str, Any], *, unique_pair: bool
) -> int | None:
    left = _numeric_identifier(gt)
    right = _numeric_identifier(prediction)
    comparable = [(a, b) for a, b in zip(left, right) if a and b]
    matches = sum(a == b for a, b in comparable)
    if not unique_pair and matches == 0:
        return None
    return sum(a != b for a, b in comparable) + (0 if matches else 10)


def _match_numeric_occurrences(
    gt: list[dict[str, Any]], prediction: list[dict[str, Any]]
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """One-to-one numeric pairing using only non-numeric identifiers."""

    gt_indices = [
        index
        for index, occurrence in enumerate(gt)
        if occurrence.get("has_numericalData") is True and _numeric_values(occurrence)
    ]
    pred_indices = [index for index, occurrence in enumerate(prediction) if _numeric_values(occurrence)]
    unique_pair = len(gt_indices) == 1 and len(pred_indices) == 1

    @lru_cache(maxsize=None)
    def solve(position: int, remaining: tuple[int, ...]) -> tuple[int, int, tuple[tuple[int, int], ...]]:
        if position >= len(gt_indices):
            return 0, 0, ()
        gt_index = gt_indices[position]
        best = solve(position + 1, remaining)
        for pred_index in remaining:
            cost = _numeric_pair_cost(gt[gt_index], prediction[pred_index], unique_pair=unique_pair)
            if cost is None:
                continue
            next_remaining = tuple(index for index in remaining if index != pred_index)
            paired_n, total_cost, pairs = solve(position + 1, next_remaining)
            candidate = (paired_n + 1, total_cost + cost, ((gt_index, pred_index), *pairs))
            if candidate[0] > best[0] or (candidate[0] == best[0] and candidate[1:] < best[1:]):
                best = candidate
        return best

    _, _, raw_pairs = solve(0, tuple(pred_indices))
    pairs = sorted(raw_pairs)
    matched_gt = {left for left, _ in pairs}
    matched_prediction = {right for _, right in pairs}
    return (
        pairs,
        [index for index in gt_indices if index not in matched_gt],
        [index for index in pred_indices if index not in matched_prediction],
    )


def _numeric_value_rows(
    *,
    case_id: str,
    hospital: str,
    dx_item: str,
    gt: list[dict[str, Any]],
    prediction: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    pairs, unmatched_gt, unmatched_prediction = _match_numeric_occurrences(gt, prediction)
    rows: list[dict[str, Any]] = []
    for gt_index, pred_index in pairs:
        gt_values = _numeric_values(gt[gt_index])
        pred_values = _numeric_values(prediction[pred_index])
        width = max(len(gt_values), len(pred_values))
        for value_index in range(width):
            base = {
                "case_id": case_id,
                "hospital": hospital,
                "dx_item": dx_item,
                "gt_occurrence_index": gt_index,
                "prediction_occurrence_index": pred_index,
                "value_index": value_index,
            }
            if value_index >= len(gt_values):
                pred_value, pred_unit = pred_values[value_index]
                rows.append({**base, "status": "unpaired_prediction_value", "prediction_value_normalized": pred_value, "prediction_unit": pred_unit})
                continue
            gt_value, gt_unit = gt_values[value_index]
            if value_index >= len(pred_values):
                rows.append({**base, "status": "missing_prediction_value", "gt_value_normalized": gt_value, "gt_unit": gt_unit})
                continue
            pred_value, pred_unit = pred_values[value_index]
            if gt_unit != pred_unit:
                rows.append(
                    {
                        **base,
                        "status": "unit_mismatch",
                        "gt_value_normalized": gt_value,
                        "prediction_value_normalized": pred_value,
                        "gt_unit": gt_unit,
                        "prediction_unit": pred_unit,
                        "unit_dimension_correct": False,
                    }
                )
                continue
            rows.append(
                {
                    **base,
                    "status": "comparable",
                    "dimension": gt_unit or "unitless",
                    "gt_value_normalized": gt_value,
                    "prediction_value_normalized": pred_value,
                    "gt_unit": gt_unit,
                    "prediction_unit": pred_unit,
                    "unit_dimension_correct": True,
                    "absolute_error": abs(gt_value - pred_value),
                    "value_exact": gt_value == pred_value,
                }
            )
    for gt_index in unmatched_gt:
        for value_index, (gt_value, gt_unit) in enumerate(_numeric_values(gt[gt_index])):
            rows.append(
                {
                    "case_id": case_id,
                    "hospital": hospital,
                    "dx_item": dx_item,
                    "gt_occurrence_index": gt_index,
                    "prediction_occurrence_index": None,
                    "value_index": value_index,
                    "status": "missing_prediction_occurrence",
                    "gt_value_normalized": gt_value,
                    "gt_unit": gt_unit,
                }
            )
    for pred_index in unmatched_prediction:
        for value_index, (pred_value, pred_unit) in enumerate(_numeric_values(prediction[pred_index])):
            rows.append(
                {
                    "case_id": case_id,
                    "hospital": hospital,
                    "dx_item": dx_item,
                    "gt_occurrence_index": None,
                    "prediction_occurrence_index": pred_index,
                    "value_index": value_index,
                    "status": "unpaired_prediction_occurrence",
                    "prediction_value_normalized": pred_value,
                    "prediction_unit": pred_unit,
                }
            )
    return rows


def _class_multiset_counts(
    gt: list[dict[str, Any]], prediction: list[dict[str, Any]], dx_item: str, taxonomy: Mapping[str, str]
) -> tuple[int, int, int]:
    def normalized_class(occurrence: Mapping[str, Any]) -> str:
        raw = occurrence.get("DxResultCls") or occurrence.get("DxResultTxt")
        if dx_item == "Histologic_Type" and isinstance(raw, str) and raw in taxonomy:
            raw = taxonomy[str(raw)]
        return normalize_text(raw)

    gt_counts = Counter(normalized_class(item) for item in gt)
    pred_counts = Counter(normalized_class(item) for item in prediction)
    tp = sum(min(count, pred_counts[label]) for label, count in gt_counts.items())
    return tp, sum(pred_counts.values()) - tp, sum(gt_counts.values()) - tp


def _match_multisets(
    gt: list[dict[str, Any]], prediction: list[dict[str, Any]], dx_item: str, taxonomy: Mapping[str, str]
) -> tuple[int, list[int], list[int], list[dict[str, Any]]]:
    gt_keys = [_normalized_occurrence(dx_item, item, taxonomy) for item in gt]
    pred_keys = [_normalized_occurrence(dx_item, item, taxonomy) for item in prediction]
    unused = set(range(len(prediction)))
    matched_gt: list[int] = []
    matches: list[dict[str, Any]] = []
    for gt_index, key in enumerate(gt_keys):
        pred_index = next((idx for idx in sorted(unused) if pred_keys[idx] == key), None)
        if pred_index is None:
            continue
        unused.remove(pred_index)
        matched_gt.append(gt_index)
        matches.append(
            {
                "dx_item": dx_item,
                "gt_index": gt_index,
                "prediction_index": pred_index,
                "normalized_key": list(key),
                "gt_numeric": _numeric_values(gt[gt_index]),
                "prediction_numeric": _numeric_values(prediction[pred_index]),
            }
        )
    unmatched_gt = [index for index in range(len(gt)) if index not in matched_gt]
    return len(matches), unmatched_gt, sorted(unused), matches


def evaluate_report_decomposition(
    run_root: str | Path,
    report_reference: str | Path,
    mapping_table: str | Path,
) -> dict[str, Any]:
    taxonomy_document = load_json(mapping_table)
    taxonomy = taxonomy_document.get("Histologic_Type_mappingTable_from_report", {})
    references = load_report_reference(report_reference)
    case_dirs = {path.name: path for path in (Path(run_root) / "cases").iterdir() if path.is_dir()}
    per_case: list[dict[str, Any]] = []
    occurrence_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    item_counts: dict[str, Counter[str]] = defaultdict(Counter)
    hospital_counts: dict[str, Counter[str]] = defaultdict(Counter)
    numeric_rows: list[dict[str, Any]] = []

    for reference in references:
        case_id = str(reference.get("case_id"))
        hospital = str(reference.get("hospital") or "unknown")
        prediction_path = case_dirs.get(case_id, Path()) / "D_dx_pairs.json" if case_id in case_dirs else None
        gt_items = reference.get("structured_report", {}).get("DxItems", {})
        if prediction_path is None or not prediction_path.is_file():
            errors.append({"case_id": case_id, "status": "failed", "reason": "missing_prediction_artifact"})
            pred_items: Mapping[str, Any] = {}
            status = "failed"
        else:
            try:
                prediction = load_artifact(prediction_path, "D.DxPairs")
                pred_items = single_case(prediction).get("structured_report", {}).get("DxItems", {})
                status = "evaluated"
            except Exception as exc:  # keep a complete cohort accounting
                pred_items = {}
                status = "invalid_artifact"
                errors.append({"case_id": case_id, "status": status, "reason": str(exc)})

        gt_presence = {name for name, value in gt_items.items() if _occurrences(value)}
        pred_presence = {name for name, value in pred_items.items() if _occurrences(value)}
        presence_tp = len(gt_presence & pred_presence)
        presence_fp = len(pred_presence - gt_presence)
        presence_fn = len(gt_presence - pred_presence)

        pair_tp = pair_fp = pair_fn = 0
        exact = True
        core_exact: bool | None = None
        histologic_class_tp = histologic_class_fp = histologic_class_fn = 0
        unmatched_fields: list[str] = []
        for dx_item in sorted(gt_presence | pred_presence):
            gt_occ = _occurrences(gt_items.get(dx_item))
            pred_occ = _occurrences(pred_items.get(dx_item))
            matched, unmatched_gt, unmatched_pred, matches = _match_multisets(gt_occ, pred_occ, dx_item, taxonomy)
            tp, fp, fn = matched, len(unmatched_pred), len(unmatched_gt)
            pair_tp += tp
            pair_fp += fp
            pair_fn += fn
            item_counts[dx_item].update(tp=tp, fp=fp, fn=fn, support=len(gt_occ), cases=1)
            hospital_counts[hospital].update(tp=tp, fp=fp, fn=fn, cases=1)
            field_exact = fp == 0 and fn == 0
            exact = exact and field_exact
            if dx_item == "Histologic_Type":
                core_exact = field_exact
                histologic_class_tp, histologic_class_fp, histologic_class_fn = _class_multiset_counts(
                    gt_occ, pred_occ, dx_item, taxonomy
                )
            if not field_exact:
                unmatched_fields.append(dx_item)
            for match in matches:
                match.update({"case_id": case_id, "hospital": hospital})
                occurrence_rows.append(match)
            numeric_rows.extend(
                _numeric_value_rows(
                    case_id=case_id,
                    hospital=hospital,
                    dx_item=dx_item,
                    gt=gt_occ,
                    prediction=pred_occ,
                )
            )
            for index in unmatched_gt:
                occurrence_rows.append(
                    {"case_id": case_id, "hospital": hospital, "dx_item": dx_item, "status": "unmatched_gt", "gt_index": index}
                )
            for index in unmatched_pred:
                occurrence_rows.append(
                    {"case_id": case_id, "hospital": hospital, "dx_item": dx_item, "status": "unmatched_prediction", "prediction_index": index}
                )

        row = {
            "case_id": case_id,
            "hospital": hospital,
            "status": status,
            "gt_dxitem_count": len(gt_presence),
            "prediction_dxitem_count": len(pred_presence),
            "presence_tp": presence_tp,
            "presence_fp": presence_fp,
            "presence_fn": presence_fn,
            "dxpair_tp": pair_tp,
            "dxpair_fp": pair_fp,
            "dxpair_fn": pair_fn,
            "dxpair_exact": exact,
            "histologic_type_dxpair_exact": core_exact,
            "histologic_type_class_tp": histologic_class_tp,
            "histologic_type_class_fp": histologic_class_fp,
            "histologic_type_class_fn": histologic_class_fn,
            "histologic_type_class_exact": (
                histologic_class_fp == 0 and histologic_class_fn == 0 if core_exact is not None else None
            ),
            "unmatched_fields": unmatched_fields,
            "reference_multiplicity": sum(max(0, len(_occurrences(value)) - 1) for value in gt_items.values()),
            "raw_report_missing": not bool(reference.get("report_raw_content")),
        }
        per_case.append(row)

    presence_totals = Counter()
    pair_totals = Counter()
    histologic_class_totals = Counter()
    for row in per_case:
        presence_totals.update(tp=row["presence_tp"], fp=row["presence_fp"], fn=row["presence_fn"])
        pair_totals.update(tp=row["dxpair_tp"], fp=row["dxpair_fp"], fn=row["dxpair_fn"])
        histologic_class_totals.update(
            tp=row["histologic_type_class_tp"],
            fp=row["histologic_type_class_fp"],
            fn=row["histologic_type_class_fn"],
        )
    presence_prf = prf(presence_totals["tp"], presence_totals["fp"], presence_totals["fn"])
    pair_prf = prf(pair_totals["tp"], pair_totals["fp"], pair_totals["fn"])
    histologic_class_prf = prf(
        histologic_class_totals["tp"], histologic_class_totals["fp"], histologic_class_totals["fn"]
    )

    per_dxitem: list[dict[str, Any]] = []
    for name, counts in sorted(item_counts.items()):
        scores = prf(counts["tp"], counts["fp"], counts["fn"])
        per_dxitem.append({"dx_item": name, **counts, **scores})
    macro_f1 = finite_mean(row["f1"] for row in per_dxitem)

    per_hospital: list[dict[str, Any]] = []
    for hospital, counts in sorted(hospital_counts.items()):
        per_hospital.append({"hospital": hospital, **counts, **prf(counts["tp"], counts["fp"], counts["fn"])})

    total_cases = len(references)
    evaluated_n = sum(row["status"] == "evaluated" for row in per_case)
    numeric_gt_rows = [row for row in numeric_rows if row.get("gt_value_normalized") is not None]
    numeric_comparable = [row for row in numeric_rows if row.get("status") == "comparable"]
    numeric_paired = [
        row for row in numeric_rows if row.get("status") in {"comparable", "unit_mismatch"}
    ]
    numeric_missing = [
        row
        for row in numeric_rows
        if row.get("status") in {"missing_prediction_value", "missing_prediction_occurrence"}
    ]
    # Cases where neither reference nor prediction has Histologic_Type have no defined exact match.
    histologic_rows = [row for row in per_case if row.get("histologic_type_dxpair_exact") is not None]
    metrics = {
        "A.all_reference_dxitems_presence_precision": metric_record("A.all_reference_dxitems_presence_precision", presence_prf["precision"], aggregation="delivery_coverage_micro", numerator=presence_totals["tp"], denominator=presence_totals["tp"] + presence_totals["fp"], eligible_n=evaluated_n, total_n=total_cases),
        "A.all_reference_dxitems_presence_recall": metric_record("A.all_reference_dxitems_presence_recall", presence_prf["recall"], aggregation="delivery_coverage_micro", numerator=presence_totals["tp"], denominator=presence_totals["tp"] + presence_totals["fn"], eligible_n=evaluated_n, total_n=total_cases),
        "A.all_reference_dxitems_presence_f1": metric_record("A.all_reference_dxitems_presence_f1", presence_prf["f1"], aggregation="delivery_coverage_micro", eligible_n=evaluated_n, total_n=total_cases),
        "A.all_reference_dxpair_exact_micro_f1": metric_record("A.all_reference_dxpair_exact_micro_f1", pair_prf["f1"], aggregation="exact_text_occurrence_micro", eligible_n=evaluated_n, total_n=total_cases),
        "A.all_reference_dxpair_exact_macro_f1_by_dxitem": metric_record("A.all_reference_dxpair_exact_macro_f1_by_dxitem", macro_f1, aggregation="exact_text_dxitem_macro", eligible_n=len(per_dxitem), total_n=len(per_dxitem)),
        "A.all_reference_dxpair_exact_recall": metric_record("A.all_reference_dxpair_exact_recall", pair_prf["recall"], aggregation="exact_text_reference_occurrence_micro", numerator=pair_totals["tp"], denominator=pair_totals["tp"] + pair_totals["fn"], eligible_n=evaluated_n, total_n=total_cases),
        "A.all_reference_case_exact_match": metric_record("A.all_reference_case_exact_match", sum(row["dxpair_exact"] for row in per_case) / total_cases if total_cases else None, aggregation="exact_text_case_macro", numerator=sum(row["dxpair_exact"] for row in per_case), denominator=total_cases, eligible_n=evaluated_n, total_n=total_cases),
        "A.histologic_type_dxpair_exact_match": metric_record("A.histologic_type_dxpair_exact_match", sum(bool(row["histologic_type_dxpair_exact"]) for row in histologic_rows) / len(histologic_rows) if histologic_rows else None, aggregation="within_scope_exact_text_case_macro", numerator=sum(bool(row["histologic_type_dxpair_exact"]) for row in histologic_rows), denominator=len(histologic_rows), eligible_n=len(histologic_rows), total_n=total_cases, null_reason="no_case_with_histologic_type_in_reference_or_prediction"),
        "A.histologic_type_class_micro_f1": metric_record("A.histologic_type_class_micro_f1", histologic_class_prf["f1"], aggregation="within_scope_class_occurrence_micro", eligible_n=evaluated_n, total_n=total_cases),
        "A.histologic_type_class_case_exact_match": metric_record("A.histologic_type_class_case_exact_match", finite_mean(row["histologic_type_class_exact"] for row in histologic_rows), aggregation="within_scope_class_case_macro", numerator=sum(bool(row["histologic_type_class_exact"]) for row in histologic_rows), denominator=len(histologic_rows), eligible_n=len(histologic_rows), total_n=total_cases, null_reason="no_case_with_histologic_type_in_reference_or_prediction"),
        "A.all_reference_dxitems_numeric_gt_value_coverage": metric_record("A.all_reference_dxitems_numeric_gt_value_coverage", len(numeric_paired) / len(numeric_gt_rows) if numeric_gt_rows else None, aggregation="paired_explicit_numeric_gt_value_micro", numerator=len(numeric_paired), denominator=len(numeric_gt_rows), eligible_n=len(numeric_paired), total_n=len(numeric_gt_rows), null_reason="no_explicit_numeric_reference_values"),
        "A.all_reference_dxitems_numeric_unit_dimension_correctness": metric_record("A.all_reference_dxitems_numeric_unit_dimension_correctness", sum(row.get("unit_dimension_correct") is True for row in numeric_paired) / len(numeric_paired) if numeric_paired else None, aggregation="paired_numeric_value_micro", numerator=sum(row.get("unit_dimension_correct") is True for row in numeric_paired), denominator=len(numeric_paired), eligible_n=len(numeric_paired), total_n=len(numeric_gt_rows), null_reason="no_paired_numeric_values"),
    }
    for dimension, suffix, unit in (("mm", "mm", "mm"), ("%", "percent", "percentage_points"), ("unitless", "unitless", "native_unit")):
        subset = [row for row in numeric_comparable if row.get("dimension") == dimension]
        name = f"A.all_reference_dxitems_numeric_mae_{suffix}"
        metrics[name] = metric_record(
            name,
            finite_mean(row.get("absolute_error") for row in subset),
            aggregation="comparable_numeric_value_micro",
            unit=unit,
            eligible_n=len(subset),
            total_n=sum(row.get("gt_unit") == (None if dimension == "unitless" else dimension) for row in numeric_gt_rows),
            null_reason=f"no_comparable_{suffix}_values",
        )
    status_counts = dict(Counter(row["status"] for row in per_case))
    return {
        "summary": {"experiment_id": "Exp-5", "metrics": metrics, "status_counts": status_counts, "cohort": {"expected_case_count": 3348, "observed_case_count": total_cases}},
        "per_case": per_case,
        "per_dxitem": per_dxitem,
        "per_hospital": per_hospital,
        "occurrence_matching": occurrence_rows,
        "metric_details": {
            "production_scope": ["Histologic_Type"],
            "all_reference_dxitems_are_delivery_coverage_diagnostics": True,
            "presence_totals": dict(presence_totals),
            "dxpair_totals": dict(pair_totals),
            "histologic_type_class_totals": dict(histologic_class_totals),
            "numeric_status_counts": dict(Counter(row.get("status") for row in numeric_rows)),
            "numeric_gt_value_n": len(numeric_gt_rows),
            "numeric_paired_value_n": len(numeric_paired),
            "numeric_comparable_value_n": len(numeric_comparable),
            "numeric_missing_prediction_value_n": len(numeric_missing),
            "numeric_comparisons": numeric_rows,
        },
        "errors": errors,
    }

