from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from .artifacts import load_artifact, single_case
from .gt_loaders import load_report_reference
from .io_utils import load_json, metric_record
from .statistics import finite_mean, prf

_NUMBER_UNIT = re.compile(r"(?<!\w)([-+]?\d+(?:\.\d+)?)\s*(mm|cm|%|毫米|公分)?", re.IGNORECASE)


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
    if dx_item == "Histologic_Type" and raw_cls in taxonomy:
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
    result: list[tuple[float, str | None]] = []
    for match in _NUMBER_UNIT.finditer(str(source)):
        value = float(match.group(1))
        unit = match.group(2).casefold() if match.group(2) else None
        if unit in {"cm", "公分"}:
            value *= 10.0
            unit = "mm"
        elif unit in {"毫米"}:
            unit = "mm"
        result.append((value, unit))
    return result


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
        core_exact = True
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
            if not field_exact:
                unmatched_fields.append(dx_item)
            for match in matches:
                match.update({"case_id": case_id, "hospital": hospital})
                occurrence_rows.append(match)
                if match["gt_numeric"] and match["prediction_numeric"]:
                    gt_value, gt_unit = match["gt_numeric"][0]
                    pred_value, pred_unit = match["prediction_numeric"][0]
                    numeric_rows.append(
                        {
                            "case_id": case_id,
                            "dx_item": dx_item,
                            "gt_value_normalized": gt_value,
                            "prediction_value_normalized": pred_value,
                            "absolute_error": abs(gt_value - pred_value),
                            "unit_exact": gt_unit == pred_unit,
                            "value_exact": gt_value == pred_value,
                        }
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
            "histologic_type_exact": core_exact,
            "unmatched_fields": unmatched_fields,
            "reference_multiplicity": sum(max(0, len(_occurrences(value)) - 1) for value in gt_items.values()),
            "raw_report_missing": not bool(reference.get("report_raw_content")),
        }
        per_case.append(row)

    presence_totals = Counter()
    pair_totals = Counter()
    for row in per_case:
        presence_totals.update(tp=row["presence_tp"], fp=row["presence_fp"], fn=row["presence_fn"])
        pair_totals.update(tp=row["dxpair_tp"], fp=row["dxpair_fp"], fn=row["dxpair_fn"])
    presence_prf = prf(presence_totals["tp"], presence_totals["fp"], presence_totals["fn"])
    pair_prf = prf(pair_totals["tp"], pair_totals["fp"], pair_totals["fn"])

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
    metrics = {
        "A.dxitem_presence_precision": metric_record("A.dxitem_presence_precision", presence_prf["precision"], aggregation="micro", numerator=presence_totals["tp"], denominator=presence_totals["tp"] + presence_totals["fp"], eligible_n=evaluated_n, total_n=total_cases),
        "A.dxitem_presence_recall": metric_record("A.dxitem_presence_recall", presence_prf["recall"], aggregation="micro", numerator=presence_totals["tp"], denominator=presence_totals["tp"] + presence_totals["fn"], eligible_n=evaluated_n, total_n=total_cases),
        "A.dxitem_presence_f1": metric_record("A.dxitem_presence_f1", presence_prf["f1"], aggregation="micro", eligible_n=evaluated_n, total_n=total_cases),
        "A.dxpair_micro_f1": metric_record("A.dxpair_micro_f1", pair_prf["f1"], aggregation="occurrence_micro", eligible_n=evaluated_n, total_n=total_cases),
        "A.dxpair_macro_f1_by_dxitem": metric_record("A.dxpair_macro_f1_by_dxitem", macro_f1, aggregation="dxitem_macro", eligible_n=len(per_dxitem), total_n=len(per_dxitem)),
        "A.dxpair_recall": metric_record("A.dxpair_recall", pair_prf["recall"], aggregation="reference_occurrence_micro", numerator=pair_totals["tp"], denominator=pair_totals["tp"] + pair_totals["fn"], eligible_n=evaluated_n, total_n=total_cases),
        "A.case_exact_match": metric_record("A.case_exact_match", sum(row["dxpair_exact"] for row in per_case) / total_cases if total_cases else None, aggregation="case_macro", numerator=sum(row["dxpair_exact"] for row in per_case), denominator=total_cases, eligible_n=evaluated_n, total_n=total_cases),
        "A.histologic_type_exact_match": metric_record("A.histologic_type_exact_match", sum(row["histologic_type_exact"] for row in per_case) / total_cases if total_cases else None, aggregation="case_macro", numerator=sum(row["histologic_type_exact"] for row in per_case), denominator=total_cases, eligible_n=evaluated_n, total_n=total_cases),
        "A.numeric_mae_mm_or_native": metric_record("A.numeric_mae_mm_or_native", finite_mean(row["absolute_error"] for row in numeric_rows), aggregation="matched_numeric_occurrence_micro", unit="normalized_value", eligible_n=len(numeric_rows), total_n=len(numeric_rows), null_reason="no_comparable_numeric_occurrences"),
    }
    status_counts = dict(Counter(row["status"] for row in per_case))
    return {
        "summary": {"experiment_id": "Exp-5", "metrics": metrics, "status_counts": status_counts, "cohort": {"expected_case_count": 3348, "observed_case_count": total_cases}},
        "per_case": per_case,
        "per_dxitem": per_dxitem,
        "per_hospital": per_hospital,
        "occurrence_matching": occurrence_rows,
        "metric_details": {"presence_totals": dict(presence_totals), "dxpair_totals": dict(pair_totals), "numeric_comparisons": numeric_rows},
        "errors": errors,
    }

