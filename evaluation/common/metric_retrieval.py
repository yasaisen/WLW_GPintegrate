from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from .artifacts import case_class, dx_pair, load_artifact, manifest_case_status
from .constants import CONDITION_LABELS, FIVE_CLASSES, INFORMATIVE_LABELS, MUST_LABELS, class_abbreviation
from .gt_loaders import load_criteria_reference, load_retrieval_judgments
from .io_utils import load_json, metric_record, sha256_text
from .statistics import confusion_matrix, finite_mean, prf


def _content_only(text: str) -> str:
    marker = "Content: "
    return text.split(marker, 1)[1] if marker in text else text


def _query_key(class_name: str) -> str:
    return f"Histologic_Type:{class_name}"


def _ndcg_at_k(grades: list[int | None], ideal_grades: list[int], k: int) -> float | None:
    if len(grades) != k or any(grade is None for grade in grades):
        return None
    dcg = sum(
        (2 ** int(grade) - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )
    ideal = sorted(ideal_grades, reverse=True)[:k]
    idcg = sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal, start=1)
    )
    return dcg / idcg if idcg else None


def _judgment(
    index: Mapping[tuple[str, str], dict[str, Any]], query_key: str, text: str
) -> tuple[dict[str, Any] | None, str | None, str, str]:
    document_hash = sha256_text(text)
    content_hash = sha256_text(_content_only(text))
    item = index.get(("primary:" + query_key, document_hash))
    if item is not None:
        return item, "document_sha256", document_hash, content_hash
    item = index.get(("fallback:" + query_key, content_hash))
    if item is not None:
        return item, "content_only_sha256", document_hash, content_hash
    return None, None, document_hash, content_hash


def _flatten_conditions(criteria: Mapping[str, Any]) -> dict[tuple[str, str, str], str]:
    result: dict[tuple[str, str, str], str] = {}
    for category, attributes in criteria.get("visualAttrs", {}).items():
        if not isinstance(attributes, Mapping):
            continue
        for attribute, spec in attributes.items():
            if not isinstance(spec, Mapping):
                continue
            conditions = spec.get("conditions", {})
            for option in spec.get("options", []):
                if option in conditions:
                    result[(str(category), str(attribute), str(option))] = str(conditions[option])
    return result


def _extract_generated_criteria(artifact: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    pair = dx_pair(artifact)
    if pair is None:
        return None, "missing_histologic_type"
    queries = pair.get("visualAttrQueries", [])
    if not isinstance(queries, list) or not queries:
        return None, "missing_visual_attribute_query"
    criteria = queries[0].get("diagnosticCriteria")
    if not isinstance(criteria, Mapping):
        return None, "missing_diagnostic_criteria"
    return dict(criteria), None


def _failed_condition_row(k: int, diagnosis: str, reason: str) -> dict[str, Any]:
    """Represent an attempted C query failure without silently shrinking its denominator."""

    return {
        "k": k,
        "diagnosis": diagnosis,
        "status": "failed",
        "reason": reason,
        "option_count_expected": None,
        "option_count_prediction": 0,
        "missing_option_count": None,
        "extra_option_count": None,
        "exact_accuracy": 0.0,
        "informative_precision": 0.0,
        "informative_recall": 0.0,
        "informative_f1": 0.0,
        "must_recall": 0.0,
        "polarity_conflict_rate": None,
        "not_mentioned_rate": None,
        "informative_rate": None,
    }


def evaluate_retrieval_and_conditions(
    run_roots: Mapping[int, str | Path],
    mapping_table_path: str | Path,
    criteria_reference_path: str | Path,
    judgments_path: str | Path,
) -> dict[str, Any]:
    mapping = load_json(mapping_table_path)
    criteria_reference = load_criteria_reference(criteria_reference_path)
    judgment_index, judgment_document = load_retrieval_judgments(judgments_path)
    literature_mapping = mapping.get("Histologic_Type_mappingTable_from_literature", {})
    preferred_sections = set(mapping.get("Histologic_Type_frequentlyConsultedSections_literature", []))
    judged_pool: dict[str, list[int]] = defaultdict(list)
    for (kind_query, _), item in judgment_index.items():
        if not kind_query.startswith("primary:"):
            continue
        judged_pool[kind_query.removeprefix("primary:")].append(int(item["grade"]))

    per_query: list[dict[str, Any]] = []
    per_chunk: list[dict[str, Any]] = []
    per_option: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    condition_pairs_by_k: dict[int, list[tuple[str, str]]] = defaultdict(list)
    condition_rows_by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
    criteria_by_class_k: dict[tuple[str, int], dict[tuple[str, str, str], str]] = {}

    for k, raw_root in sorted(run_roots.items()):
        root = Path(raw_root)
        statuses, manifest_errors = manifest_case_status(root)
        for error in manifest_errors:
            errors.append({"k": k, "metric_code": "B/C", **error})
        case_dirs = {path.name: path for path in (root / "cases").iterdir() if path.is_dir()}
        class_to_case: dict[str, str] = {}
        for case_id, case_dir in case_dirs.items():
            d_path = case_dir / "D_dx_pairs.json"
            if d_path.is_file():
                try:
                    class_to_case[case_class(load_artifact(d_path, "D.DxPairs"))] = case_id
                except Exception as exc:
                    errors.append({"k": k, "case_id": case_id, "status": "invalid_artifact", "reason": str(exc)})

        for diagnosis in FIVE_CLASSES:
            query_key = _query_key(diagnosis)
            case_id = class_to_case.get(diagnosis)
            base = {
                "k": k,
                "query_key": query_key,
                "diagnosis": diagnosis,
                "case_id": case_id,
                "status": "failed",
                "retrieved_n": 0,
                "judged_n": 0,
                "missing_judgment_n": 0,
            }
            if case_id is None or statuses.get(case_id) != "completed":
                base["failure_reason"] = "query_generation_or_upstream_failed"
                per_query.append(base)
                condition_rows_by_k[k].append(
                    _failed_condition_row(k, diagnosis, "query_generation_or_upstream_failed")
                )
                continue
            case_dir = case_dirs[case_id]
            try:
                f_artifact = load_artifact(case_dir / "F_chunks.json", "F.Chunks")
                chunks = sorted(f_artifact["payload"].get("chunks", []), key=lambda item: item.get("retrieval_rank", 10**9))[:k]
            except Exception as exc:
                base["failure_reason"] = "invalid_f_chunks"
                per_query.append(base)
                condition_rows_by_k[k].append(
                    _failed_condition_row(k, diagnosis, "invalid_f_chunks")
                )
                errors.append({"k": k, "case_id": case_id, "status": "invalid_artifact", "reason": str(exc)})
                continue

            token_limit = f_artifact.get("payload", {}).get("knowledge_base", {}).get("max_tokens")

            grades: list[int | None] = []
            stable_hashes: list[str] = []
            category_hits: list[bool] = []
            section_hits: list[bool] = []
            for rank, chunk in enumerate(chunks, start=1):
                text = str(chunk.get("text") or "")
                judgment, matched_by, document_hash, content_hash = _judgment(judgment_index, query_key, text)
                grade = int(judgment["grade"]) if judgment is not None else None
                grades.append(grade)
                stable_hashes.append(document_hash)
                title = str(chunk.get("literature_title") or "")
                mapped_class = class_abbreviation(literature_mapping.get(title, ""))
                category_hit = mapped_class == diagnosis
                preferred = str(chunk.get("section_title") or "") in preferred_sections
                category_hits.append(category_hit)
                section_hits.append(preferred)
                per_chunk.append(
                    {
                        "k": k,
                        "query_key": query_key,
                        "diagnosis": diagnosis,
                        "case_id": case_id,
                        "rank": rank,
                        "chunk_id_case_scoped": chunk.get("chunk_id"),
                        "literature_title": title,
                        "section_title": chunk.get("section_title"),
                        "document_sha256": document_hash,
                        "content_only_sha256": content_hash,
                        "judgment_status": "judged" if judgment is not None else "missing_judgment",
                        "matched_by": matched_by,
                        "grade": grade,
                        "category_hit": category_hit,
                        "frequently_consulted_section_match": preferred,
                        "indexed_token_count": chunk.get("indexed_token_count"),
                        "index_token_limit": token_limit,
                        "indexed_token_count_ratio": (
                            float(chunk["indexed_token_count"]) / float(token_limit)
                            if isinstance(chunk.get("indexed_token_count"), (int, float))
                            and isinstance(token_limit, (int, float))
                            and token_limit > 0
                            else None
                        ),
                    }
                )

            complete = len(chunks) == k and all(grade is not None for grade in grades)
            positive_ranks = [rank for rank, grade in enumerate(grades, start=1) if grade is not None and grade >= 1]
            hit = int(bool(positive_ranks)) if complete else None
            strong_hit = int(any(grade == 2 for grade in grades)) if complete else None
            reciprocal_rank = 1.0 / min(positive_ranks) if complete and positive_ranks else (0.0 if complete else None)
            ndcg = None
            if complete:
                ndcg = _ndcg_at_k(grades, judged_pool.get(query_key, []), k)
            base.update(
                {
                    "status": "evaluated" if complete else "missing_judgment",
                    "retrieved_n": len(chunks),
                    "judged_n": sum(grade is not None for grade in grades),
                    "missing_judgment_n": sum(grade is None for grade in grades),
                    "content_metrics_complete": complete,
                    "content_hit": hit,
                    "strong_hit": strong_hit,
                    "reciprocal_rank": reciprocal_rank,
                    "ndcg": ndcg,
                    "category_hit": int(any(category_hits)),
                    "preferred_section_hit": int(any(section_hits)),
                    "strong_relevant_chunk_count": sum(grade == 2 for grade in grades),
                    "duplicate_chunk_ratio": 1 - len(set(stable_hashes)) / len(stable_hashes) if stable_hashes else None,
                    "missing_judgment_rate": (
                        sum(grade is None for grade in grades) / len(grades) if grades else None
                    ),
                    "mean_indexed_token_count_ratio": finite_mean(
                        float(chunk["indexed_token_count"]) / float(token_limit)
                        for chunk in chunks
                        if isinstance(chunk.get("indexed_token_count"), (int, float))
                        and isinstance(token_limit, (int, float))
                        and token_limit > 0
                    ),
                }
            )
            per_query.append(base)

            g_path = case_dir / "G_queries.json"
            if not g_path.is_file():
                condition_rows_by_k[k].append(
                    _failed_condition_row(k, diagnosis, "missing_g_queries")
                )
                continue
            try:
                criteria, criteria_error = _extract_generated_criteria(load_artifact(g_path, "G.VisualAttributeQueries"))
            except Exception as exc:
                criteria, criteria_error = None, f"invalid_g_queries:{exc}"
            reference = criteria_reference.get(diagnosis)
            if criteria is None or reference is None:
                condition_rows_by_k[k].append(
                    _failed_condition_row(k, diagnosis, criteria_error or "missing_reference")
                )
                continue
            predicted = _flatten_conditions(criteria)
            expected = _flatten_conditions(reference)
            criteria_by_class_k[(diagnosis, k)] = predicted
            missing = set(expected) - set(predicted)
            extras = set(predicted) - set(expected)
            pairs: list[tuple[str, str]] = []
            correct = 0
            binary_tp = binary_fp = binary_fn = 0
            must_denominator = must_hits = polarity_conflicts = 0
            for key, reference_label in expected.items():
                prediction_label = predicted.get(key, "__MISSING__")
                if prediction_label in CONDITION_LABELS:
                    pairs.append((reference_label, prediction_label))
                    condition_pairs_by_k[k].append((reference_label, prediction_label))
                correct += prediction_label == reference_label
                ref_info = reference_label in INFORMATIVE_LABELS
                pred_info = prediction_label in INFORMATIVE_LABELS
                binary_tp += ref_info and pred_info
                binary_fp += (not ref_info) and pred_info
                binary_fn += ref_info and (not pred_info)
                if reference_label in MUST_LABELS:
                    must_denominator += 1
                    must_hits += prediction_label == reference_label
                    polarity_conflicts += {reference_label, prediction_label} == MUST_LABELS
                per_option.append(
                    {
                        "k": k,
                        "diagnosis": diagnosis,
                        "category": key[0],
                        "attribute": key[1],
                        "option": key[2],
                        "reference": reference_label,
                        "prediction": prediction_label,
                        "exact": prediction_label == reference_label,
                    }
                )
            binary = prf(int(binary_tp), int(binary_fp), int(binary_fn))
            condition_rows_by_k[k].append(
                {
                    "k": k,
                    "diagnosis": diagnosis,
                    "status": "evaluated" if not missing and not extras else "invalid_artifact",
                    "option_count_expected": len(expected),
                    "option_count_prediction": len(predicted),
                    "missing_option_count": len(missing),
                    "extra_option_count": len(extras),
                    "exact_accuracy": correct / len(expected) if expected else None,
                    "informative_precision": binary["precision"],
                    "informative_recall": binary["recall"],
                    "informative_f1": binary["f1"],
                    "must_recall": must_hits / must_denominator if must_denominator else None,
                    "polarity_conflict_rate": polarity_conflicts / must_denominator if must_denominator else None,
                    "not_mentioned_rate": sum(label == "Not_Mentioned" for label in predicted.values()) / len(expected) if expected else None,
                    "informative_rate": sum(label in INFORMATIVE_LABELS for label in predicted.values()) / len(expected) if expected else None,
                }
            )

    k_comparison: list[dict[str, Any]] = []
    for diagnosis in FIVE_CLASSES:
        for left_k, right_k in ((3, 5), (5, 7), (3, 7)):
            left = criteria_by_class_k.get((diagnosis, left_k))
            right = criteria_by_class_k.get((diagnosis, right_k))
            shared = set(left or {}) & set(right or {})
            k_comparison.append(
                {
                    "diagnosis": diagnosis,
                    "left_k": left_k,
                    "right_k": right_k,
                    "status": "evaluated" if left is not None and right is not None else "not_evaluable",
                    "changed_option_count": sum(left[key] != right[key] for key in shared) if left is not None and right is not None else None,
                    "shared_option_count": len(shared) if left is not None and right is not None else None,
                }
            )

    metrics: dict[str, dict[str, Any]] = {}
    for k in sorted(run_roots):
        query_rows = [row for row in per_query if row["k"] == k]
        complete_rows = [row for row in query_rows if row.get("content_metrics_complete")]
        all_content_complete = len(complete_rows) == len(FIVE_CLASSES)
        for field, name in (("content_hit", "hit"), ("strong_hit", "strong_hit"), ("reciprocal_rank", "mrr"), ("ndcg", "ndcg")):
            all_values_defined = all(row.get(field) is not None for row in complete_rows)
            value = (
                finite_mean(row.get(field) for row in complete_rows)
                if all_content_complete and all_values_defined
                else None
            )
            null_reason = None
            if not all_content_complete:
                null_reason = "incomplete_query_judgment_or_failed_query"
            elif not all_values_defined:
                null_reason = "undefined_query_metric_zero_idcg" if field == "ndcg" else "undefined_query_metric"
            metrics[f"B.{name}_at_{k}"] = metric_record(
                f"B.{name}_at_{k}", value, aggregation="five_query_macro", eligible_n=len(complete_rows), total_n=len(FIVE_CLASSES),
                null_reason=null_reason,
            )
        available_query_rows = [row for row in query_rows if row.get("status") != "failed"]
        for field, name, unit in (
            ("category_hit", "category_hit", "fraction"),
            ("preferred_section_hit", "preferred_section_hit", "fraction"),
            ("duplicate_chunk_ratio", "duplicate_chunk_ratio", "fraction"),
            ("missing_judgment_rate", "missing_judgment_rate", "fraction"),
            ("mean_indexed_token_count_ratio", "indexed_token_count_ratio", "ratio"),
        ):
            metrics[f"B.{name}_at_{k}"] = metric_record(
                f"B.{name}_at_{k}",
                finite_mean(row.get(field) for row in available_query_rows),
                aggregation="available_query_macro",
                unit=unit,
                eligible_n=sum(row.get(field) is not None for row in available_query_rows),
                total_n=len(FIVE_CLASSES),
                null_reason="no_available_queries",
            )
        metrics[f"B.strong_relevant_chunk_count_at_{k}"] = metric_record(
            f"B.strong_relevant_chunk_count_at_{k}",
            finite_mean(row.get("strong_relevant_chunk_count") for row in complete_rows)
            if all_content_complete
            else None,
            aggregation="five_query_macro",
            unit="chunks_per_query",
            eligible_n=len(complete_rows),
            total_n=len(FIVE_CLASSES),
            null_reason=None if all_content_complete else "incomplete_query_judgment_or_failed_query",
        )
        # Every main query is an attempted C evaluation. Generation failures score zero;
        # malformed option sets retain their explicit missing-option penalties.
        c_rows = condition_rows_by_k[k]
        metrics[f"C.exact_accuracy_at_{k}"] = metric_record(
            f"C.exact_accuracy_at_{k}", finite_mean(row.get("exact_accuracy") for row in c_rows), aggregation="attempted_diagnosis_macro", eligible_n=len(c_rows), total_n=len(FIVE_CLASSES), null_reason="no_attempted_generated_criteria"
        )
        metrics[f"C.informative_f1_at_{k}"] = metric_record(
            f"C.informative_f1_at_{k}", finite_mean(row.get("informative_f1") for row in c_rows), aggregation="attempted_diagnosis_macro", eligible_n=len(c_rows), total_n=len(FIVE_CLASSES), null_reason="no_attempted_generated_criteria"
        )

    condition_rows = [row for k in sorted(condition_rows_by_k) for row in condition_rows_by_k[k]]
    status_counts = dict(Counter(row["status"] for row in per_query))
    return {
        "summary": {
            "experiment_id": "Exp-4",
            "cohort": {"expected_query_k_pairs": 15, "observed_query_k_pairs": len(per_query), "unique_main_queries": 5},
            "metrics": metrics,
            "status_counts": status_counts,
            "judgment_status": {
                "status": judgment_document.get("status"),
                "human_verified": judgment_document.get("human_verified"),
                "judgment_version": judgment_document.get("judgment_version"),
                "pool_is_exp4_union_verified": judgment_document.get("pool_scope", {}).get("is_exp4_k3_k5_k7_union_verified"),
            },
        },
        "per_query": per_query,
        "per_chunk_judgment": per_chunk,
        "per_condition_option": per_option,
        "k_comparison": k_comparison,
        "condition_per_query": condition_rows,
        "metric_details": {
            "condition_confusion_by_k": {str(k): confusion_matrix(CONDITION_LABELS, pairs) for k, pairs in condition_pairs_by_k.items()},
            "preferred_sections": sorted(preferred_sections),
            "preferred_section_is_not_relevance_grade": True,
        },
        "errors": errors + [row for row in per_chunk if row["judgment_status"] == "missing_judgment"],
    }

