from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from .artifacts import case_class, dx_pair, load_artifact, manifest_case_status
from .constants import (
    CONDITION_LABELS,
    FIVE_CLASSES,
    INFORMATIVE_LABELS,
    MUST_LABELS,
    NO_RETRIEVAL_CLASSES,
    SEVEN_CLASSES,
    class_abbreviation,
)

# Exp-4 evaluates all seven Histologic_Type classes. Retrieval (B) is scored only for classes that
# have literature retrieval; generation (C) is scored for all seven, with extra macro views that
# exclude reference-copied criteria and restrict to the original five classes.
EVAL_CLASSES = SEVEN_CLASSES
RETRIEVAL_CLASSES = tuple(c for c in SEVEN_CLASSES if c not in NO_RETRIEVAL_CLASSES)
REFERENCE_COPIED_SOURCES = {"typeLevel_default"}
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


def _condition_source(artifact: Mapping[str, Any]) -> str | None:
    """Histologic_Type condition source recorded by the generator, if any (e.g. typeLevel_default)."""

    references = artifact.get("payload", {}).get("reference_versions", {})
    generation = references.get("chunkwise_condition_generation") if isinstance(references, Mapping) else None
    if not isinstance(generation, Mapping):
        return None
    by_pair = generation.get("option_provenance_by_dx_pair")
    if not isinstance(by_pair, Mapping) or len(by_pair) != 1:
        return None
    entry = next(iter(by_pair.values()))
    return entry.get("condition_source") if isinstance(entry, Mapping) else None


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


def _validated_retrieval_chunks(artifact: Mapping[str, Any], k: int) -> list[dict[str, Any]]:
    payload = artifact.get("payload", {})
    raw_chunks = payload.get("chunks", [])
    if not isinstance(raw_chunks, list) or len(raw_chunks) != k:
        raise ValueError(f"expected exactly {k} retrieved chunks, got {len(raw_chunks) if isinstance(raw_chunks, list) else 'non-list'}")
    chunks = sorted(raw_chunks, key=lambda item: item.get("retrieval_rank", 10**9))
    ranks = [item.get("retrieval_rank") for item in chunks]
    if ranks != list(range(1, k + 1)):
        raise ValueError(f"retrieval ranks must be contiguous 1..{k}, got {ranks}")
    configured_k = payload.get("knowledge_base", {}).get("top_k")
    if configured_k is not None and int(configured_k) != k:
        raise ValueError(f"knowledge_base.top_k={configured_k} does not match evaluator k={k}")
    return [dict(item) for item in chunks]


def evaluate_retrieval_and_conditions(
    run_roots: Mapping[int, str | Path],
    mapping_table_path: str | Path,
    criteria_reference_path: str | Path,
    judgments_path: str | Path,
    accept_unverified_judgments: bool = False,
) -> dict[str, Any]:
    """``accept_unverified_judgments`` releases content metrics from judgments that are not
    human verified (e.g. rule-based); the summary then records that release mode explicitly."""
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

    representative_case_ids: dict[str, str] = {}
    representative_errors: list[dict[str, Any]] = []
    for k, raw_root in sorted(run_roots.items()):
        root = Path(raw_root)
        statuses, manifest_errors = manifest_case_status(root)
        for error in manifest_errors:
            errors.append({"k": k, "metric_code": "upstream_manifest", **error})
        case_dirs = {path.name: path for path in sorted((root / "cases").iterdir()) if path.is_dir()}
        class_to_cases: dict[str, list[str]] = defaultdict(list)
        for case_id, case_dir in sorted(case_dirs.items()):
            d_path = case_dir / "D_dx_pairs.json"
            if d_path.is_file():
                try:
                    class_to_cases[case_class(load_artifact(d_path, "D.DxPairs"))].append(case_id)
                except Exception as exc:
                    errors.append({"k": k, "case_id": case_id, "status": "invalid_artifact", "reason": str(exc)})

        for diagnosis in EVAL_CLASSES:
            query_key = _query_key(diagnosis)
            candidates = sorted(class_to_cases.get(diagnosis, []))
            case_id = candidates[0] if len(candidates) == 1 else None
            representative_reason = None
            if not candidates:
                representative_reason = "missing_representative_case"
            elif len(candidates) > 1:
                representative_reason = "ambiguous_representative_cases"
            elif diagnosis in representative_case_ids and representative_case_ids[diagnosis] != case_id:
                representative_reason = "representative_case_mismatch_across_k"
                case_id = None
            elif case_id is not None:
                representative_case_ids.setdefault(diagnosis, case_id)
            if representative_reason:
                representative_errors.append(
                    {"k": k, "diagnosis": diagnosis, "status": "invalid_artifact", "reason": representative_reason, "candidate_case_ids": candidates}
                )
            base = {
                "k": k,
                "query_key": query_key,
                "diagnosis": diagnosis,
                "case_id": case_id,
                "status": "failed",
                "manifest_status": statuses.get(case_id) if case_id else None,
                "retrieval_status": "failed",
                "generation_status": "failed",
                "retrieved_n": 0,
                "judged_n": 0,
                "missing_judgment_n": 0,
            }
            if case_id is None:
                base["retrieval_failure_reason"] = representative_reason
                base["generation_failure_reason"] = representative_reason
                per_query.append(base)
                condition_rows_by_k[k].append(
                    _failed_condition_row(k, diagnosis, representative_reason or "missing_representative_case")
                )
                continue
            case_dir = case_dirs[case_id]
            chunks: list[dict[str, Any]] = []
            f_artifact: Mapping[str, Any] | None = None
            retrieval_applicable = diagnosis in RETRIEVAL_CLASSES
            try:
                f_artifact = load_artifact(case_dir / "F_chunks.json", "F.Chunks")
                if retrieval_applicable:
                    chunks = _validated_retrieval_chunks(f_artifact, k)
                elif f_artifact.get("payload", {}).get("chunks"):
                    raise ValueError(f"{diagnosis} has no literature retrieval but F carries chunks")
            except Exception as exc:
                base["retrieval_failure_reason"] = "missing_or_invalid_f_chunks"
                errors.append({"k": k, "case_id": case_id, "status": "invalid_artifact", "reason": str(exc)})
            token_limit = (
                f_artifact.get("payload", {}).get("knowledge_base", {}).get("max_tokens")
                if f_artifact is not None
                else None
            )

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

            retrieval_valid = len(chunks) == k
            complete = retrieval_valid and all(grade is not None for grade in grades)
            if not retrieval_applicable:
                retrieval_valid = complete = False
            positive_ranks = [rank for rank, grade in enumerate(grades, start=1) if grade is not None and grade >= 1]
            hit = int(bool(positive_ranks)) if complete else None
            strong_hit = int(any(grade == 2 for grade in grades)) if complete else None
            reciprocal_rank = 1.0 / min(positive_ranks) if complete and positive_ranks else (0.0 if complete else None)
            ndcg = None
            if complete:
                ndcg = _ndcg_at_k(grades, judged_pool.get(query_key, []), k)
            base.update(
                {
                    "status": "evaluated" if complete else ("missing_judgment" if retrieval_valid else "failed"),
                    "retrieval_status": "evaluated" if complete else ("missing_judgment" if retrieval_valid else "failed"),
                    "retrieval_applicable": retrieval_applicable,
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

            if not retrieval_applicable and "retrieval_failure_reason" not in base:
                base.update(
                    {
                        "status": "not_applicable",
                        "retrieval_status": "not_applicable",
                        "retrieval_failure_reason": "no_literature_retrieval_for_class",
                        "category_hit": None,
                        "preferred_section_hit": None,
                        "duplicate_chunk_ratio": None,
                        "missing_judgment_rate": None,
                        "strong_relevant_chunk_count": None,
                    }
                )

            g_path = case_dir / "G_queries.json"
            condition_source = None
            if not g_path.is_file():
                condition_row = _failed_condition_row(k, diagnosis, "missing_g_queries")
            else:
                try:
                    g_artifact = load_artifact(g_path, "G.VisualAttributeQueries")
                    criteria, criteria_error = _extract_generated_criteria(g_artifact)
                    condition_source = _condition_source(g_artifact)
                except Exception as exc:
                    criteria, criteria_error = None, f"invalid_g_queries:{exc}"
                reference = criteria_reference.get(diagnosis)
                if criteria is None or reference is None:
                    condition_row = _failed_condition_row(k, diagnosis, criteria_error or "missing_reference")
                else:
                    predicted = _flatten_conditions(criteria)
                    expected = _flatten_conditions(reference)
                    criteria_by_class_k[(diagnosis, k)] = predicted
                    missing = set(expected) - set(predicted)
                    extras = set(predicted) - set(expected)
                    correct = 0
                    binary_tp = binary_fp = binary_fn = 0
                    must_denominator = must_hits = polarity_conflicts = 0
                    for key, reference_label in expected.items():
                        prediction_label = predicted.get(key, "__MISSING__")
                        if prediction_label in CONDITION_LABELS:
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
                            {"k": k, "diagnosis": diagnosis, "category": key[0], "attribute": key[1], "option": key[2], "reference": reference_label, "prediction": prediction_label, "exact": prediction_label == reference_label}
                        )
                    binary = prf(int(binary_tp), int(binary_fp), int(binary_fn))
                    condition_row = {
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
                        "not_mentioned_rate": sum(predicted.get(option) == "Not_Mentioned" for option in expected) / len(expected) if expected else None,
                        "informative_rate": sum(predicted.get(option) in INFORMATIVE_LABELS for option in expected) / len(expected) if expected else None,
                    }
            condition_row["condition_source"] = condition_source
            condition_row["reference_copied"] = condition_source in REFERENCE_COPIED_SOURCES
            condition_rows_by_k[k].append(condition_row)
            base["generation_status"] = condition_row["status"]
            base["condition_source"] = condition_source
            if condition_row["status"] != "evaluated":
                base["generation_failure_reason"] = condition_row.get("reason") or condition_row["status"]
            per_query.append(base)

    k_comparison: list[dict[str, Any]] = []
    for diagnosis in EVAL_CLASSES:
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
    judgments_human_verified = judgment_document.get("human_verified") is True or accept_unverified_judgments
    judgment_union_verified = (
        judgment_document.get("pool_scope", {}).get("is_exp4_k3_k5_k7_union_verified") is True
        or accept_unverified_judgments
    )
    for k in sorted(run_roots):
        query_rows = [row for row in per_query if row["k"] == k and row["diagnosis"] in RETRIEVAL_CLASSES]
        complete_rows = [row for row in query_rows if row.get("content_metrics_complete")]
        all_content_complete = len(complete_rows) == len(RETRIEVAL_CLASSES)
        official_content_ready = all_content_complete and judgments_human_verified and judgment_union_verified
        for field, name in (("content_hit", "hit"), ("strong_hit", "strong_hit"), ("reciprocal_rank", "mrr"), ("ndcg", "ndcg")):
            all_values_defined = all(row.get(field) is not None for row in complete_rows)
            value = (
                finite_mean(row.get(field) for row in complete_rows)
                if official_content_ready and all_values_defined
                else None
            )
            null_reason = None
            if not all_content_complete:
                null_reason = "incomplete_query_judgment_or_failed_retrieval"
            elif not judgments_human_verified:
                null_reason = "relevance_judgments_not_human_verified"
            elif not judgment_union_verified:
                null_reason = "retrieval_union_pool_not_verified"
            elif not all_values_defined:
                null_reason = "undefined_query_metric_zero_idcg" if field == "ndcg" else "undefined_query_metric"
            metrics[f"B.{name}_at_{k}"] = metric_record(
                f"B.{name}_at_{k}", value, aggregation="retrieval_query_macro", eligible_n=len(complete_rows), total_n=len(RETRIEVAL_CLASSES),
                null_reason=null_reason,
            )
        available_query_rows = [row for row in query_rows if row.get("retrieval_status") != "failed"]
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
                total_n=len(RETRIEVAL_CLASSES),
                null_reason="no_available_queries",
            )
        metrics[f"B.strong_relevant_chunk_count_at_{k}"] = metric_record(
            f"B.strong_relevant_chunk_count_at_{k}",
            finite_mean(row.get("strong_relevant_chunk_count") for row in complete_rows)
            if official_content_ready
            else None,
            aggregation="retrieval_query_macro",
            unit="chunks_per_query",
            eligible_n=len(complete_rows),
            total_n=len(RETRIEVAL_CLASSES),
            null_reason=(
                None
                if official_content_ready
                else (
                    "incomplete_query_judgment_or_failed_retrieval"
                    if not all_content_complete
                    else (
                        "relevance_judgments_not_human_verified"
                        if not judgments_human_verified
                        else "retrieval_union_pool_not_verified"
                    )
                )
            ),
        )
        # Every main query is an attempted C evaluation. Generation failures score zero;
        # malformed option sets retain their explicit missing-option penalties.
        # Primary view: all seven classes. Extra views: model-generated criteria only (excludes
        # reference-copied criteria such as the Normal(N) type-level default, which trivially match
        # the reference) and the original five classes (comparable with earlier runs).
        views = (
            ("", lambda row: True, len(EVAL_CLASSES)),
            ("_model_generated", lambda row: not row.get("reference_copied"),
             sum(1 for row in condition_rows_by_k[k] if not row.get("reference_copied"))),
            ("_five_class", lambda row: row["diagnosis"] in FIVE_CLASSES, len(FIVE_CLASSES)),
        )
        for suffix, keep, total in views:
            c_rows = [row for row in condition_rows_by_k[k] if keep(row)]
            metrics[f"C.exact_accuracy{suffix}_at_{k}"] = metric_record(
                f"C.exact_accuracy{suffix}_at_{k}", finite_mean(row.get("exact_accuracy") for row in c_rows), aggregation="attempted_diagnosis_macro", eligible_n=len(c_rows), total_n=total, null_reason="no_attempted_generated_criteria"
            )
            metrics[f"C.informative_f1{suffix}_at_{k}"] = metric_record(
                f"C.informative_f1{suffix}_at_{k}", finite_mean(row.get("informative_f1") for row in c_rows), aggregation="attempted_diagnosis_macro", eligible_n=len(c_rows), total_n=total, null_reason="no_attempted_generated_criteria"
            )
            for field, name, aggregation in (
                ("must_recall", "must_recall", "attempted_diagnosis_macro"),
                ("polarity_conflict_rate", "polarity_conflict_rate", "generated_diagnosis_macro"),
                ("not_mentioned_rate", "not_mentioned_rate", "generated_diagnosis_macro"),
            ):
                usable = [row.get(field) for row in c_rows if row.get(field) is not None]
                metrics[f"C.{name}{suffix}_at_{k}"] = metric_record(
                    f"C.{name}{suffix}_at_{k}",
                    finite_mean(usable),
                    aggregation=aggregation,
                    eligible_n=len(usable),
                    total_n=total,
                    null_reason="no_eligible_generated_criteria",
                )

    condition_rows = [row for k in sorted(condition_rows_by_k) for row in condition_rows_by_k[k]]
    retrieval_status_counts = dict(Counter(row["retrieval_status"] for row in per_query))
    generation_status_counts = dict(Counter(row["generation_status"] for row in per_query))
    return {
        "summary": {
            "experiment_id": "Exp-4",
            "cohort": {
                "expected_query_k_pairs": len(EVAL_CLASSES) * len(run_roots),
                "observed_query_k_pairs": len(per_query),
                "unique_main_queries": len(EVAL_CLASSES),
                "evaluated_classes": list(EVAL_CLASSES),
                "retrieval_classes": list(RETRIEVAL_CLASSES),
                "no_retrieval_classes": list(NO_RETRIEVAL_CLASSES),
            },
            "metrics": metrics,
            "status_counts": retrieval_status_counts,
            "retrieval_status_counts": retrieval_status_counts,
            "generation_status_counts": generation_status_counts,
            "judgment_status": {
                "status": judgment_document.get("status"),
                "human_verified": judgment_document.get("human_verified"),
                "judgment_version": judgment_document.get("judgment_version"),
                "pool_is_exp4_union_verified": judgment_document.get("pool_scope", {}).get("is_exp4_k3_k5_k7_union_verified"),
                "content_metric_release_mode": (
                    "human_verified"
                    if judgment_document.get("human_verified") is True
                    and judgment_document.get("pool_scope", {}).get("is_exp4_k3_k5_k7_union_verified") is True
                    else ("accepted_unverified_judgments" if accept_unverified_judgments else "withheld_until_verified")
                ),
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
            "representative_case_ids": representative_case_ids,
            "content_metric_release_gate": {
                "requires_all_retrieval_queries_judged": True,
                "retrieval_classes": list(RETRIEVAL_CLASSES),
                "requires_human_verified": not accept_unverified_judgments,
                "requires_exp4_k3_k5_k7_union_verified": not accept_unverified_judgments,
                "accept_unverified_judgments": accept_unverified_judgments,
            },
        },
        "errors": errors + representative_errors + [row for row in per_chunk if row["judgment_status"] == "missing_judgment"],
    }

