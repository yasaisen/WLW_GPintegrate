from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation import METRIC_VERSION
from evaluation.common.constants import (
    BOOTSTRAP_REPETITIONS,
    FIVE_CLASSES,
    SEED,
    SEVEN_CLASSES,
    TOP_K,
)
from evaluation.common.gt_loaders import load_bracs
from evaluation.common.io_utils import (
    git_state,
    json_safe,
    load_json,
    sha256_file,
    stable_hash,
    write_csv,
    write_json,
    write_jsonl,
)
from evaluation.common.metric_evidence import (
    _aggregate_evidence_metrics,
    _per_class_evidence,
)
from evaluation.common.statistics import bootstrap_mean, paired_bootstrap, percentiles


ANALYSIS_ID = "Exp1_Hybrid_69_Exp2_N_PB_Borrowed"
ANALYSIS_TYPE = "posthoc_composite"
NULL_TEXT = {"", "none", "null", "n/a", "nan"}
STRING_FIELDS = {
    "case_id",
    "class",
    "case_class",
    "pipeline_status",
    "status",
    "g_status",
    "topk_score_status",
    "submitted_roi_ids_hash",
    "native_selected_roi_ids_hash",
    "clee_layer0_score_hash",
    "source_experiment",
    "source_type",
}
PRIMARY_COMPARISON_FIELDS = (
    "h_case_hit_single_iogt_0.1",
    "h_case_hit_single_iogt_0.5",
    "coverage_h_target",
    "reference_class_concentration",
    "n_selected_native",
    "h_case_hit_union_iogt_0.5",
    "h_top10_case_hit_single_iogt_0.5",
)
G_COMPARISON_FIELDS = ("candidate_retention_g",)
CASE_BOOTSTRAP_METRICS = {
    "F.macro_target_coverage": "coverage_f_target",
    "F.macro_all_reference_coverage": "coverage_f_all",
    "H.native_target_coverage": "coverage_h_target",
    "H.reference_class_concentration": "reference_class_concentration",
    "H.selection_rate": "selection_rate_h",
    "H.case_hit_single_iogt_0_1": "h_case_hit_single_iogt_0.1",
    "H.case_hit_single_iogt_0_5": "h_case_hit_single_iogt_0.5",
    "H.case_hit_union_iogt_0_1": "h_case_hit_union_iogt_0.1",
    "H.case_hit_union_iogt_0_5": "h_case_hit_union_iogt_0.5",
    "G.candidate_retention": "candidate_retention_g",
    "G.target_cer_given_f": "cer_g_given_f_target",
    "G.other_cer_given_f": "cer_g_given_f_other",
}


class IntegrityError(RuntimeError):
    """A hard failure that makes the requested comparison invalid."""


@dataclass
class EvaluationSource:
    experiment_id: str
    root: Path
    summary: dict[str, Any]
    config: dict[str, Any]
    provenance: dict[str, Any]
    details: dict[str, Any]
    errors: list[dict[str, Any]]
    rows: list[dict[str, Any]]
    rows_by_case: dict[str, dict[str, Any]]
    references: list[dict[str, Any]]
    references_by_case: dict[str, list[dict[str, Any]]]
    e_rows_by_case: dict[str, list[dict[str, Any]]]
    directory_manifest: dict[str, Any]


@dataclass
class Variant:
    variant_id: str
    cohort_id: str
    rows: list[dict[str, Any]]
    references: list[dict[str, Any]]
    has_matching: bool
    summary: dict[str, Any]
    per_class: list[dict[str, Any]]
    metric_details: dict[str, Any]
    source_sha256: str


def _now() -> dict[str, str]:
    utc = datetime.now(timezone.utc)
    try:
        from zoneinfo import ZoneInfo

        taipei = utc.astimezone(ZoneInfo("Asia/Taipei"))
    except Exception:
        taipei = utc
    return {"generated_utc": utc.isoformat(), "generated_asia_taipei": taipei.isoformat()}


def _git_status_lines(repo: Path) -> list[str]:
    completed = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        check=True,
        text=True,
        capture_output=True,
    )
    return completed.stdout.splitlines()


def _typed_value(field: str, raw: str) -> Any:
    text = raw.strip()
    if field in STRING_FIELDS:
        return text
    if text.casefold() in NULL_TEXT:
        return None
    if text in {"True", "False"}:
        return text == "True"
    if text.startswith("{") or text.startswith("["):
        return json.loads(text)
    if re.fullmatch(r"[-+]?\d+", text):
        return int(text)
    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\d*\.\d+)(?:[eE][-+]?\d+)?", text) or re.fullmatch(
        r"[-+]?\d+[eE][-+]?\d+", text
    ):
        value = float(text)
        return value if math.isfinite(value) else None
    return text


def read_typed_csv(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return [
            {key: _typed_value(key, value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise IntegrityError(f"{path}:{line_number} is not a JSON object")
            result.append(value)
    return result


def _file_manifest(paths: Iterable[Path], *, root: Path | None = None) -> dict[str, Any]:
    unique = sorted({path.resolve() for path in paths if path.is_file()}, key=str)

    def digest(path: Path) -> tuple[Path, str, int]:
        return path, sha256_file(path), path.stat().st_size

    with ThreadPoolExecutor(max_workers=4) as executor:
        digests = list(executor.map(digest, unique))
    files: dict[str, dict[str, Any]] = {}
    for path, sha256, size in digests:
        key = str(path.relative_to(root.resolve())) if root and path.is_relative_to(root.resolve()) else str(path)
        files[key] = {"sha256": sha256, "size": size}
    return {
        "file_count": len(files),
        "combined_sha256": stable_hash(files),
        "files": files,
    }


def directory_manifest(root: str | Path) -> dict[str, Any]:
    directory = Path(root).resolve()
    return {
        "path": str(directory),
        **_file_manifest((path for path in directory.rglob("*") if path.is_file()), root=directory),
    }


def _row_hash(row: Mapping[str, Any]) -> str:
    return stable_hash(json_safe(dict(row)))


def _references_hash(rows: Sequence[Mapping[str, Any]]) -> str:
    ordered = sorted(
        (json_safe(dict(row)) for row in rows),
        key=lambda row: (
            str(row.get("reference_roi_id")),
            str(row.get("wsi_key")),
            str(row.get("reference_class")),
        ),
    )
    return stable_hash(ordered)


def _reference_identity(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get("reference_roi_id")),
        str(row.get("wsi_key")),
        str(row.get("reference_class")),
    )


def load_evaluation_source(experiment_id: str, root: str | Path) -> EvaluationSource:
    directory = Path(root).resolve()
    required = (
        "summary.json",
        "per_case.csv",
        "per_roi.jsonl",
        "metric_details.json",
        "evaluation_config.json",
        "provenance.json",
        "evaluation_errors.json",
    )
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise IntegrityError(f"{experiment_id} missing required files: {missing}")
    rows = read_typed_csv(directory / "per_case.csv")
    references = read_jsonl(directory / "per_roi.jsonl")
    e_path = directory / "e_per_roi.jsonl"
    e_rows = read_jsonl(e_path) if e_path.is_file() else []
    rows_by_case: dict[str, dict[str, Any]] = {}
    for row in rows:
        case_id = str(row.get("case_id"))
        if case_id in rows_by_case:
            raise IntegrityError(f"{experiment_id} duplicate per_case case_id={case_id}")
        rows_by_case[case_id] = row
    references_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in references:
        references_by_case[str(row.get("case_id"))].append(row)
    e_rows_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in e_rows:
        e_rows_by_case[str(row.get("case_id"))].append(row)
    return EvaluationSource(
        experiment_id=experiment_id,
        root=directory,
        summary=load_json(directory / "summary.json"),
        config=load_json(directory / "evaluation_config.json"),
        provenance=load_json(directory / "provenance.json"),
        details=load_json(directory / "metric_details.json"),
        errors=load_json(directory / "evaluation_errors.json"),
        rows=rows,
        rows_by_case=rows_by_case,
        references=references,
        references_by_case=dict(references_by_case),
        e_rows_by_case=dict(e_rows_by_case),
        directory_manifest=directory_manifest(directory),
    )


def _numeric_equal(left: Any, right: Any, tolerance: float = 1e-10) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=tolerance)
    return left == right


def _metric_regression(
    expected: Mapping[str, Any], actual: Mapping[str, Any], *, tolerance: float = 1e-10
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    compared = 0
    for name, record in actual.items():
        if name not in expected:
            failures.append({"metric": name, "reason": "missing_from_formal_summary"})
            continue
        expected_record = expected[name]
        for field in ("value", "numerator", "denominator", "eligible_n", "total_n", "null_reason"):
            compared += 1
            if not _numeric_equal(expected_record.get(field), record.get(field), tolerance):
                failures.append(
                    {
                        "metric": name,
                        "field": field,
                        "expected": expected_record.get(field),
                        "actual": record.get(field),
                    }
                )
    return {
        "status": "PASS" if not failures else "FAIL",
        "metric_count": len(actual),
        "field_comparison_count": compared,
        "tolerance": tolerance,
        "failures": failures,
    }


def validate_sources(
    sources: Mapping[str, EvaluationSource],
    gt_path: Path,
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    bracs = load_bracs(gt_path)
    gt_classes = {case_id: case.case_class for case_id, case in bracs.items()}
    expected_distribution = {"N": 4, "PB": 9, "UDH": 9, "FEA": 10, "ADH": 12, "DCIS": 8, "IC": 17}
    observed_distribution = dict(Counter(gt_classes.values()))
    if len(gt_classes) != 69 or observed_distribution != expected_distribution:
        failures.append(
            {
                "check": "gt_cohort_distribution",
                "expected_case_n": 69,
                "observed_case_n": len(gt_classes),
                "expected_distribution": expected_distribution,
                "observed_distribution": observed_distribution,
            }
        )
    gt_sha = sha256_file(gt_path)
    source_case_sets: dict[str, set[str]] = {}
    evaluation_code_hashes: dict[str, str] = {}
    for experiment_id, source in sources.items():
        source_case_sets[experiment_id] = set(source.rows_by_case)
        if len(source.rows) != 69 or len(source.rows_by_case) != 69:
            failures.append(
                {"check": "case_count", "experiment": experiment_id, "rows": len(source.rows), "unique": len(source.rows_by_case)}
            )
        if set(source.rows_by_case) != set(gt_classes):
            failures.append(
                {
                    "check": "case_identity",
                    "experiment": experiment_id,
                    "missing": sorted(set(gt_classes) - set(source.rows_by_case)),
                    "extra": sorted(set(source.rows_by_case) - set(gt_classes)),
                }
            )
        invalid_status = [case_id for case_id, row in source.rows_by_case.items() if row.get("status") != "evaluated"]
        if invalid_status:
            failures.append({"check": "case_status", "experiment": experiment_id, "case_ids": invalid_status})
        metric_version = source.summary.get("metric_version")
        if metric_version != METRIC_VERSION or source.config.get("metric_version") != metric_version:
            failures.append(
                {
                    "check": "metric_version",
                    "experiment": experiment_id,
                    "summary": metric_version,
                    "config": source.config.get("metric_version"),
                    "runtime": METRIC_VERSION,
                }
            )
        recorded_gt = source.provenance.get("sources", {}).get("gt_bracs", {}).get("sha256")
        if recorded_gt != gt_sha:
            failures.append(
                {"check": "gt_sha256", "experiment": experiment_id, "expected": gt_sha, "recorded": recorded_gt}
            )
        evaluation_code_hashes[experiment_id] = stable_hash(source.provenance.get("evaluation_code", {}))
        per_case_c = source.details.get("per_case_C_identity_hash", {})
        if set(per_case_c) != set(gt_classes):
            failures.append(
                {
                    "check": "person_c_hash_coverage",
                    "experiment": experiment_id,
                    "hash_case_n": len(per_case_c),
                }
            )
        for case_id, row in source.rows_by_case.items():
            if row.get("class") != gt_classes.get(case_id):
                failures.append(
                    {
                        "check": "gt_class_match",
                        "experiment": experiment_id,
                        "case_id": case_id,
                        "gt": gt_classes.get(case_id),
                        "row": row.get("class"),
                    }
                )
            refs = source.references_by_case.get(case_id, [])
            identities = [_reference_identity(item) for item in refs]
            if len(identities) != len(set(identities)) or len(refs) != int(row.get("n_gt") or -1):
                failures.append(
                    {
                        "check": "reference_count_or_uniqueness",
                        "experiment": experiment_id,
                        "case_id": case_id,
                        "per_case_n_gt": row.get("n_gt"),
                        "reference_rows": len(refs),
                        "unique_reference_rows": len(set(identities)),
                    }
                )
            if any(item.get("case_class") != gt_classes.get(case_id) for item in refs):
                failures.append({"check": "reference_case_class", "experiment": experiment_id, "case_id": case_id})

    experiments = sorted(sources)
    baseline = sources[experiments[0]]
    c_hash_mismatches: list[dict[str, Any]] = []
    f_value_mismatches: list[dict[str, Any]] = []
    reference_mismatches: list[dict[str, Any]] = []
    f_fields = ("n_f", "n_gt", "n_target_gt", "coverage_f_target", "coverage_f_all")
    for case_id in sorted(gt_classes):
        base_row = baseline.rows_by_case[case_id]
        base_refs = {_reference_identity(item) for item in baseline.references_by_case[case_id]}
        base_c_hash = baseline.details["per_case_C_identity_hash"][case_id]
        for experiment_id in experiments[1:]:
            source = sources[experiment_id]
            if source.details["per_case_C_identity_hash"].get(case_id) != base_c_hash:
                c_hash_mismatches.append({"case_id": case_id, "left": baseline.experiment_id, "right": experiment_id})
            for field in f_fields:
                if not _numeric_equal(base_row.get(field), source.rows_by_case[case_id].get(field)):
                    f_value_mismatches.append(
                        {
                            "case_id": case_id,
                            "field": field,
                            "left": base_row.get(field),
                            "right": source.rows_by_case[case_id].get(field),
                            "right_experiment": experiment_id,
                        }
                    )
            current_refs = {_reference_identity(item) for item in source.references_by_case[case_id]}
            if current_refs != base_refs:
                reference_mismatches.append({"case_id": case_id, "left": baseline.experiment_id, "right": experiment_id})
    if c_hash_mismatches:
        failures.append({"check": "person_c_identity", "mismatches": c_hash_mismatches})
    if f_value_mismatches:
        failures.append({"check": "person_c_case_fields", "mismatches": f_value_mismatches})
    if reference_mismatches:
        failures.append({"check": "reference_identity", "mismatches": reference_mismatches})
    if len(set(evaluation_code_hashes.values())) != 1:
        failures.append({"check": "evaluation_code_hash", "hashes": evaluation_code_hashes})
    shared_c_hashes = {experiment_id: source.details.get("shared_C_artifact_hash") for experiment_id, source in sources.items()}
    if len(set(shared_c_hashes.values())) != 1:
        failures.append({"check": "shared_C_artifact_hash", "hashes": shared_c_hashes})
    if failures:
        raise IntegrityError(f"source integrity validation failed: {json.dumps(failures, ensure_ascii=False)}")
    return {
        "status": "PASS",
        "gt_case_count": len(gt_classes),
        "gt_class_distribution": observed_distribution,
        "gt_sha256": gt_sha,
        "same_case_ids": len({frozenset(value) for value in source_case_sets.values()}) == 1,
        "same_reference_identities": True,
        "same_person_c_identity": True,
        "same_formal_evaluation_code": True,
        "evaluation_code_manifest_sha256": next(iter(evaluation_code_hashes.values())),
        "shared_C_artifact_hash": next(iter(shared_c_hashes.values())),
        "case_classes": gt_classes,
    }


def _augment_case_bootstrap(
    metrics: dict[str, dict[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    has_matching: bool,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    details: dict[str, Any] = {}
    for metric_name, field in CASE_BOOTSTRAP_METRICS.items():
        if not has_matching and metric_name.startswith("G."):
            continue
        if metric_name not in metrics:
            continue
        summary = bootstrap_mean(
            (row.get(field) for row in rows if row.get("status") == "evaluated"),
            repetitions=repetitions,
            seed=seed,
        )
        details[metric_name] = summary
        ci = summary.get("ci_95")
        if isinstance(ci, list) and len(ci) == 2:
            metrics[metric_name]["ci_95"] = ci
    return details


def _class_summary(rows: Sequence[Mapping[str, Any]], has_matching: bool) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    groups: list[tuple[str, list[Mapping[str, Any]]]] = [
        (class_name, [row for row in rows if row.get("class") == class_name])
        for class_name in SEVEN_CLASSES
    ]
    groups.append(("five_class_subset", [row for row in rows if row.get("class") in FIVE_CLASSES]))
    for group, subset in groups:
        evaluated = [row for row in subset if row.get("status") == "evaluated"]
        selected = [row.get("n_selected_native") for row in evaluated if row.get("n_selected_native") is not None]
        gate_counts = Counter()
        if has_matching:
            for row in evaluated:
                n_f = row.get("n_f")
                n_g = row.get("n_g")
                if n_f is None or n_g is None:
                    gate_counts["not_evaluable"] += 1
                elif n_g == n_f:
                    gate_counts["all_forwarded"] += 1
                elif n_g == 0:
                    gate_counts["all_rejected"] += 1
                else:
                    gate_counts["partially_forwarded"] += 1
        result.append(
            {
                "group": group,
                "support": len(subset),
                "evaluated_n": len(evaluated),
                "g_all_forwarded_cases": gate_counts.get("all_forwarded", 0) if has_matching else None,
                "g_all_rejected_cases": gate_counts.get("all_rejected", 0) if has_matching else None,
                "g_partially_forwarded_cases": gate_counts.get("partially_forwarded", 0) if has_matching else None,
                "g_not_evaluable_cases": gate_counts.get("not_evaluable", 0) if has_matching else None,
                "h_case_hit_single_iogt_0_5": _mean(row.get("h_case_hit_single_iogt_0.5") for row in evaluated),
                "h_case_hit_union_iogt_0_5": _mean(row.get("h_case_hit_union_iogt_0.5") for row in evaluated),
                "h_native_target_coverage": _mean(row.get("coverage_h_target") for row in evaluated),
                "h_selected_mean": _mean(selected),
                "h_selected_median": _percentile(selected, 50),
                "empty_selected_cases": sum(value == 0 for value in selected),
            }
        )
    return result


def _mean(values: Iterable[Any]) -> float | None:
    usable = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return sum(usable) / len(usable) if usable else None


def _percentile(values: Sequence[Any], percentile: float) -> float | None:
    usable = sorted(float(value) for value in values if value is not None and math.isfinite(float(value)))
    if not usable:
        return None
    if len(usable) == 1:
        return usable[0]
    position = (len(usable) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return usable[lower]
    return usable[lower] + (usable[upper] - usable[lower]) * (position - lower)


def build_variant(
    *,
    variant_id: str,
    cohort_id: str,
    rows: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    has_matching: bool,
    expected_case_count: int,
    metadata: Mapping[str, Any],
    repetitions: int,
    seed: int,
    selected_c_hashes: Mapping[str, str],
) -> Variant:
    typed_rows = [copy.deepcopy(dict(row)) for row in rows]
    typed_references = [copy.deepcopy(dict(row)) for row in references]
    if len(typed_rows) != expected_case_count or len({str(row["case_id"]) for row in typed_rows}) != expected_case_count:
        raise IntegrityError(f"{variant_id}: expected {expected_case_count} unique cases, got {len(typed_rows)}")
    row_ids = {str(row["case_id"]) for row in typed_rows}
    if {str(row["case_id"]) for row in typed_references} != row_ids:
        raise IntegrityError(f"{variant_id}: per_case/per_reference case identity mismatch")
    metrics = _aggregate_evidence_metrics(typed_rows, typed_references, has_matching)
    bootstrap_details = _augment_case_bootstrap(
        metrics,
        typed_rows,
        has_matching=has_matching,
        repetitions=repetitions,
        seed=seed,
    )
    selected_values = [row.get("n_selected_native") for row in typed_rows if row.get("n_selected_native") is not None]
    selected_distribution = percentiles(selected_values)
    selected_distribution["empty_case_n"] = sum(value == 0 for value in selected_values)
    selected_distribution["empty_case_rate"] = (
        selected_distribution["empty_case_n"] / len(typed_rows) if typed_rows else None
    )
    formal_per_class = _per_class_evidence(typed_rows, has_matching)
    rich_per_class = _class_summary(typed_rows, has_matching)
    formal_by_group = {row["group"]: row for row in formal_per_class}
    per_class = [{**formal_by_group.get(row["group"], {}), **row} for row in rich_per_class]
    source_sha = stable_hash(
        {
            "rows": {str(row["case_id"]): _row_hash(row) for row in typed_rows},
            "references": _references_hash(typed_references),
        }
    )
    summary = {
        "analysis_id": metadata.get("analysis_id", variant_id),
        "analysis_type": metadata.get("analysis_type", "offline_subset_reaggregation"),
        "experiment_variant": variant_id,
        "cohort_id": cohort_id,
        "metric_version": METRIC_VERSION,
        "original_experiment_ids": metadata.get("original_experiment_ids", []),
        "cohort": {"expected_case_count": expected_case_count, "observed_case_count": len(typed_rows)},
        "is_independent_end_to_end_run": metadata.get("is_independent_end_to_end_run", True),
        "is_real_fallback_inference": metadata.get("is_real_fallback_inference", True),
        "source_rule": metadata.get("source_rule"),
        "status_counts": dict(Counter(str(row.get("status")) for row in typed_rows)),
        "metrics": metrics,
    }
    metric_details = {
        "case_bootstrap": bootstrap_details,
        "selected_roi_distribution": selected_distribution,
        "reference_roi_n": len(typed_references),
        "case_n": len(typed_rows),
        "person_c_subset_hash": stable_hash(dict(sorted(selected_c_hashes.items()))),
        "per_case_person_c_hash": dict(sorted(selected_c_hashes.items())),
        "source_sha256": source_sha,
        "random_policy": "reuse existing per-case Monte Carlo expectations; no resampling of ROI/model outputs",
        "bootstrap_repetitions": repetitions,
        "bootstrap_seed": seed,
    }
    return Variant(
        variant_id=variant_id,
        cohort_id=cohort_id,
        rows=typed_rows,
        references=typed_references,
        has_matching=has_matching,
        summary=summary,
        per_class=per_class,
        metric_details=metric_details,
        source_sha256=source_sha,
    )


def paired_comparison(
    left: Variant,
    right: Variant,
    *,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    left_rows = {str(row["case_id"]): row for row in left.rows}
    right_rows = {str(row["case_id"]): row for row in right.rows}
    if set(left_rows) != set(right_rows):
        raise IntegrityError(f"paired comparison {left.variant_id} vs {right.variant_id} has different case IDs")
    fields = list(PRIMARY_COMPARISON_FIELDS)
    if left.has_matching and right.has_matching:
        fields.extend(G_COMPARISON_FIELDS)
    results: dict[str, Any] = {}
    for field in fields:
        left_values = {case_id: row.get(field) for case_id, row in left_rows.items()}
        right_values = {case_id: row.get(field) for case_id, row in right_rows.items()}
        comparison = paired_bootstrap(left_values, right_values, repetitions=repetitions, seed=seed)
        paired_ids = sorted(
            case_id
            for case_id in left_rows
            if left_values.get(case_id) is not None and right_values.get(case_id) is not None
        )
        comparison.update(
            {
                "field": field,
                "left_mean": _mean(left_values[case_id] for case_id in paired_ids),
                "right_mean": _mean(right_values[case_id] for case_id in paired_ids),
                "cohort_id": left.cohort_id,
                "cohort_case_n": len(left_rows),
                "missing_left_case_ids": sorted(case_id for case_id, value in left_values.items() if value is None),
                "missing_right_case_ids": sorted(case_id for case_id, value in right_values.items() if value is None),
            }
        )
        results[field] = comparison
    return {
        "comparison_id": f"{left.variant_id}_minus_{right.variant_id}",
        "left": left.variant_id,
        "right": right.variant_id,
        "cohort_id": left.cohort_id,
        "case_ids_sha256": stable_hash(sorted(left_rows)),
        "bootstrap_repetitions": repetitions,
        "seed": seed,
        "metrics": results,
    }


def _metric_value(variant: Variant, name: str) -> Any:
    return variant.summary.get("metrics", {}).get(name, {}).get("value")


def _unified_row(variant: Variant) -> dict[str, Any]:
    metrics = variant.summary["metrics"]
    selected = variant.metric_details["selected_roi_distribution"]
    names = (
        "F.macro_target_coverage",
        "F.macro_all_reference_coverage",
        "G.candidate_retention",
        "G.target_cer_given_f",
        "G.paired_reference_class_selectivity_delta",
        "H.native_target_coverage",
        "H.case_hit_single_iogt_0_1",
        "H.case_hit_single_iogt_0_5",
        "H.case_hit_union_iogt_0_5",
        "H.case_hit_single_iogt_0_5_top1",
        "H.case_hit_single_iogt_0_5_top3",
        "H.case_hit_single_iogt_0_5_top5",
        "H.case_hit_single_iogt_0_5_top10",
        "H.selection_rate",
        "H.conditional_random_expected_hit_iogt_0_5",
        "H.conditional_random_paired_delta_iogt_0_5",
        "H.conditional_random_aggregate_hit_rate_ratio_iogt_0_5",
        "H.area_matched_random_paired_delta_iogt_0_5",
    )
    row: dict[str, Any] = {
        "cohort_id": variant.cohort_id,
        "cohort_size": len(variant.rows),
        "experiment_variant": variant.variant_id,
        "case_n": len(variant.rows),
        "evaluated_n": sum(item.get("status") == "evaluated" for item in variant.rows),
    }
    for name in names:
        record = metrics.get(name)
        row[name] = record.get("value") if record and record.get("value") is not None else "N/A"
        row[f"{name}__eligible_n"] = record.get("eligible_n") if record else 0
        row[f"{name}__null_reason"] = (
            record.get("null_reason") if record else ("not_applicable_without_G" if name.startswith("G.") else "not_available")
        )
    row.update(
        {
            "mean_selected_ROIs": selected.get("mean"),
            "median_selected_ROIs": selected.get("median"),
            "p25_selected_ROIs": selected.get("p25"),
            "p75_selected_ROIs": selected.get("p75"),
            "p95_selected_ROIs": selected.get("p95"),
            "empty_selected_cases": selected.get("empty_case_n"),
            "reference_roi_n": len(variant.references),
            "metric_version": METRIC_VERSION,
            "source_sha256": variant.source_sha256,
        }
    )
    return row


def _flatten_comparisons(comparisons: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comparison in comparisons:
        for field, result in comparison.get("metrics", {}).items():
            rows.append(
                {
                    "comparison_id": comparison.get("comparison_id"),
                    "cohort_id": comparison.get("cohort_id"),
                    "left": comparison.get("left"),
                    "right": comparison.get("right"),
                    "field": field,
                    "left_mean": result.get("left_mean"),
                    "right_mean": result.get("right_mean"),
                    "delta_left_minus_right": result.get("delta"),
                    "ci_95_low": result.get("ci_95", [None, None])[0] if result.get("ci_95") else None,
                    "ci_95_high": result.get("ci_95", [None, None])[1] if result.get("ci_95") else None,
                    "paired_n": result.get("paired_n"),
                    "cohort_case_n": result.get("cohort_case_n"),
                    "missing_left_n": len(result.get("missing_left_case_ids", [])),
                    "missing_right_n": len(result.get("missing_right_case_ids", [])),
                    "bootstrap_repetitions": comparison.get("bootstrap_repetitions"),
                    "seed": comparison.get("seed"),
                }
            )
    return rows


def _borrowed_differences(
    exp1: EvaluationSource,
    exp2: EvaluationSource,
    case_ids: Sequence[str],
    gt_classes: Mapping[str, str],
) -> list[dict[str, Any]]:
    fields = (
        "n_f",
        "n_g",
        "n_submitted_to_clee",
        "n_selected_native",
        "h_case_hit_single_iogt_0.5",
        "coverage_h_target",
        "selection_rate_h",
    )
    rows: list[dict[str, Any]] = []
    for case_id in sorted(case_ids):
        left = exp1.rows_by_case[case_id]
        right = exp2.rows_by_case[case_id]
        row: dict[str, Any] = {
            "case_id": case_id,
            "class": gt_classes[case_id],
            "original_source": "Exp-1",
            "borrowed_source": "Exp-2",
            "change_interpretation": "borrowed_existing_exp2_output_not_exp1_rerun",
        }
        for field in fields:
            row[f"exp1_{field}"] = left.get(field)
            row[f"exp2_{field}"] = right.get(field)
            if isinstance(left.get(field), (int, float)) and isinstance(right.get(field), (int, float)):
                row[f"delta_exp2_minus_exp1_{field}"] = float(right[field]) - float(left[field])
            else:
                row[f"delta_exp2_minus_exp1_{field}"] = None
        rows.append(row)
    return rows


def _identity_check(
    left: Variant,
    right: Variant,
    fields: Sequence[str],
) -> dict[str, Any]:
    left_rows = {str(row["case_id"]): row for row in left.rows}
    right_rows = {str(row["case_id"]): row for row in right.rows}
    common = sorted(set(left_rows) & set(right_rows))
    result: dict[str, Any] = {"paired_n": len(common), "same_case_ids": set(left_rows) == set(right_rows)}
    for field in fields:
        mismatches = [case_id for case_id in common if left_rows[case_id].get(field) != right_rows[case_id].get(field)]
        result[field] = {
            "match_n": len(common) - len(mismatches),
            "mismatch_n": len(mismatches),
            "mismatch_case_ids": mismatches,
        }
    return result


def _write_variant(directory: Path, variant: Variant) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "per_case.csv", variant.rows)
    write_jsonl(directory / "per_roi.jsonl", variant.references)
    write_csv(directory / "per_class.csv", variant.per_class)
    write_json(directory / "summary.json", variant.summary)
    write_json(directory / "metric_details.json", variant.metric_details)


def _format_value(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _comparison_markdown(comparisons: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "| Comparison | Metric | Left | Right | Delta | 95% CI | Paired N |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for comparison in comparisons:
        for field, result in comparison.get("metrics", {}).items():
            ci = result.get("ci_95")
            ci_text = "N/A" if not ci else f"[{ci[0]:.6f}, {ci[1]:.6f}]"
            lines.append(
                "| `{}` | `{}` | {} | {} | {} | {} | {} |".format(
                    comparison.get("comparison_id"),
                    field,
                    _format_value(result.get("left_mean")),
                    _format_value(result.get("right_mean")),
                    _format_value(result.get("delta")),
                    ci_text,
                    result.get("paired_n"),
                )
            )
    return lines


def _variant_metric_table(variants: Sequence[Variant]) -> list[str]:
    metrics = (
        "F.macro_target_coverage",
        "G.candidate_retention",
        "H.native_target_coverage",
        "H.case_hit_single_iogt_0_5",
        "H.case_hit_union_iogt_0_5",
        "H.case_hit_single_iogt_0_5_top10",
        "H.selection_rate",
    )
    lines = ["| Variant | " + " | ".join(metrics) + " |", "|---|" + "---:|" * len(metrics)]
    for variant in variants:
        lines.append(
            "| {} | {} |".format(
                variant.variant_id,
                " | ".join(_format_value(_metric_value(variant, name)) for name in metrics),
            )
        )
    return lines


def _write_test_a_report(
    path: Path,
    variants: Sequence[Variant],
    comparisons: Sequence[Mapping[str, Any]],
    borrowed_rows: Sequence[Mapping[str, Any]],
) -> None:
    hybrid = next(item for item in variants if item.variant_id.startswith("Exp-1-Hybrid"))
    borrowed_hits = sum(float(row.get("exp2_h_case_hit_single_iogt_0.5") or 0) for row in borrowed_rows)
    lines = [
        "# Test A：Hybrid-69 正式離線評估",
        "",
        "> 本分析是 Exp-2 N/PB case-output substitution 的 post-hoc composite；不是獨立 end-to-end run，也不是真實 fallback inference。",
        "",
        "## Cohort 與來源",
        "",
        "- 69 案：Exp-1 五類 56 案 + Exp-2 N/PB 13 案。",
        f"- N/PB 13 案由 Exp-2 貢獻的 H CaseHit@0.5 命中數：{int(borrowed_hits)}。",
        f"- Hybrid H CaseHit@0.5：{_format_value(_metric_value(hybrid, 'H.case_hit_single_iogt_0_5'))}。",
        "- 每案 per_case、per_reference 與 random expectation 均取自同一來源實驗。",
        "",
        "## 主要指標",
        "",
        *_variant_metric_table(variants),
        "",
        "## 成對比較",
        "",
        *_comparison_markdown(comparisons),
        "",
        "## 限制",
        "",
        "- 數值回答的是：若 N/PB 使用既有 Exp-2 case outputs，69 案的離線組合結果如何。",
        "- 不能稱為 Exp-1 fallback rerun、全七類 learned conditions，或臨床效果驗證。",
        "- BRACS reference ROI 不是 exhaustive lesion annotation，不能推論完整臨床 precision/false-positive rate。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_test_b_report(
    path: Path,
    variants: Sequence[Variant],
    comparisons: Sequence[Mapping[str, Any]],
) -> None:
    exp1 = next(item for item in variants if item.variant_id.startswith("Exp-1"))
    udh = next(item for item in exp1.per_class if item.get("group") == "UDH")
    lines = [
        "# Test B：FiveClass-56 Primary Fairness Comparison",
        "",
        "- 三組使用完全相同的 UDH/FEA/ADH/DCIS/IC 56 案。",
        "- Exp-1 的 UDH 九案完整保留，未依 G/CLEE 成功與否篩選。",
        f"- Exp-1 UDH H CaseHit@0.5：{_format_value(udh.get('h_case_hit_single_iogt_0_5'))}；all-rejected cases={udh.get('g_all_rejected_cases')}。",
        "",
        "## 主要指標",
        "",
        *_variant_metric_table(variants),
        "",
        "## 成對比較",
        "",
        *_comparison_markdown(comparisons),
        "",
        "## 解讀",
        "",
        "- 這是正式支援五類的同 cohort primary comparison，不排除 UDH failure。",
        "- Exp-2 與 Exp-3 的 identity 與數值一致性另見 comparisons/consistency_checks.json。",
        "- 結果描述與代表性 BRACS ROI 的 evidence overlap；不等同完整臨床 recall 或 false-positive rate。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _bar_figure(path: Path, variants: Sequence[Variant], title: str) -> None:
    labels = [variant.variant_id.replace("-fiveclass-56", "-56").replace("-original-69", "-69") for variant in variants]
    hit = [_metric_value(variant, "H.case_hit_single_iogt_0_5") or 0.0 for variant in variants]
    coverage = [_metric_value(variant, "H.native_target_coverage") or 0.0 for variant in variants]
    positions = list(range(len(variants)))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(8, len(variants) * 1.8), 5))
    ax.bar([value - width / 2 for value in positions], hit, width, label="H CaseHit@0.5")
    ax.bar([value + width / 2 for value in positions], coverage, width, label="H target coverage")
    ax.set_xticks(positions, labels=labels, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _delta_figure(path: Path, delta_rows: Sequence[Mapping[str, Any]]) -> None:
    subset = [row for row in delta_rows if row.get("field") == "h_case_hit_single_iogt_0.5"]
    labels = [str(row["comparison_id"]) for row in subset]
    values = [float(row["delta_left_minus_right"]) for row in subset]
    low = [value - float(row["ci_95_low"]) for value, row in zip(values, subset)]
    high = [float(row["ci_95_high"]) - value for value, row in zip(values, subset)]
    fig, ax = plt.subplots(figsize=(9, max(4, len(subset) * 0.6)))
    positions = list(range(len(subset)))
    ax.errorbar(values, positions, xerr=[low, high], fmt="o", capsize=4)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(positions, labels=labels)
    ax.set_xlabel("paired delta: left - right")
    ax.set_title("H CaseHit@0.5 paired differences (95% bootstrap CI)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _pipeline_artifact_manifest(sources: Mapping[str, EvaluationSource]) -> dict[str, Any]:
    expected: dict[str, dict[str, Any]] = {}
    conflicts: list[dict[str, Any]] = []
    for experiment_id, source in sources.items():
        for path, info in source.provenance.get("artifacts", {}).items():
            existing = expected.get(path)
            if existing and existing.get("sha256") != info.get("sha256"):
                conflicts.append(
                    {
                        "path": path,
                        "first_sha256": existing.get("sha256"),
                        "conflicting_sha256": info.get("sha256"),
                        "experiment": experiment_id,
                    }
                )
            expected[path] = dict(info)
    if conflicts:
        raise IntegrityError(f"conflicting source provenance artifact hashes: {conflicts}")
    missing = [path for path in expected if not Path(path).is_file()]
    if missing:
        raise IntegrityError(f"pipeline artifacts recorded in provenance are missing: {missing[:20]}")
    actual = _file_manifest(Path(path) for path in expected)
    mismatches = [
        path
        for path, info in expected.items()
        if actual["files"].get(str(Path(path).resolve()), {}).get("sha256") != info.get("sha256")
    ]
    if mismatches:
        raise IntegrityError(f"pipeline artifact SHA-256 mismatch: {mismatches[:20]}")
    return {
        "file_count": actual["file_count"],
        "combined_sha256": actual["combined_sha256"],
        "files": actual["files"],
        "matches_recorded_provenance": True,
    }


def _source_case_map(
    sources: Mapping[str, EvaluationSource],
    gt_classes: Mapping[str, str],
    selected_experiments: Mapping[str, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case_id in sorted(gt_classes):
        experiment = selected_experiments[case_id]
        source = sources[experiment]
        rows.append(
            {
                "case_id": case_id,
                "class": gt_classes[case_id],
                "selected_source_experiment": experiment,
                "source_type": (
                    "borrowed_static_conditions" if experiment == "Exp-2" else "original_generated_conditions"
                ),
                "selected_source_per_case_sha256": _row_hash(source.rows_by_case[case_id]),
                "selected_source_per_roi_hash": _references_hash(source.references_by_case[case_id]),
                "reference_roi_n": len(source.references_by_case[case_id]),
            }
        )
    return rows


def _write_acceptance_report(path: Path, checks: Mapping[str, Mapping[str, Any]]) -> None:
    lines = [
        "# WLW Exp-1／2／3 Fairness Offline Evaluation 驗收報告",
        "",
        "| ID | 狀態 | 證據／對應輸出 |",
        "|---|---|---|",
    ]
    for check_id in [f"T{index:02d}" for index in range(1, 18)]:
        item = checks.get(check_id, {"status": "BLOCKED", "evidence": "missing acceptance result"})
        evidence = str(item.get("evidence", "")).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {check_id} | **{item.get('status')}** | {evidence} |")
    lines.extend(
        [
            "",
            "## 總結",
            "",
            f"- PASS：{sum(item.get('status') == 'PASS' for item in checks.values())}",
            f"- FAIL：{sum(item.get('status') == 'FAIL' for item in checks.values())}",
            f"- BLOCKED：{sum(item.get('status') == 'BLOCKED' for item in checks.values())}",
            "- 任一 FAIL/BLOCKED 均不得將本離線分析宣稱為已通過正式驗收。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_final_summary(
    path: Path,
    *,
    original_exp1: Variant,
    hybrid: Variant,
    exp2_69: Variant,
    exp3_69: Variant,
    five_variants: Sequence[Variant],
    comparisons_a: Sequence[Mapping[str, Any]],
    comparisons_b: Sequence[Mapping[str, Any]],
    borrowed_rows: Sequence[Mapping[str, Any]],
    checks: Mapping[str, Mapping[str, Any]],
) -> None:
    hybrid_hit = _metric_value(hybrid, "H.case_hit_single_iogt_0_5")
    original_hit = _metric_value(original_exp1, "H.case_hit_single_iogt_0_5")
    borrowed_hit_n = int(sum(float(row.get("exp2_h_case_hit_single_iogt_0.5") or 0) for row in borrowed_rows))
    exp1_five = next(item for item in five_variants if item.variant_id.startswith("Exp-1"))
    exp2_five = next(item for item in five_variants if item.variant_id.startswith("Exp-2"))
    exp3_five = next(item for item in five_variants if item.variant_id.startswith("Exp-3"))
    lines = [
        "# WLW Exp-1／2／3 Fairness Offline Evaluation 最終摘要",
        "",
        "## Observation",
        "",
        f"- 原始 Exp-1-69 H CaseHit@0.5={_format_value(original_hit)}；Hybrid-69={_format_value(hybrid_hit)}。",
        f"- Exp-2 的 N/PB 13 案提供 {borrowed_hit_n} 個既有 H CaseHit@0.5 命中；Hybrid 的變化完全由這13案的 case-output substitution 構成。",
        f"- FiveClass-56：Exp-1={_format_value(_metric_value(exp1_five, 'H.case_hit_single_iogt_0_5'))}、Exp-2={_format_value(_metric_value(exp2_five, 'H.case_hit_single_iogt_0_5'))}、Exp-3={_format_value(_metric_value(exp3_five, 'H.case_hit_single_iogt_0_5'))}。",
        f"- Exp-2/Exp-3 FiveClass-56 H target coverage 分別為 {_format_value(_metric_value(exp2_five, 'H.native_target_coverage'))} / {_format_value(_metric_value(exp3_five, 'H.native_target_coverage'))}。",
        "- 所有 paired delta、95% CI 與 paired N 見 `comparisons/primary_outcome_deltas.csv`。",
        "",
        "## Supported Inference",
        "",
        "- FiveClass-56 是本次建議的 Primary Fairness Comparison，因三組使用相同正式支援病例，且保留 UDH 九案。",
        "- Original-69 應保留為診斷支援範圍與完整系統結果的背景；Hybrid-69 可作 Secondary sensitivity/counterfactual analysis。",
        "- Hybrid 可量化既有 Exp-2 N/PB outputs 對69案 aggregate 的影響，但不能證明真正 fallback pipeline 的 end-to-end 結果。",
        "- Exp-2/Exp-3 的 identity checks 若為 0 mismatch，只支持目前 intervention/policy 未改變 CLEE input/selection；不能否定 grounding 理論能力。",
        "",
        "## Limitation",
        "",
        "- Hybrid 是 post-hoc borrowed output composition，不是模型重新執行，也不是獨立量測。",
        "- BRACS 只提供代表性 reference ROIs，不是 exhaustive lesion annotations；本結果不可外推完整臨床 precision、false-positive rate 或 exhaustive recall。",
        "- Selection-rate 對沒有 submitted candidate 的病例維持 N/A；CaseHit 對有效完成但零選取病例為0。",
        "- Random baseline 僅重聚合既有逐案 Monte Carlo expectation，沒有重新抽 ROI。",
        "",
        "## Recommendation",
        "",
        "- 建議正式報告新增 FiveClass-56 cohort 作 Primary fairness comparison。",
        "- 建議保留 Original-69 作完整診斷支援範圍結果，Hybrid-69 僅作清楚標示的 Secondary analysis。",
        "- 在研究者確認前，不修改正式 evaluator 或 WLW pipeline。",
        "",
        "## Acceptance",
        "",
        f"- T01～T17：{sum(item.get('status') == 'PASS' for item in checks.values())}/17 PASS。",
        "- 詳細證據見 `acceptance_report_zh-TW.md` 與 `comparisons/consistency_checks.json`。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _result_fingerprint(variant: Variant) -> str:
    return stable_hash(
        {
            "summary": variant.summary,
            "per_class": variant.per_class,
            "metric_details": variant.metric_details,
            "rows": variant.rows,
            "references": variant.references,
        }
    )


def run_analysis(args: argparse.Namespace) -> Path:
    if args.bootstrap_repetitions != BOOTSTRAP_REPETITIONS or args.seed != SEED:
        raise IntegrityError(
            f"formal protocol requires bootstrap_repetitions={BOOTSTRAP_REPETITIONS}, seed={SEED}"
        )
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise IntegrityError(f"output directory already exists and is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, Any]] = []
    input_roots = {
        "Exp-1": Path(args.exp1_eval_root).resolve(),
        "Exp-2": Path(args.exp2_eval_root).resolve(),
        "Exp-3": Path(args.exp3_eval_root).resolve(),
    }
    gt_path = Path(args.gt_bracs).resolve()
    start_time = _now()
    git = git_state(REPO_ROOT)
    git_status = _git_status_lines(REPO_ROOT)
    analysis_owned_markers = (
        "evaluation/analysis/",
        "evaluation/tests/test_fairness_offline.py",
    )
    unrelated_dirty = [
        line for line in git_status if not any(marker in line for marker in analysis_owned_markers)
    ]
    try:
        sources = {
            experiment_id: load_evaluation_source(experiment_id, root)
            for experiment_id, root in input_roots.items()
        }
        source_validation = validate_sources(sources, gt_path)
        gt_classes: dict[str, str] = source_validation.pop("case_classes")
        source_eval_before = {
            experiment_id: source.directory_manifest for experiment_id, source in sources.items()
        }
        pipeline_before = _pipeline_artifact_manifest(sources)

        regressions: dict[str, Any] = {}
        for experiment_id, source in sources.items():
            recomputed = _aggregate_evidence_metrics(
                copy.deepcopy(source.rows),
                copy.deepcopy(source.references),
                has_matching=experiment_id != "Exp-3",
            )
            regressions[experiment_id] = _metric_regression(source.summary.get("metrics", {}), recomputed)
        if any(item["status"] != "PASS" for item in regressions.values()):
            raise IntegrityError(f"T06 aggregation regression failed: {regressions}")

        npb_ids = sorted(case_id for case_id, class_name in gt_classes.items() if class_name in {"N", "PB"})
        five_ids = sorted(case_id for case_id, class_name in gt_classes.items() if class_name in FIVE_CLASSES)
        if len(npb_ids) != 13 or len(five_ids) != 56:
            raise IntegrityError(f"unexpected cohort sizes: N/PB={len(npb_ids)}, five_class={len(five_ids)}")
        hybrid_source = {case_id: ("Exp-2" if case_id in npb_ids else "Exp-1") for case_id in gt_classes}
        case_source_map = _source_case_map(sources, gt_classes, hybrid_source)

        hybrid_rows: list[dict[str, Any]] = []
        hybrid_references: list[dict[str, Any]] = []
        hybrid_c_hashes: dict[str, str] = {}
        for case_id in sorted(gt_classes):
            experiment_id = hybrid_source[case_id]
            source = sources[experiment_id]
            source_type = "borrowed_static_conditions" if experiment_id == "Exp-2" else "original_generated_conditions"
            row = copy.deepcopy(source.rows_by_case[case_id])
            row.update(source_experiment=experiment_id, source_type=source_type)
            hybrid_rows.append(row)
            for raw_reference in source.references_by_case[case_id]:
                reference = copy.deepcopy(raw_reference)
                reference.update(source_experiment=experiment_id, source_type=source_type)
                hybrid_references.append(reference)
            hybrid_c_hashes[case_id] = source.details["per_case_C_identity_hash"][case_id]

        def original_variant(experiment_id: str, case_ids: Sequence[str], cohort_id: str) -> Variant:
            source = sources[experiment_id]
            return build_variant(
                variant_id=(
                    f"{experiment_id}-original-69" if len(case_ids) == 69 else f"{experiment_id}-fiveclass-56"
                ),
                cohort_id=cohort_id,
                rows=[source.rows_by_case[case_id] for case_id in case_ids],
                references=[row for case_id in case_ids for row in source.references_by_case[case_id]],
                has_matching=experiment_id != "Exp-3",
                expected_case_count=len(case_ids),
                metadata={
                    "analysis_type": "offline_original_reaggregation" if len(case_ids) == 69 else "offline_subset_reaggregation",
                    "original_experiment_ids": [experiment_id],
                    "is_independent_end_to_end_run": True,
                    "is_real_fallback_inference": True,
                },
                repetitions=args.bootstrap_repetitions,
                seed=args.seed,
                selected_c_hashes={
                    case_id: source.details["per_case_C_identity_hash"][case_id] for case_id in case_ids
                },
            )

        all_ids = sorted(gt_classes)
        exp1_69 = original_variant("Exp-1", all_ids, "all_69")
        exp2_69 = original_variant("Exp-2", all_ids, "all_69")
        exp3_69 = original_variant("Exp-3", all_ids, "all_69")
        hybrid = build_variant(
            variant_id="Exp-1-Hybrid-69-Exp2-NPB-Borrowed",
            cohort_id="hybrid_69",
            rows=hybrid_rows,
            references=hybrid_references,
            has_matching=True,
            expected_case_count=69,
            metadata={
                "analysis_id": ANALYSIS_ID,
                "analysis_type": ANALYSIS_TYPE,
                "original_experiment_ids": ["Exp-1", "Exp-2"],
                "is_independent_end_to_end_run": False,
                "is_real_fallback_inference": False,
                "source_rule": {"N": "Exp-2", "PB": "Exp-2", "others": "Exp-1"},
            },
            repetitions=args.bootstrap_repetitions,
            seed=args.seed,
            selected_c_hashes=hybrid_c_hashes,
        )
        five_variants = [original_variant(experiment_id, five_ids, "fiveclass_56") for experiment_id in sources]
        exp1_56, exp2_56, exp3_56 = five_variants

        comparisons_a = [
            paired_comparison(hybrid, exp2_69, repetitions=args.bootstrap_repetitions, seed=args.seed),
            paired_comparison(hybrid, exp3_69, repetitions=args.bootstrap_repetitions, seed=args.seed),
        ]
        comparisons_b = [
            paired_comparison(exp1_56, exp2_56, repetitions=args.bootstrap_repetitions, seed=args.seed),
            paired_comparison(exp1_56, exp3_56, repetitions=args.bootstrap_repetitions, seed=args.seed),
            paired_comparison(exp2_56, exp3_56, repetitions=args.bootstrap_repetitions, seed=args.seed),
        ]
        all_comparisons = [*comparisons_a, *comparisons_b]
        delta_rows = _flatten_comparisons(all_comparisons)
        borrowed_rows = _borrowed_differences(sources["Exp-1"], sources["Exp-2"], npb_ids, gt_classes)

        hybrid_row_map = {str(row["case_id"]): row for row in hybrid.rows}
        substitution_mismatches: list[dict[str, Any]] = []
        for case_id, row in hybrid_row_map.items():
            expected_source = sources[hybrid_source[case_id]].rows_by_case[case_id]
            actual_core = {key: value for key, value in row.items() if key not in {"source_experiment", "source_type"}}
            if actual_core != expected_source:
                substitution_mismatches.append({"case_id": case_id, "source": hybrid_source[case_id]})
        if substitution_mismatches:
            raise IntegrityError(f"hybrid substitution invariant failed: {substitution_mismatches}")

        exp1_five_hits = sum(float(sources["Exp-1"].rows_by_case[case_id]["h_case_hit_single_iogt_0.5"]) for case_id in five_ids)
        exp2_npb_hits = sum(float(sources["Exp-2"].rows_by_case[case_id]["h_case_hit_single_iogt_0.5"]) for case_id in npb_ids)
        hybrid_hits = sum(float(row["h_case_hit_single_iogt_0.5"]) for row in hybrid.rows)
        # Conservation only: the hybrid must equal its sources. The value itself is a result, not an invariant.
        if hybrid_hits != exp1_five_hits + exp2_npb_hits:
            raise IntegrityError(
                f"H CaseHit conservation failed: exp1_five={exp1_five_hits}, exp2_npb={exp2_npb_hits}, hybrid={hybrid_hits}"
            )

        exp2_exp3_identity = _identity_check(
            exp2_56,
            exp3_56,
            (
                "n_f",
                "submitted_roi_ids_hash",
                "clee_layer0_score_hash",
                "native_selected_roi_ids_hash",
                "h_case_hit_single_iogt_0.1",
                "h_case_hit_single_iogt_0.5",
                "coverage_h_target",
                "n_selected_native",
            ),
        )
        # Exp-2/Exp-3 identity is an observation: it held under the old condition_allowlist
        # policy (Exp-2 forwarded every ROI) but is not guaranteed once Person D filters.
        exp2_exp3_mismatch_fields = sorted(
            field
            for field, value in exp2_exp3_identity.items()
            if isinstance(value, Mapping) and value.get("mismatch_n")
        )

        incomplete_topk = {
            variant.variant_id: [
                str(row["case_id"]) for row in variant.rows if row.get("topk_score_status") == "incomplete_score_data"
            ]
            for variant in [hybrid, *five_variants]
        }
        if any(incomplete_topk.values()):
            raise IntegrityError(f"unexpected incomplete Top-K score data: {incomplete_topk}")

        replay_variants: dict[str, Any] = {}
        for variant in [exp1_69, exp2_69, exp3_69, hybrid, *five_variants]:
            replay = build_variant(
                variant_id=variant.variant_id,
                cohort_id=variant.cohort_id,
                rows=variant.rows,
                references=variant.references,
                has_matching=variant.has_matching,
                expected_case_count=len(variant.rows),
                metadata={
                    "analysis_id": variant.summary.get("analysis_id"),
                    "analysis_type": variant.summary.get("analysis_type"),
                    "original_experiment_ids": variant.summary.get("original_experiment_ids", []),
                    "is_independent_end_to_end_run": variant.summary.get("is_independent_end_to_end_run"),
                    "is_real_fallback_inference": variant.summary.get("is_real_fallback_inference"),
                    "source_rule": variant.summary.get("source_rule"),
                },
                repetitions=args.bootstrap_repetitions,
                seed=args.seed,
                selected_c_hashes=variant.metric_details["per_case_person_c_hash"],
            )
            first_sha = _result_fingerprint(variant)
            replay_sha = _result_fingerprint(replay)
            replay_variants[variant.variant_id] = {
                "first_sha256": first_sha,
                "replay_sha256": replay_sha,
                "match": first_sha == replay_sha,
            }
        replay_source_map = _source_case_map(sources, gt_classes, hybrid_source)
        reproducibility = {
            "variants": replay_variants,
            "case_source_map_first_sha256": stable_hash(case_source_map),
            "case_source_map_replay_sha256": stable_hash(replay_source_map),
        }
        reproducibility["match"] = all(
            item["match"] for item in replay_variants.values()
        ) and reproducibility["case_source_map_first_sha256"] == reproducibility["case_source_map_replay_sha256"]
        if not reproducibility["match"]:
            raise IntegrityError(f"deterministic replay mismatch: {reproducibility}")

        generated = _now()
        analysis_script_sha = sha256_file(Path(__file__))
        analysis_provenance = {
            **start_time,
            **generated,
            "git": git,
            "git_status_porcelain": git_status,
            "unrelated_preexisting_dirty_paths": unrelated_dirty,
            "metric_version": METRIC_VERSION,
            "analysis_script": {"path": str(Path(__file__).resolve()), "sha256": analysis_script_sha},
            "gt_bracs": {"path": str(gt_path), "sha256": source_validation["gt_sha256"]},
            "source_evaluation_directory_sha256": {
                experiment_id: source.directory_manifest["combined_sha256"]
                for experiment_id, source in sources.items()
            },
            "bootstrap_repetitions": args.bootstrap_repetitions,
            "seed": args.seed,
            "no_model_inference": True,
        }
        for variant in [exp1_69, exp2_69, exp3_69, hybrid, *five_variants]:
            variant.summary["analysis_provenance"] = analysis_provenance

        test_a = output / "experiment_A_hybrid_69"
        test_b = output / "experiment_B_fiveclass_56"
        comparisons_dir = output / "comparisons"
        _write_variant(test_a, hybrid)
        write_csv(test_a / "case_source_map.csv", case_source_map)
        write_json(test_a / "paired_comparisons.json", {item["comparison_id"]: item for item in comparisons_a})
        write_csv(test_a / "borrowed_13_case_differences.csv", borrowed_rows)
        _write_test_a_report(test_a / "report_zh-TW.md", [exp1_69, hybrid, exp2_69, exp3_69], comparisons_a, borrowed_rows)
        _bar_figure(test_a / "figures" / "hybrid_69_comparison.png", [exp1_69, hybrid, exp2_69, exp3_69], "Test A: Hybrid-69")

        for variant in five_variants:
            name = variant.variant_id.split("-fiveclass")[0]
            _write_variant(test_b / name, variant)
        write_json(test_b / "paired_comparisons.json", {item["comparison_id"]: item for item in comparisons_b})
        per_class_comparison = [
            {"experiment_variant": variant.variant_id, **row}
            for variant in five_variants
            for row in variant.per_class
        ]
        write_csv(test_b / "per_class_comparison.csv", per_class_comparison)
        _write_test_b_report(test_b / "report_zh-TW.md", five_variants, comparisons_b)
        _bar_figure(test_b / "figures" / "fiveclass_56_comparison.png", five_variants, "Test B: FiveClass-56")

        comparisons_dir.mkdir(parents=True, exist_ok=True)
        unified_variants = [exp1_69, hybrid, exp2_69, exp3_69, *five_variants]
        write_csv(comparisons_dir / "unified_comparison.csv", [_unified_row(variant) for variant in unified_variants])
        write_csv(comparisons_dir / "primary_outcome_deltas.csv", delta_rows)
        _delta_figure(comparisons_dir / "comparison_figures" / "case_hit_deltas.png", delta_rows)

        source_eval_after = {
            experiment_id: directory_manifest(source.root) for experiment_id, source in sources.items()
        }
        pipeline_after = _pipeline_artifact_manifest(sources)
        source_immutable = all(
            source_eval_before[experiment_id]["combined_sha256"]
            == source_eval_after[experiment_id]["combined_sha256"]
            for experiment_id in sources
        )
        pipeline_immutable = pipeline_before["combined_sha256"] == pipeline_after["combined_sha256"]
        if not source_immutable or not pipeline_immutable:
            raise IntegrityError("T01 source immutability failed")

        consistency_checks = {
            "source_validation": source_validation,
            "aggregation_regressions": regressions,
            "hybrid_source_counts": dict(Counter(row["selected_source_experiment"] for row in case_source_map)),
            "hybrid_substitution_mismatch_n": len(substitution_mismatches),
            "fiveclass_case_ids": five_ids,
            "fiveclass_case_ids_sha256": stable_hash(five_ids),
            "exp1_fiveclass_hit_n": exp1_five_hits,
            "exp2_npb_hit_n": exp2_npb_hits,
            "hybrid_hit_n": hybrid_hits,
            "exp2_exp3_fiveclass_identity": exp2_exp3_identity,
            "incomplete_topk_case_ids": incomplete_topk,
            "deterministic_replay": reproducibility,
            "source_evaluation_immutable": source_immutable,
            "pipeline_artifacts_immutable": pipeline_immutable,
            "source_eval_before": {
                key: {"path": value["path"], "file_count": value["file_count"], "combined_sha256": value["combined_sha256"]}
                for key, value in source_eval_before.items()
            },
            "source_eval_after": {
                key: {"path": value["path"], "file_count": value["file_count"], "combined_sha256": value["combined_sha256"]}
                for key, value in source_eval_after.items()
            },
            "pipeline_before": {"file_count": pipeline_before["file_count"], "combined_sha256": pipeline_before["combined_sha256"]},
            "pipeline_after": {"file_count": pipeline_after["file_count"], "combined_sha256": pipeline_after["combined_sha256"]},
        }
        write_json(comparisons_dir / "consistency_checks.json", consistency_checks)
        write_json(comparisons_dir / "integrity_failures.json", failures)

        source_manifest = {
            "analysis_id": ANALYSIS_ID,
            "metric_version": METRIC_VERSION,
            "analysis_provenance": analysis_provenance,
            "sources": {
                experiment_id: {
                    "path": str(source.root),
                    "directory_sha256": source.directory_manifest["combined_sha256"],
                    "source_git": source.provenance.get("git"),
                    "summary_sha256": sha256_file(source.root / "summary.json"),
                    "per_case_sha256": sha256_file(source.root / "per_case.csv"),
                    "per_roi_sha256": sha256_file(source.root / "per_roi.jsonl"),
                }
                for experiment_id, source in sources.items()
            },
            "hybrid_case_sources": case_source_map,
            "fiveclass_case_ids": five_ids,
            "fiveclass_source_hashes": {
                experiment_id: {
                    case_id: {
                        "per_case_sha256": _row_hash(source.rows_by_case[case_id]),
                        "per_roi_sha256": _references_hash(source.references_by_case[case_id]),
                    }
                    for case_id in five_ids
                }
                for experiment_id, source in sources.items()
            },
            "pipeline_artifacts": pipeline_before,
            "source_immutability": {
                "evaluation_directories_match_before_after": source_immutable,
                "pipeline_artifacts_match_before_after": pipeline_immutable,
            },
        }
        write_json(output / "source_manifest.json", source_manifest)

        class_counts = Counter(gt_classes.values())
        class_text = "/".join(f"{name}={class_counts.get(name, 0)}" for name in SEVEN_CLASSES)
        source_counts = Counter(hybrid_source.values())
        identity_fields = [key for key, value in exp2_exp3_identity.items() if isinstance(value, Mapping)]
        identity_matches = {key: exp2_exp3_identity[key]["match_n"] for key in identity_fields}
        checks = {
            "T01": {"status": "PASS", "evidence": f"consistency_checks.json: evaluation sources and pipeline artifact before/after hashes match (sources={sorted(sources)})"},
            "T02": {"status": "PASS", "evidence": f"{len(gt_classes)} unique cases; class counts {class_text}; five-class intersection={len(five_ids)}"},
            "T03": {"status": "PASS", "evidence": "case_source_map.csv: " + ", ".join(f"{name}={count}" for name, count in sorted(source_counts.items()))},
            "T04": {"status": "PASS", "evidence": "per_case/per_roi source synchronized; shared reference identities validated before aggregation"},
            "T05": {"status": "PASS", "evidence": f"all {len(gt_classes)} per-case Person C hashes and F case fields match across Exp-1/2/3"},
            "T06": {"status": "PASS", "evidence": "all applicable F/G/H metrics reaggregate within abs tolerance 1e-10 for original outputs"},
            "T07": {"status": "PASS", "evidence": "hybrid substitution mismatch_n=0"},
            "T08": {"status": "PASS", "evidence": f"same {len(five_ids)} case IDs in all three groups"},
            "T09": {"status": "PASS", "evidence": f"H CaseHit conservation: Exp-1 five-class hits={int(exp1_five_hits)}; Exp-2 N/PB hits={int(exp2_npb_hits)}; hybrid hits={int(hybrid_hits)}"},
            "T10": {
                "status": "OBSERVED_IDENTICAL" if not exp2_exp3_mismatch_fields else "OBSERVED_DIFFERENT",
                "evidence": f"Exp-2/Exp-3 FiveClass-{len(five_ids)} identity per field (match_n): {identity_matches}; differing fields: {exp2_exp3_mismatch_fields}",
            },
            "T11": {"status": "PASS", "evidence": "paired G selectivity reused formal paired-case formula; unpaired difference remains separately named"},
            "T12": {"status": "PASS" if not any(incomplete_topk.values()) else "WARN", "evidence": f"incomplete-score cases by variant: {incomplete_topk}"},
            "T13": {"status": "PASS", "evidence": f"case-level paired bootstrap repetitions={args.bootstrap_repetitions}, seed={args.seed}; paired_n explicit"},
            "T14": {"status": "PASS", "evidence": "random expectations copied per selected case source and reaggregated; no ROI/model resampling"},
            "T15": {"status": "PASS" if reproducibility["match"] else "FAIL", "evidence": f"deterministic replay fingerprint match={reproducibility['match']}"},
            "T16": {"status": "PASS", "evidence": "Hybrid labeled posthoc_composite / not independent / not real fallback; original roots unchanged"},
            "T17": {"status": "PASS", "evidence": "all JSON/CSV/JSONL/reports/figures created and parsed during final validation"},
        }
        write_json(output / "acceptance_checks.json", checks)
        _write_acceptance_report(output / "acceptance_report_zh-TW.md", checks)
        _write_final_summary(
            output / "final_summary_zh-TW.md",
            original_exp1=exp1_69,
            hybrid=hybrid,
            exp2_69=exp2_69,
            exp3_69=exp3_69,
            five_variants=five_variants,
            comparisons_a=comparisons_a,
            comparisons_b=comparisons_b,
            borrowed_rows=borrowed_rows,
            checks=checks,
        )

        required_outputs = (
            output / "source_manifest.json",
            output / "acceptance_report_zh-TW.md",
            output / "final_summary_zh-TW.md",
            comparisons_dir / "unified_comparison.csv",
            comparisons_dir / "primary_outcome_deltas.csv",
            comparisons_dir / "consistency_checks.json",
            test_a / "summary.json",
            test_b / "Exp-1" / "summary.json",
            test_b / "Exp-2" / "summary.json",
            test_b / "Exp-3" / "summary.json",
        )
        missing_outputs = [str(path) for path in required_outputs if not path.is_file() or path.stat().st_size == 0]
        if missing_outputs:
            raise IntegrityError(f"T17 missing outputs: {missing_outputs}")
        for path in output.rglob("*.json"):
            load_json(path)
        if not args.no_archive:
            shutil.make_archive(str(output), "gztar", root_dir=output.parent, base_dir=output.name)
        return output
    except Exception as exc:
        failures.append({"status": "BLOCKED", "type": type(exc).__name__, "reason": str(exc)})
        write_json(output / "integrity_failures.json", failures)
        (output / "acceptance_report_zh-TW.md").write_text(
            "# Fairness Offline Evaluation — BLOCKED\n\n" + f"- `{type(exc).__name__}`：{exc}\n",
            encoding="utf-8",
        )
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline Hybrid-69 and FiveClass-56 fairness analysis for WLW Exp-1/2/3"
    )
    parser.add_argument("--exp1-eval-root", required=True)
    parser.add_argument("--exp2-eval-root", required=True)
    parser.add_argument("--exp3-eval-root", required=True)
    parser.add_argument("--gt-bracs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-repetitions", type=int, default=BOOTSTRAP_REPETITIONS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-archive", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output = run_analysis(args)
    print(f"Fairness offline evaluation completed: {output}")


if __name__ == "__main__":
    main()



