from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .constants import SEED


def safe_ratio(numerator: float, denominator: float) -> tuple[float | None, str | None]:
    if denominator == 0:
        return None, "zero_denominator"
    return float(numerator / denominator), None


def finite_mean(values: Iterable[float | int | None]) -> float | None:
    usable = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(usable)) if usable else None


def percentiles(values: Iterable[float | int | None]) -> dict[str, float | None]:
    usable = np.asarray([float(value) for value in values if value is not None and math.isfinite(float(value))])
    if not usable.size:
        return {key: None for key in ("mean", "median", "p0", "p25", "p75", "p95", "max")}
    return {
        "mean": float(np.mean(usable)),
        "median": float(np.median(usable)),
        "p0": float(np.min(usable)),
        "p25": float(np.percentile(usable, 25)),
        "p75": float(np.percentile(usable, 75)),
        "p95": float(np.percentile(usable, 95)),
        "max": float(np.max(usable)),
    }


def prf(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    precision = tp / (tp + fp) if tp + fp else (0.0 if fn else None)
    recall = tp / (tp + fn) if tp + fn else (0.0 if fp else None)
    f1 = None
    if precision is not None and recall is not None:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def paired_bootstrap(
    left: Mapping[str, float | int | None],
    right: Mapping[str, float | int | None],
    *,
    repetitions: int = 5000,
    seed: int = SEED,
) -> dict[str, Any]:
    case_ids = sorted(
        case_id
        for case_id in set(left) & set(right)
        if left[case_id] is not None and right[case_id] is not None
    )
    if not case_ids:
        return {"delta": None, "ci_95": None, "paired_n": 0, "null_reason": "no_paired_cases"}
    differences = np.asarray([float(left[case_id]) - float(right[case_id]) for case_id in case_ids])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(differences), size=(repetitions, len(differences)))
    estimates = differences[draws].mean(axis=1)
    return {
        "delta": float(differences.mean()),
        "ci_95": [float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))],
        "paired_n": len(case_ids),
        "seed": seed,
        "repetitions": repetitions,
    }


def bootstrap_mean(
    values: Iterable[float | int | None],
    *,
    repetitions: int = 5000,
    seed: int = SEED,
) -> dict[str, Any]:
    usable = np.asarray(
        [float(value) for value in values if value is not None and math.isfinite(float(value))],
        dtype=float,
    )
    if not usable.size:
        return {"value": None, "ci_95": None, "eligible_n": 0, "null_reason": "no_eligible_values"}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(usable), size=(repetitions, len(usable)))
    estimates = usable[draws].mean(axis=1)
    return {
        "value": float(usable.mean()),
        "ci_95": [float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))],
        "eligible_n": int(usable.size),
        "seed": seed,
        "repetitions": repetitions,
    }


def monte_carlo_mean(values: Iterable[float | int]) -> dict[str, float | int | list[float] | None]:
    """Mean uncertainty across independent Monte Carlo draws, not an outcome interval."""

    usable = np.asarray(
        [float(value) for value in values if math.isfinite(float(value))], dtype=float
    )
    if not usable.size:
        return {"mean": None, "se": None, "ci_95": None, "draws": 0}
    mean = float(usable.mean())
    se = float(usable.std(ddof=1) / math.sqrt(usable.size)) if usable.size > 1 else 0.0
    return {
        "mean": mean,
        "se": se,
        "ci_95": [max(0.0, mean - 1.96 * se), min(1.0, mean + 1.96 * se)],
        "draws": int(usable.size),
    }


def confusion_matrix(labels: Sequence[str], pairs: Iterable[tuple[str, str]]) -> dict[str, Any]:
    index = {label: position for position, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    unknown: list[tuple[str, str]] = []
    for reference, prediction in pairs:
        if reference not in index or prediction not in index:
            unknown.append((reference, prediction))
            continue
        matrix[index[reference]][index[prediction]] += 1
    return {"labels": list(labels), "matrix": matrix, "unknown_pairs": unknown}


def grouped(rows: Iterable[Mapping[str, Any]], key: str) -> dict[str, list[Mapping[str, Any]]]:
    result: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        result[str(row.get(key))].append(row)
    return dict(result)

