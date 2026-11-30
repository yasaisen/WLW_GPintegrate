"""Exact one-dimensional two-medoids evidence selection.

This is a component-local port of the CAES KM2 selector.  It deliberately
does not depend on a calibrated threshold bundle: every case x DxItem x layer
is partitioned from its own report-conditioned cosine scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import math
from typing import Any, Mapping, Sequence


ALGORITHM = "exact_1d_kmedoids_L1"
ALGORITHM_VERSION = "km2_v1"
SELECTION_SCOPE = "case_x_DxItem_x_layer"
SELECTION_SOURCE = "KM2"


class KM2SelectorFailure(RuntimeError):
    """The exact optimizer could not partition an otherwise valid pool."""


@dataclass(frozen=True)
class KM2Partition:
    status: str
    candidate_count: int
    distinct_score_count: int
    selected_high: tuple[bool, ...]
    clusters: tuple[str, ...]
    split_index: int | None
    medoid_low: float | None
    medoid_high: float | None
    cutoff_boundary: float | None
    cutoff_medoid_midpoint: float | None
    objective_total_l1: float | None
    second_best_cost: float | None
    objective_gap_to_second: float | None
    optimal_split_count: int
    boundary_gap: float | None
    max_gap: float | None
    tie_break_reason: str
    midpoint_assignment_mismatch_count: int


@dataclass(frozen=True)
class SelectionResult:
    status: str
    annotations: tuple[dict[str, Any], ...]
    summary: dict[str, Any]
    promoted_indices: tuple[int, ...]


def stable_json_key(value: Any) -> tuple[str, Any]:
    if isinstance(value, bool):
        return ("bool", int(value))
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Stable IDs must be finite.")
        return ("float", value)
    if isinstance(value, str):
        return ("str", value)
    try:
        encoded = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Stable ID is not JSON-compatible: {value!r}."
        ) from error
    return (type(value).__name__, encoded)


def _scaled_float(value: int, exponent: int) -> float:
    return float(Fraction(value, 1 << exponent))


def _interval_l1_cost(
    values: Sequence[int], prefix: Sequence[int], left: int, right: int
) -> tuple[int, int]:
    median_index = (left + right) // 2
    medoid = values[median_index]
    left_cost = (
        (median_index - left + 1) * medoid
        - (prefix[median_index + 1] - prefix[left])
    )
    right_cost = (
        (prefix[right + 1] - prefix[median_index + 1])
        - (right - median_index) * medoid
    )
    return left_cost + right_cost, median_index


def exact_two_medoids_1d(
    scores: Sequence[float], stable_keys: Sequence[Any]
) -> KM2Partition:
    """Solve exact unweighted 1D L1 K=2 over all distinct boundaries."""

    if len(scores) != len(stable_keys):
        raise ValueError("scores and stable_keys must have the same length.")
    numeric_scores: list[float] = []
    normalized_keys: list[tuple[str, Any]] = []
    seen_keys: set[tuple[str, Any]] = set()
    for score, stable_key in zip(scores, stable_keys):
        if isinstance(score, bool):
            raise TypeError("Similarity scores must be numeric, not boolean.")
        try:
            numeric = float(score)
        except (TypeError, ValueError) as error:
            raise TypeError(f"Invalid similarity score: {score!r}.") from error
        if not math.isfinite(numeric):
            raise ValueError("Similarity scores must all be finite.")
        if numeric < -1.0 or numeric > 1.0:
            raise ValueError("Cosine similarity scores must be within [-1, 1].")
        numeric_scores.append(numeric)
        normalized_key = stable_json_key(stable_key)
        if normalized_key in seen_keys:
            raise ValueError(f"Duplicate stable key: {stable_key!r}.")
        seen_keys.add(normalized_key)
        normalized_keys.append(normalized_key)

    count = len(numeric_scores)
    if count == 0:
        return KM2Partition(
            status="no_input",
            candidate_count=0,
            distinct_score_count=0,
            selected_high=(),
            clusters=(),
            split_index=None,
            medoid_low=None,
            medoid_high=None,
            cutoff_boundary=None,
            cutoff_medoid_midpoint=None,
            objective_total_l1=None,
            second_best_cost=None,
            objective_gap_to_second=None,
            optimal_split_count=0,
            boundary_gap=None,
            max_gap=None,
            tie_break_reason="not_applicable",
            midpoint_assignment_mismatch_count=0,
        )
    if count == 1:
        return KM2Partition(
            status="single_candidate",
            candidate_count=1,
            distinct_score_count=1,
            selected_high=(True,),
            clusters=("undifferentiated",),
            split_index=None,
            medoid_low=None,
            medoid_high=None,
            cutoff_boundary=numeric_scores[0],
            cutoff_medoid_midpoint=None,
            objective_total_l1=0.0,
            second_best_cost=None,
            objective_gap_to_second=None,
            optimal_split_count=0,
            boundary_gap=None,
            max_gap=None,
            tie_break_reason="single_candidate",
            midpoint_assignment_mismatch_count=0,
        )

    order = sorted(
        range(count),
        key=lambda index: (numeric_scores[index], normalized_keys[index]),
    )
    sorted_scores = [numeric_scores[index] for index in order]
    distinct_count = len(set(sorted_scores))
    if distinct_count == 1:
        return KM2Partition(
            status="all_equal",
            candidate_count=count,
            distinct_score_count=1,
            selected_high=tuple(True for _ in scores),
            clusters=tuple("undifferentiated" for _ in scores),
            split_index=None,
            medoid_low=None,
            medoid_high=None,
            cutoff_boundary=sorted_scores[0],
            cutoff_medoid_midpoint=None,
            objective_total_l1=0.0,
            second_best_cost=None,
            objective_gap_to_second=None,
            optimal_split_count=0,
            boundary_gap=0.0,
            max_gap=0.0,
            tie_break_reason="all_equal",
            midpoint_assignment_mismatch_count=0,
        )

    ratios = [score.as_integer_ratio() for score in sorted_scores]
    exponents = [
        denominator.bit_length() - 1 for _numerator, denominator in ratios
    ]
    if any(
        (1 << exponent) != denominator
        for exponent, (_numerator, denominator) in zip(exponents, ratios)
    ):
        raise KM2SelectorFailure("Float denominator is not a power of two.")
    common_exponent = max(exponents)
    scaled_scores = [
        numerator << (common_exponent - exponent)
        for (numerator, _denominator), exponent in zip(ratios, exponents)
    ]
    prefix = [0]
    for value in scaled_scores:
        prefix.append(prefix[-1] + value)

    candidates: list[dict[str, int]] = []
    all_gaps: list[int] = []
    for split_index in range(count - 1):
        gap = scaled_scores[split_index + 1] - scaled_scores[split_index]
        if gap <= 0:
            continue
        all_gaps.append(gap)
        low_cost, low_median_index = _interval_l1_cost(
            scaled_scores, prefix, 0, split_index
        )
        high_cost, high_median_index = _interval_l1_cost(
            scaled_scores, prefix, split_index + 1, count - 1
        )
        candidates.append(
            {
                "split_index": split_index,
                "cost": low_cost + high_cost,
                "gap": gap,
                "high_size": count - split_index - 1,
                "low_median_index": low_median_index,
                "high_median_index": high_median_index,
            }
        )
    if not candidates:
        raise KM2SelectorFailure("No legal distinct-score boundary was found.")

    minimum_cost = min(candidate["cost"] for candidate in candidates)
    global_minima = [
        candidate for candidate in candidates if candidate["cost"] == minimum_cost
    ]
    chosen = min(
        global_minima,
        key=lambda candidate: (
            -candidate["gap"],
            candidate["high_size"],
            candidate["split_index"],
        ),
    )
    if len(global_minima) == 1:
        tie_break_reason = "unique_minimum"
    else:
        max_gap = max(candidate["gap"] for candidate in global_minima)
        gap_winners = [
            candidate for candidate in global_minima if candidate["gap"] == max_gap
        ]
        if len(gap_winners) == 1:
            tie_break_reason = "maximum_boundary_gap"
        else:
            minimum_high = min(candidate["high_size"] for candidate in gap_winners)
            high_winners = [
                candidate
                for candidate in gap_winners
                if candidate["high_size"] == minimum_high
            ]
            tie_break_reason = (
                "minimum_high_cluster_size"
                if len(high_winners) == 1
                else "deterministic_split_order"
            )

    ordered_costs = sorted(candidate["cost"] for candidate in candidates)
    second_best_cost_int = ordered_costs[1] if len(ordered_costs) > 1 else None
    split_index = chosen["split_index"]
    medoid_low = sorted_scores[chosen["low_median_index"]]
    medoid_high = sorted_scores[chosen["high_median_index"]]
    cutoff_boundary = sorted_scores[split_index] + (
        sorted_scores[split_index + 1] - sorted_scores[split_index]
    ) / 2.0
    cutoff_medoid = medoid_low + (medoid_high - medoid_low) / 2.0

    selected = [False] * count
    clusters = [""] * count
    mismatch_count = 0
    for sorted_index, original_index in enumerate(order):
        in_high = sorted_index > split_index
        selected[original_index] = in_high
        clusters[original_index] = "high" if in_high else "low"
        if (numeric_scores[original_index] >= cutoff_medoid) != in_high:
            mismatch_count += 1

    objective = _scaled_float(minimum_cost, common_exponent)
    second_best = (
        None
        if second_best_cost_int is None
        else _scaled_float(second_best_cost_int, common_exponent)
    )
    return KM2Partition(
        status="ok",
        candidate_count=count,
        distinct_score_count=distinct_count,
        selected_high=tuple(selected),
        clusters=tuple(clusters),
        split_index=int(split_index),
        medoid_low=float(medoid_low),
        medoid_high=float(medoid_high),
        cutoff_boundary=float(cutoff_boundary),
        cutoff_medoid_midpoint=float(cutoff_medoid),
        objective_total_l1=float(objective),
        second_best_cost=second_best,
        objective_gap_to_second=(
            None if second_best is None else float(second_best - objective)
        ),
        optimal_split_count=len(global_minima),
        boundary_gap=_scaled_float(chosen["gap"], common_exponent),
        max_gap=_scaled_float(max(all_gaps), common_exponent),
        tie_break_reason=tie_break_reason,
        midpoint_assignment_mismatch_count=mismatch_count,
    )


def select_layer(records: Sequence[Mapping[str, Any]]) -> SelectionResult:
    """Select the exact KM2 high cluster for one case x DxItem x layer."""

    scores: list[float] = []
    stable_keys: list[Any] = []
    for record in records:
        try:
            score = record["score"]
            stable_key = record["stable_key"]
        except (KeyError, TypeError) as error:
            raise ValueError("KM2 records require score and stable_key.") from error
        scores.append(score)  # validated centrally by exact_two_medoids_1d
        stable_keys.append(stable_key)

    partition = exact_two_medoids_1d(scores, stable_keys)
    selected_indices = tuple(
        index for index, selected in enumerate(partition.selected_high) if selected
    )
    if records and not selected_indices:
        raise KM2SelectorFailure("KM2 produced an empty high cluster.")

    shared = {
        "algorithm": ALGORITHM,
        "algorithm_version": ALGORITHM_VERSION,
        "status": partition.status,
        "scope": SELECTION_SCOPE,
        "candidate_count": partition.candidate_count,
        "distinct_score_count": partition.distinct_score_count,
        "cluster_size_low": sum(
            cluster == "low" for cluster in partition.clusters
        ),
        "cluster_size_high": sum(
            cluster == "high" for cluster in partition.clusters
        ),
        "medoid_low": partition.medoid_low,
        "medoid_high": partition.medoid_high,
        "cutoff_boundary": partition.cutoff_boundary,
        "cutoff_medoid_midpoint": partition.cutoff_medoid_midpoint,
        "objective_total_L1": partition.objective_total_l1,
        "optimal_split_count": partition.optimal_split_count,
        "second_best_cost": partition.second_best_cost,
        "objective_gap_to_second": partition.objective_gap_to_second,
        "boundary_gap": partition.boundary_gap,
        "max_gap": partition.max_gap,
        "tie_break_reason": partition.tie_break_reason,
        "midpoint_assignment_mismatch_count": (
            partition.midpoint_assignment_mismatch_count
        ),
    }
    annotations: list[dict[str, Any]] = []
    for index, cluster in enumerate(partition.clusters):
        cluster_high = (
            True if cluster == "high" else False if cluster == "low" else None
        )
        selected = bool(partition.selected_high[index])
        annotations.append(
            {
                "assigned_as_ref": selected,
                "cluster": cluster,
                "cluster_high": cluster_high,
                "cluster_selected": selected,
                "selection_source": SELECTION_SOURCE,
                "km2": {**shared, "cluster": cluster, "cluster_high": cluster_high},
            }
        )

    summary = {
        "selector": "km2",
        "selection_source": SELECTION_SOURCE,
        "status": partition.status,
        "scope": SELECTION_SCOPE,
        "candidate_count": partition.candidate_count,
        "selected_count": len(selected_indices),
        **shared,
    }
    return SelectionResult(
        status=partition.status,
        annotations=tuple(annotations),
        summary=summary,
        promoted_indices=selected_indices,
    )
