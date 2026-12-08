"""Legacy v0 CONCH visual-attribute decision rules.

This is the production, side-effect-free port of the decision engine in
``R27_MVLM_CONCHSlidingWindow_v0.0_2603180213.py``.  Image encoding and
artifact serialization remain owned by :mod:`attribute_extractor`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np


ALGORITHM = "R27_MVLM_CONCHSlidingWindow_v0.0_2603180213"
RULE_PROFILE = "legacy_v0_rule_based"

K = 5
N_VALID_MIN_ANY = 4
N_VALID_MIN_ABS = 6
MARGIN_SINGLE = 0.05
MARGIN_MULTI = 0.08
T_KEEP = 0.52
T_ABS = 0.55
C_POS_MAX_FOR_ABS = 0.15
C_MIN_MULTI = 0.08
SPIKE_DELTA = 0.10
MAX_LABELS_DEFAULT = 2
NEUTRAL_OPTION = "Unable to confirm"

RELEVANT_THRESHOLDS = {"A": 0.35, "B": 0.38, "C": 0.35}

GROUP_A_ATTRS = {
    "Cell_Pleomorphism",
    "Cytological_Atypia",
    "Chromatin",
    "Nuclear_Size",
    "Nuclear_Shape",
    "Prominent_Nucleoli",
    "Epithelial_Cell_Shape",
    "Cytoplasmic_Features",
    "Mitotic_Activity",
}
GROUP_B_ATTRS = {
    "Polarity",
    "Pattern",
    "Specific_Sub_Architectures",
    "Architectural_Atypia",
    "Lumina_Shape",
    "Tumour_Border",
    "Myoepithelial_Cell_Layer",
    "Apical_Snout",
    "Endoluminal_Secretion",
    "Necrosis",
}
GROUP_C_ATTRS = {
    "Apocrine_Differentiation",
    "Calcifications",
    "Squamous_Sebaceous_Differentiation",
    "Stromal_Characteristics",
    "Tumour_Infiltrating_Lymphocytes",
}


@dataclass(frozen=True)
class RuleSpec:
    neutral_option: str
    absent_option: str | None
    baseline_options: tuple[str, ...]
    positive_options: tuple[str, ...]
    agg_mode: str
    selection_mode: str
    max_labels: int | None = None


@dataclass
class RuleOutcome:
    selected_options: list[str]
    triggering_conditions: list[str]
    option_scores: dict[str, float | None] = field(default_factory=dict)
    option_effective_scores: dict[str, float | None] = field(default_factory=dict)
    option_agg_mode: dict[str, str] = field(default_factory=dict)
    option_activated_ratio: dict[str, float | None] = field(default_factory=dict)
    option_spike_only: dict[str, bool] = field(default_factory=dict)
    debug: dict[str, Any] = field(default_factory=dict)


RULE_SPECS: dict[str, RuleSpec] = {
    "Cell_Pleomorphism": RuleSpec(
        NEUTRAL_OPTION, None, ("Monomorphic",),
        ("Mild", "Moderate", "Severe"), "mean-heavy", "single", 1
    ),
    "Cytological_Atypia": RuleSpec(
        NEUTRAL_OPTION, "Absent", (),
        ("Low-grade/Mild", "Intermediate-grade/Moderate", "High-grade/Severe"),
        "mean-heavy", "single", 1,
    ),
    "Chromatin": RuleSpec(
        NEUTRAL_OPTION, None, ("Regular",),
        ("Vesicular", "Coarsely clumped", "Hyperchromatic", "Salt-and-pepper", "Smudged"),
        "hybrid", "multi", 2,
    ),
    "Nuclear_Size": RuleSpec(
        NEUTRAL_OPTION, None, ("Uniform",), ("Enlargement", "Variable"),
        "mean-heavy", "single", 1,
    ),
    "Nuclear_Shape": RuleSpec(
        NEUTRAL_OPTION, None, ("Uniform",),
        ("Spindle", "Irregular/Pleomorphic", "Vesicular", "Variable"),
        "hybrid", "multi", 2,
    ),
    "Prominent_Nucleoli": RuleSpec(
        NEUTRAL_OPTION, "Absent", (), ("Present",), "topk-heavy", "single", 1
    ),
    "Epithelial_Cell_Shape": RuleSpec(
        NEUTRAL_OPTION, None, ("Bilayered", "Cuboidal", "Columnar"),
        ("Squamous", "Polygonal", "Plasmacytoid", "Spindle"), "hybrid", "multi", 2,
    ),
    "Polarity": RuleSpec(
        NEUTRAL_OPTION, None, ("Maintained",), ("Partially lost", "Completely lost"),
        "mean-heavy", "single", 1,
    ),
    "Cytoplasmic_Features": RuleSpec(
        NEUTRAL_OPTION, None, ("Amphophilic to Pale Eosinophilic",),
        ("Eosinophilic/Granular", "Clear/Glycogenated", "Vacuolated/Foamy/Lipid-rich", "Signet-ring", "Hobnail"),
        "hybrid", "multi", 2,
    ),
    "Mitotic_Activity": RuleSpec(
        NEUTRAL_OPTION, None, ("Inconspicuous",),
        ("Present/Brisk", "Atypical figures present"), "custom", "custom", 2,
    ),
    "Pattern": RuleSpec(
        NEUTRAL_OPTION, None,
        ("Absent, No special pattern", "Simple Tubular/Branching Structures"),
        ("Solid", "Comedo", "Cribriform", "Papillary", "Trabecular/Cords", "Micropapillary", "Single-file/Linear cords", "Fenestrated", "Tubular/Glandular", "Cystic/Microcystic", "Syncytial", "Nests/Morules"),
        "hybrid", "multi", 3,
    ),
    "Specific_Sub_Architectures": RuleSpec(
        NEUTRAL_OPTION, None, ("Absent, No special pattern",),
        ("Rigid bridges", "Arches", "Bulbous", "Thin/Stretched bridge", "Bars", "Microrosettes", "One to several layers"),
        "hybrid", "multi", 2,
    ),
    "Architectural_Atypia": RuleSpec(
        NEUTRAL_OPTION, "Absent", (), ("Mild/Moderate", "Severe"),
        "mean-heavy", "single", 1,
    ),
    "Lumina_Shape": RuleSpec(
        NEUTRAL_OPTION, None, ("Round/Oval",),
        ("Slit-like/Compressed", "Irregular/Angulated"), "hybrid", "multi", 2,
    ),
    "Tumour_Border": RuleSpec(
        NEUTRAL_OPTION, "Absent, No tumour", (),
        ("Well-circumscribed/Pushing", "Irregular/Infiltrative", "Pseudoinfiltrative"),
        "hybrid", "custom", 1,
    ),
    "Myoepithelial_Cell_Layer": RuleSpec(
        NEUTRAL_OPTION, None, (),
        ("Visibly Intact/Prominent", "Attenuated/Indiscernible", "Visibly Absent"),
        "hybrid", "custom", 1,
    ),
    "Apocrine_Differentiation": RuleSpec(
        NEUTRAL_OPTION, "Absent", (), ("Present",), "hybrid", "single", 1
    ),
    "Apical_Snout": RuleSpec(
        NEUTRAL_OPTION, "Absent", (), ("Present",), "topk-heavy", "single", 1
    ),
    "Endoluminal_Secretion": RuleSpec(
        NEUTRAL_OPTION, "Absent", ("Physiological",),
        ("Eosinophilic/Proteinaceous", "Mucinous", "Cellular debris", "Mucin pools/Extracellular mucin", "Present, Not Otherwise Specified"),
        "custom", "custom", 2,
    ),
    "Necrosis": RuleSpec(
        NEUTRAL_OPTION, "Absent", (),
        ("Focal/Punctate", "Comedonecrosis", "Present, Not Otherwise Specified"),
        "custom", "custom", 1,
    ),
    "Calcifications": RuleSpec(
        NEUTRAL_OPTION, "Absent", (),
        ("Coarse/Popcorn", "Psammomatous", "Microcalcifications", "Linear", "Branching", "Fine pleomorphic/Clustered", "Amorphous", "Present, Not Otherwise Specified"),
        "custom", "custom", 2,
    ),
    "Squamous_Sebaceous_Differentiation": RuleSpec(
        NEUTRAL_OPTION, "Absent", (),
        ("Squamous", "Sebaceous", "Present, Not Otherwise Specified"),
        "custom", "custom", 2,
    ),
    "Stromal_Characteristics": RuleSpec(
        NEUTRAL_OPTION, None, ("Fibrofatty/Loose Intralobular",),
        ("Desmoplastic/Fibrotic", "Fibroelastotic", "Myxoid/Chondromyxoid", "Oedematous"),
        "mean-heavy", "multi", 2,
    ),
    "Tumour_Infiltrating_Lymphocytes": RuleSpec(
        NEUTRAL_OPTION, None, ("Absent/Sparse",), ("Mild/Moderate", "Prominent/Rich"),
        "mean-heavy", "single", 1,
    ),
}


def validate_rule_vocabulary(
    vocabulary: Mapping[str, Mapping[str, Sequence[str]]],
) -> None:
    flattened = {
        feature: tuple(options)
        for features in vocabulary.values()
        for feature, options in features.items()
    }
    missing = sorted(set(flattened) - set(RULE_SPECS))
    extra = sorted(set(RULE_SPECS) - set(flattened))
    if missing or extra:
        raise ValueError(f"v0 rule vocabulary mismatch: missing={missing}, extra={extra}")
    for feature, rule in RULE_SPECS.items():
        expected = {
            rule.neutral_option,
            *rule.baseline_options,
            *rule.positive_options,
        }
        if rule.absent_option is not None:
            expected.add(rule.absent_option)
        actual = set(flattened[feature])
        if actual != expected:
            raise ValueError(
                f"v0 option mismatch for {feature}: "
                f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
            )


def relevant_threshold_for_attribute(attribute: str) -> float:
    if attribute in GROUP_A_ATTRS:
        return RELEVANT_THRESHOLDS["A"]
    if attribute in GROUP_B_ATTRS:
        return RELEVANT_THRESHOLDS["B"]
    if attribute in GROUP_C_ATTRS:
        return RELEVANT_THRESHOLDS["C"]
    return RELEVANT_THRESHOLDS["A"]


def robust_minmax_normalize(matrix: np.ndarray) -> tuple[np.ndarray, float, float]:
    if matrix.size == 0:
        return np.zeros_like(matrix, dtype=np.float32), 0.0, 0.0
    flat = matrix.reshape(-1)
    p5 = float(np.percentile(flat, 5))
    p95 = float(np.percentile(flat, 95))
    if p95 <= p5:
        return np.zeros_like(matrix, dtype=np.float32), p5, p95
    normalized = np.clip((matrix.astype(np.float32) - p5) / (p95 - p5), 0.0, 1.0)
    return normalized.astype(np.float32), p5, p95


def normalize_option_matrices(
    raw_matrices: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    matrices: dict[str, np.ndarray] = {}
    stats: dict[str, dict[str, float]] = {}
    for option, raw in raw_matrices.items():
        normalized, p5, p95 = robust_minmax_normalize(raw)
        matrices[option] = normalized
        stats[option] = {"p5": p5, "p95": p95}
    return matrices, stats


def build_relevant_mask(
    attribute: str,
    options: Sequence[str],
    normalized: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, float]:
    threshold = relevant_threshold_for_attribute(attribute)
    non_neutral = [option for option in options if option != NEUTRAL_OPTION]
    if not non_neutral:
        shape = next(iter(normalized.values())).shape if normalized else (0, 0)
        return np.zeros(shape, dtype=bool), threshold
    stacked = np.stack([normalized[option] for option in non_neutral], axis=0)
    return np.max(stacked, axis=0) >= threshold, threshold


def _flatten_valid(matrix: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if matrix.size == 0 or mask.size == 0 or matrix.shape != mask.shape:
        return np.asarray([], dtype=np.float32)
    return matrix[mask].astype(np.float32)


def _topk_mean(values: np.ndarray, k: int = K) -> float:
    if values.size == 0:
        return 0.0
    count = min(k, int(values.size))
    indices = np.argpartition(values, -count)[-count:]
    return float(np.mean(values[indices]))


def _aggregate_from_values(values: np.ndarray, mode: str) -> float | None:
    if values.size == 0:
        return None
    mean = float(np.mean(values))
    topk = _topk_mean(values)
    if mode == "mean-heavy":
        return 0.75 * mean + 0.25 * topk
    if mode == "hybrid":
        return 0.55 * mean + 0.45 * topk
    if mode == "topk-heavy":
        return 0.30 * mean + 0.70 * topk
    raise ValueError(f"Unsupported v0 aggregation mode: {mode}")


def _aggregate_option(
    matrices: Mapping[str, np.ndarray], mask: np.ndarray, option: str, mode: str
) -> float | None:
    return _aggregate_from_values(_flatten_valid(matrices[option], mask), mode)


def _activated_ratio(
    matrices: Mapping[str, np.ndarray], mask: np.ndarray, option: str
) -> float | None:
    values = _flatten_valid(matrices[option], mask)
    if values.size == 0:
        return None
    return float(np.sum(values >= T_KEEP) / values.size)


def _is_spike_only(
    matrices: Mapping[str, np.ndarray], mask: np.ndarray, option: str
) -> bool:
    values = _flatten_valid(matrices[option], mask)
    if values.size == 0:
        return True
    ordered = np.sort(values)[::-1]
    top1 = float(ordered[0])
    topk = float(np.mean(ordered[: min(K, ordered.size)]))
    return int(np.sum(values >= T_KEEP)) == 1 and (top1 - topk) > SPIKE_DELTA


def _single_choice(scores: Mapping[str, float | None]) -> str | None:
    ranked = sorted(
        ((option, float(score)) for option, score in scores.items() if score is not None),
        key=lambda item: item[1],
        reverse=True,
    )
    if not ranked or ranked[0][1] < T_KEEP:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < MARGIN_SINGLE:
        return None
    return ranked[0][0]


def _multi_choice(
    scores: Mapping[str, float | None],
    activated_ratios: Mapping[str, float | None],
    max_labels: int,
) -> list[str]:
    ranked = sorted(
        ((option, float(score)) for option, score in scores.items() if score is not None),
        key=lambda item: item[1],
        reverse=True,
    )
    if not ranked:
        return []
    top1 = ranked[0][1]
    kept = [
        (option, score)
        for option, score in ranked
        if score >= T_KEEP
        and top1 - score <= MARGIN_MULTI
        and float(activated_ratios.get(option) or 0.0) >= C_MIN_MULTI
    ]
    return [option for option, _ in kept[: max(1, int(max_labels))]]


def _resolve_absent(
    matrices: Mapping[str, np.ndarray],
    mask: np.ndarray,
    absent_option: str,
    positive_options: Sequence[str],
    mode: str,
) -> tuple[bool, dict[str, float | None]]:
    valid_count = int(np.sum(mask))
    absent = _aggregate_option(matrices, mask, absent_option, mode)
    positive_scores = [
        _aggregate_option(matrices, mask, option, mode) for option in positive_options
    ]
    positive_max = max(
        (float(value) for value in positive_scores if value is not None), default=0.0
    )
    positive_ratio = max(
        (
            float(value)
            for option in positive_options
            if (value := _activated_ratio(matrices, mask, option)) is not None
        ),
        default=0.0,
    )
    resolved = (
        valid_count >= N_VALID_MIN_ABS
        and absent is not None
        and float(absent) >= T_ABS
        and float(absent) - positive_max >= MARGIN_MULTI
        and positive_ratio < C_POS_MAX_FOR_ABS
    )
    return resolved, {
        "valid_window_count": float(valid_count),
        "S_abs": absent,
        "S_pos_max": positive_max,
        "C_pos": positive_ratio,
        "resolved": float(resolved),
    }


def _base_outcome() -> RuleOutcome:
    return RuleOutcome([], [])


def run_attribute_rule_generic(
    rule: RuleSpec, matrices: Mapping[str, np.ndarray], mask: np.ndarray
) -> RuleOutcome:
    outcome = _base_outcome()
    if int(np.sum(mask)) < N_VALID_MIN_ANY:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "insufficient_relevant_windows"
        ]
        return outcome

    if rule.absent_option is not None:
        resolved, details = _resolve_absent(
            matrices, mask, rule.absent_option, rule.positive_options, rule.agg_mode
        )
        outcome.debug["absent_evaluation"] = details
        outcome.option_scores[rule.absent_option] = details["S_abs"]
        outcome.option_effective_scores[rule.absent_option] = details["S_abs"]
        outcome.option_agg_mode[rule.absent_option] = rule.agg_mode
        outcome.option_activated_ratio[rule.absent_option] = _activated_ratio(
            matrices, mask, rule.absent_option
        )
        outcome.option_spike_only[rule.absent_option] = False
        if resolved:
            outcome.selected_options = [rule.absent_option]
            outcome.triggering_conditions += ["triggered_absent", "stable_negative_evidence"]
            return outcome

    effective: dict[str, float | None] = {}
    for option in (*rule.positive_options, *rule.baseline_options):
        raw_score = _aggregate_option(matrices, mask, option, rule.agg_mode)
        activated = _activated_ratio(matrices, mask, option)
        spike = _is_spike_only(matrices, mask, option)
        effective_score = -999.0 if raw_score is None or spike else raw_score
        outcome.option_scores[option] = raw_score
        outcome.option_effective_scores[option] = effective_score
        outcome.option_agg_mode[option] = rule.agg_mode
        outcome.option_activated_ratio[option] = activated
        outcome.option_spike_only[option] = spike
        effective[option] = effective_score
        if spike:
            outcome.triggering_conditions.append(f"spike_only_option_pruned:{option}")

    if rule.selection_mode == "single":
        chosen = _single_choice(effective)
        if chosen is None:
            outcome.selected_options = [rule.neutral_option]
            outcome.triggering_conditions += [
                "triggered_unable_to_confirm", "conflicting_evidence_no_resolution"
            ]
            return outcome
        outcome.selected_options = [chosen]
        outcome.triggering_conditions.append("triggered_single_best_option")
    elif rule.selection_mode == "multi":
        chosen_many = _multi_choice(
            effective,
            outcome.option_activated_ratio,
            rule.max_labels if rule.max_labels is not None else MAX_LABELS_DEFAULT,
        )
        if not chosen_many:
            outcome.selected_options = [rule.neutral_option]
            outcome.triggering_conditions += [
                "triggered_unable_to_confirm", "weak_overall_signal"
            ]
            return outcome
        outcome.selected_options = chosen_many
        outcome.triggering_conditions.append("triggered_multi_label_selection")
    else:
        raise ValueError(f"Invalid generic v0 selection mode: {rule.selection_mode}")

    if any(option in rule.positive_options for option in outcome.selected_options):
        before = list(outcome.selected_options)
        outcome.selected_options = [
            option for option in outcome.selected_options if option not in rule.baseline_options
        ]
        if before != outcome.selected_options:
            outcome.triggering_conditions.append("baseline_removed_due_to_positive")
    if not outcome.selected_options:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "empty_after_rule_cleanup"
        ]
    return outcome


def _score_for_compare(scores: Mapping[str, float | None], option: str) -> float:
    value = scores.get(option)
    return float("-inf") if value is None else float(value)


def _postprocess_rule(attribute: str, outcome: RuleOutcome) -> RuleOutcome:
    selected = list(outcome.selected_options)
    if not selected:
        return outcome
    if attribute == "Chromatin" and {"Salt-and-pepper", "Coarsely clumped"} <= set(selected):
        pair = ("Salt-and-pepper", "Coarsely clumped")
        keep = max(pair, key=lambda option: _score_for_compare(outcome.option_scores, option))
        selected = [option for option in selected if option == keep or option not in pair]
        outcome.triggering_conditions.append("mutually_exclusive_label_pruned")
    elif attribute == "Nuclear_Shape":
        if "Variable" in selected and any(
            option in selected for option in ("Spindle", "Irregular/Pleomorphic", "Vesicular")
        ):
            selected.remove("Variable")
            outcome.triggering_conditions.append("variable_removed_due_to_specific_shape")
    elif attribute == "Epithelial_Cell_Shape":
        if "Polygonal" in selected and any(
            option in selected for option in ("Squamous", "Plasmacytoid", "Spindle")
        ):
            selected.remove("Polygonal")
            outcome.triggering_conditions.append("redundant_generic_label_pruned")
    elif attribute == "Cytoplasmic_Features":
        if "Signet-ring" in selected and "Vacuolated/Foamy/Lipid-rich" in selected:
            selected.remove("Vacuolated/Foamy/Lipid-rich")
            outcome.triggering_conditions.append("high_specificity_subtype_priority")
    elif attribute == "Pattern":
        pair = ("Micropapillary", "Papillary")
        if set(pair) <= set(selected):
            keep = max(pair, key=lambda option: _score_for_compare(outcome.option_scores, option))
            selected = [option for option in selected if option == keep or option not in pair]
            outcome.triggering_conditions.append(
                "micropapillary_preferred_over_papillary_when_supported"
            )
        if "Absent, No special pattern" in selected and len(selected) > 1:
            selected.remove("Absent, No special pattern")
            outcome.triggering_conditions.append("exclusive_option_pruned")
    elif attribute == "Specific_Sub_Architectures":
        bridge_group = {"Rigid bridges", "Thin/Stretched bridge", "Bars"}
        selected_bridges = sorted(
            (option for option in selected if option in bridge_group),
            key=lambda option: _score_for_compare(outcome.option_scores, option),
            reverse=True,
        )
        if len(selected_bridges) > 2:
            keep = set(selected_bridges[:2])
            selected = [option for option in selected if option not in bridge_group or option in keep]
            outcome.triggering_conditions.append("label_count_limited_to_topk")
        if "Absent, No special pattern" in selected and len(selected) > 1:
            selected.remove("Absent, No special pattern")
            outcome.triggering_conditions.append("baseline_removed_due_to_positive")
    outcome.selected_options = selected or [NEUTRAL_OPTION]
    if not selected:
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "empty_after_postprocess"
        ]
    return outcome


def rule_mitotic_activity(
    rule: RuleSpec, matrices: Mapping[str, np.ndarray], mask: np.ndarray
) -> RuleOutcome:
    outcome = _base_outcome()
    if int(np.sum(mask)) < N_VALID_MIN_ANY:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "insufficient_relevant_windows"
        ]
        return outcome

    scores = {
        "Inconspicuous": _aggregate_option(matrices, mask, "Inconspicuous", "mean-heavy"),
        "Present/Brisk": _aggregate_option(matrices, mask, "Present/Brisk", "topk-heavy"),
        "Atypical figures present": _aggregate_option(
            matrices, mask, "Atypical figures present", "topk-heavy"
        ),
    }
    modes = {
        "Inconspicuous": "mean-heavy",
        "Present/Brisk": "topk-heavy",
        "Atypical figures present": "topk-heavy",
    }
    outcome.option_scores.update(scores)
    outcome.option_effective_scores.update(scores)
    outcome.option_agg_mode.update(modes)
    for option in scores:
        outcome.option_activated_ratio[option] = _activated_ratio(matrices, mask, option)
        outcome.option_spike_only[option] = _is_spike_only(matrices, mask, option)

    inconspicuous = scores["Inconspicuous"]
    present = scores["Present/Brisk"]
    atypical = scores["Atypical figures present"]
    if (
        inconspicuous is not None
        and inconspicuous >= T_ABS
        and (present is None or present < T_KEEP)
        and (atypical is None or atypical < T_KEEP)
    ):
        outcome.selected_options = ["Inconspicuous"]
        outcome.triggering_conditions += ["triggered_baseline_state", "stable_negative_evidence"]
        return outcome

    selected = []
    if present is not None and present >= T_KEEP and not outcome.option_spike_only["Present/Brisk"]:
        selected.append("Present/Brisk")
    if atypical is not None and atypical >= T_KEEP and not outcome.option_spike_only["Atypical figures present"]:
        selected.append("Atypical figures present")
    if selected:
        outcome.selected_options = selected
        outcome.triggering_conditions += [
            "triggered_multi_label_selection", "mitotic_inconspicuous_excludes_positive"
        ]
    else:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += ["triggered_unable_to_confirm", "weak_overall_signal"]
    return outcome


def rule_tumour_border(
    rule: RuleSpec, matrices: Mapping[str, np.ndarray], mask: np.ndarray
) -> RuleOutcome:
    outcome = _base_outcome()
    if int(np.sum(mask)) < N_VALID_MIN_ANY:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "target_structure_not_in_view"
        ]
        return outcome

    options = (
        "Absent, No tumour",
        "Well-circumscribed/Pushing",
        "Irregular/Infiltrative",
        "Pseudoinfiltrative",
    )
    scores = {
        option: _aggregate_option(matrices, mask, option, "hybrid") for option in options
    }
    outcome.option_scores.update(scores)
    outcome.option_effective_scores.update(scores)
    for option in options:
        outcome.option_agg_mode[option] = "hybrid"
        outcome.option_activated_ratio[option] = _activated_ratio(matrices, mask, option)
        outcome.option_spike_only[option] = _is_spike_only(matrices, mask, option)
    resolved, details = _resolve_absent(
        matrices, mask, options[0], options[1:], "hybrid"
    )
    outcome.debug["absent_evaluation"] = details
    if resolved:
        outcome.selected_options = [options[0]]
        outcome.triggering_conditions += [
            "triggered_absent", "no_tumour_excludes_border_patterns"
        ]
        return outcome
    chosen = _single_choice({option: scores[option] for option in options[1:]})
    if chosen is None:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "conflicting_evidence_no_resolution"
        ]
    else:
        outcome.selected_options = [chosen]
        outcome.triggering_conditions.append("triggered_near_single_resolution")
    return outcome


def rule_myoepithelial_cell_layer(
    rule: RuleSpec, matrices: Mapping[str, np.ndarray], mask: np.ndarray
) -> RuleOutcome:
    outcome = _base_outcome()
    if int(np.sum(mask)) < N_VALID_MIN_ANY:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "visual_detail_insufficient"
        ]
        return outcome
    options = (
        "Visibly Intact/Prominent", "Attenuated/Indiscernible", "Visibly Absent"
    )
    scores = {
        option: _aggregate_option(matrices, mask, option, "hybrid") for option in options
    }
    outcome.option_scores.update(scores)
    outcome.option_effective_scores.update(scores)
    for option in options:
        outcome.option_agg_mode[option] = "hybrid"
        outcome.option_activated_ratio[option] = _activated_ratio(matrices, mask, option)
        outcome.option_spike_only[option] = _is_spike_only(matrices, mask, option)
    chosen = _single_choice(scores)
    if chosen is None:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "conflicting_evidence_no_resolution"
        ]
    else:
        outcome.selected_options = [chosen]
        outcome.triggering_conditions.append("triggered_near_single_resolution")
    return outcome


def _record_options(
    outcome: RuleOutcome,
    matrices: Mapping[str, np.ndarray],
    mask: np.ndarray,
    modes: Mapping[str, str],
) -> dict[str, float | None]:
    scores: dict[str, float | None] = {}
    for option, mode in modes.items():
        score = _aggregate_option(matrices, mask, option, mode)
        scores[option] = score
        outcome.option_scores[option] = score
        outcome.option_effective_scores[option] = score
        outcome.option_agg_mode[option] = mode
        outcome.option_activated_ratio[option] = _activated_ratio(matrices, mask, option)
        outcome.option_spike_only[option] = _is_spike_only(matrices, mask, option)
    return scores


def _record_absent(
    outcome: RuleOutcome,
    matrices: Mapping[str, np.ndarray],
    mask: np.ndarray,
    positive_options: Sequence[str],
    mode: str,
) -> bool:
    resolved, details = _resolve_absent(
        matrices, mask, "Absent", positive_options, mode
    )
    outcome.debug["absent_evaluation"] = details
    outcome.option_scores["Absent"] = details["S_abs"]
    outcome.option_effective_scores["Absent"] = details["S_abs"]
    outcome.option_agg_mode["Absent"] = mode
    outcome.option_activated_ratio["Absent"] = _activated_ratio(matrices, mask, "Absent")
    outcome.option_spike_only["Absent"] = False
    return resolved


def rule_endoluminal_secretion(
    rule: RuleSpec, matrices: Mapping[str, np.ndarray], mask: np.ndarray
) -> RuleOutcome:
    outcome = _base_outcome()
    if int(np.sum(mask)) < N_VALID_MIN_ANY:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "insufficient_relevant_windows"
        ]
        return outcome
    positive = (
        "Physiological", "Eosinophilic/Proteinaceous", "Mucinous", "Cellular debris",
        "Mucin pools/Extracellular mucin", "Present, Not Otherwise Specified",
    )
    if _record_absent(outcome, matrices, mask, positive, "hybrid"):
        outcome.selected_options = ["Absent"]
        outcome.triggering_conditions += ["triggered_absent", "stable_negative_evidence"]
        return outcome
    modes = {
        "Physiological": "mean-heavy",
        "Eosinophilic/Proteinaceous": "hybrid",
        "Mucinous": "hybrid",
        "Cellular debris": "topk-heavy",
        "Mucin pools/Extracellular mucin": "topk-heavy",
        "Present, Not Otherwise Specified": "hybrid",
    }
    scores = _record_options(outcome, matrices, mask, modes)
    selected = _multi_choice(scores, outcome.option_activated_ratio, 2)
    if not selected:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += ["triggered_unable_to_confirm", "weak_overall_signal"]
        return outcome
    conditions = []
    specifics = set(positive[:-1])
    if "Present, Not Otherwise Specified" in selected and specifics & set(selected):
        selected.remove("Present, Not Otherwise Specified")
        conditions.append("specific_secretion_overrides_present_nos")
    pathologic = set(positive[1:-1])
    if "Physiological" in selected and pathologic & set(selected):
        selected.remove("Physiological")
        conditions.append("baseline_removed_due_to_positive")
    outcome.selected_options = selected or [rule.neutral_option]
    if selected:
        outcome.triggering_conditions += ["triggered_multi_label_selection", *conditions]
    else:
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "empty_after_rule_cleanup"
        ]
    return outcome


def rule_necrosis(
    rule: RuleSpec, matrices: Mapping[str, np.ndarray], mask: np.ndarray
) -> RuleOutcome:
    outcome = _base_outcome()
    if int(np.sum(mask)) < N_VALID_MIN_ANY:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "insufficient_relevant_windows"
        ]
        return outcome
    positive = ("Focal/Punctate", "Comedonecrosis", "Present, Not Otherwise Specified")
    if _record_absent(outcome, matrices, mask, positive, "hybrid"):
        outcome.selected_options = ["Absent"]
        outcome.triggering_conditions += ["triggered_absent", "stable_negative_evidence"]
        return outcome
    modes = {
        "Focal/Punctate": "hybrid",
        "Comedonecrosis": "topk-heavy",
        "Present, Not Otherwise Specified": "hybrid",
    }
    scores = _record_options(outcome, matrices, mask, modes)
    chosen = _single_choice(scores)
    if chosen is None:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "conflicting_evidence_no_resolution"
        ]
        return outcome
    comedo = scores["Comedonecrosis"]
    nos = scores["Present, Not Otherwise Specified"]
    if comedo is not None and comedo >= T_KEEP and comedo >= float(nos or -999.0):
        chosen = "Comedonecrosis"
        outcome.triggering_conditions.append("comedonecrosis_overrides_present_nos")
    outcome.selected_options = [chosen]
    outcome.triggering_conditions.append("triggered_single_best_option")
    return outcome


def rule_calcifications(
    rule: RuleSpec, matrices: Mapping[str, np.ndarray], mask: np.ndarray
) -> RuleOutcome:
    outcome = _base_outcome()
    if int(np.sum(mask)) < N_VALID_MIN_ANY:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "visual_detail_insufficient"
        ]
        return outcome
    specific = (
        "Coarse/Popcorn", "Psammomatous", "Microcalcifications", "Linear", "Branching",
        "Fine pleomorphic/Clustered", "Amorphous", "Present, Not Otherwise Specified",
    )
    if _record_absent(outcome, matrices, mask, specific, "topk-heavy"):
        outcome.selected_options = ["Absent"]
        outcome.triggering_conditions += ["triggered_absent", "stable_negative_evidence"]
        return outcome
    modes = {option: "topk-heavy" for option in specific}
    modes["Present, Not Otherwise Specified"] = "hybrid"
    scores = _record_options(outcome, matrices, mask, modes)
    selected = _multi_choice(scores, outcome.option_activated_ratio, 2)
    if not selected:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += ["triggered_unable_to_confirm", "weak_overall_signal"]
        return outcome
    conditions = []
    if "Present, Not Otherwise Specified" in selected and len(selected) > 1:
        selected.remove("Present, Not Otherwise Specified")
        conditions.append("specific_calcification_overrides_present_nos")
    outcome.selected_options = selected
    outcome.triggering_conditions += ["triggered_multi_label_selection", *conditions]
    return outcome


def rule_squamous_sebaceous(
    rule: RuleSpec, matrices: Mapping[str, np.ndarray], mask: np.ndarray
) -> RuleOutcome:
    outcome = _base_outcome()
    if int(np.sum(mask)) < N_VALID_MIN_ANY:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "visual_detail_insufficient"
        ]
        return outcome
    positive = ("Squamous", "Sebaceous", "Present, Not Otherwise Specified")
    if _record_absent(outcome, matrices, mask, positive, "hybrid"):
        outcome.selected_options = ["Absent"]
        outcome.triggering_conditions += ["triggered_absent", "stable_negative_evidence"]
        return outcome
    scores = _record_options(
        outcome, matrices, mask, {option: "hybrid" for option in positive}
    )
    selected = _multi_choice(scores, outcome.option_activated_ratio, 2)
    if not selected:
        outcome.selected_options = [rule.neutral_option]
        outcome.triggering_conditions += ["triggered_unable_to_confirm", "weak_overall_signal"]
        return outcome
    conditions = []
    if "Present, Not Otherwise Specified" in selected and {
        "Squamous", "Sebaceous"
    } & set(selected):
        selected.remove("Present, Not Otherwise Specified")
        conditions.append("nos_removed_due_to_specific_subtype")
    if {"Squamous", "Sebaceous"} <= set(selected):
        squamous = _score_for_compare(scores, "Squamous")
        sebaceous = _score_for_compare(scores, "Sebaceous")
        if abs(squamous - sebaceous) >= MARGIN_MULTI:
            selected = ["Squamous" if squamous > sebaceous else "Sebaceous"]
            conditions.append("triggered_near_single_resolution")
    outcome.selected_options = selected
    outcome.triggering_conditions += ["triggered_multi_label_selection", *conditions]
    return outcome


def evaluate_attribute(
    attribute: str,
    normalized_matrices: Mapping[str, np.ndarray],
    valid_mask: np.ndarray,
) -> RuleOutcome:
    try:
        rule = RULE_SPECS[attribute]
    except KeyError as exc:
        raise KeyError(f"Missing v0 rule for visual attribute: {attribute}") from exc
    custom = {
        "Mitotic_Activity": rule_mitotic_activity,
        "Tumour_Border": rule_tumour_border,
        "Myoepithelial_Cell_Layer": rule_myoepithelial_cell_layer,
        "Endoluminal_Secretion": rule_endoluminal_secretion,
        "Necrosis": rule_necrosis,
        "Calcifications": rule_calcifications,
        "Squamous_Sebaceous_Differentiation": rule_squamous_sebaceous,
    }
    if attribute in custom:
        outcome = custom[attribute](rule, normalized_matrices, valid_mask)
    else:
        outcome = _postprocess_rule(
            attribute,
            run_attribute_rule_generic(rule, normalized_matrices, valid_mask),
        )
    if NEUTRAL_OPTION in outcome.selected_options and len(outcome.selected_options) > 1:
        outcome.selected_options = [NEUTRAL_OPTION]
        outcome.triggering_conditions.append("neutral_state_exclusive")
    outcome.selected_options = list(dict.fromkeys(outcome.selected_options))
    outcome.triggering_conditions = list(dict.fromkeys(outcome.triggering_conditions))
    if not outcome.selected_options:
        outcome.selected_options = [NEUTRAL_OPTION]
        outcome.triggering_conditions += [
            "triggered_unable_to_confirm", "empty_selection_fallback"
        ]
    return outcome


def decision_parameters(
    *,
    attribute: str,
    options: Sequence[str],
    outcome: RuleOutcome,
    raw_matrices: Mapping[str, np.ndarray],
    normalized_matrices: Mapping[str, np.ndarray],
    normalization_stats: Mapping[str, Mapping[str, float]],
    valid_mask: np.ndarray,
    relevant_threshold: float,
    query_text_mode: str,
    query_text_idx: int,
) -> dict[str, Any]:
    rule = RULE_SPECS[attribute]
    total = int(valid_mask.size)
    valid = int(np.sum(valid_mask))
    option_metrics = {}
    for option in options:
        raw = raw_matrices[option]
        normalized = normalized_matrices[option]
        option_metrics[option] = {
            "raw_max_similarity": float(np.max(raw)) if raw.size else None,
            "normalized_max_similarity": float(np.max(normalized)) if normalized.size else None,
            "normalization_p5": float(normalization_stats[option]["p5"]),
            "normalization_p95": float(normalization_stats[option]["p95"]),
            "aggregation_score": outcome.option_scores.get(option),
            "aggregation_score_effective": outcome.option_effective_scores.get(option),
            "aggregation_mode": outcome.option_agg_mode.get(option),
            "activated_ratio": outcome.option_activated_ratio.get(option),
            "spike_only": bool(outcome.option_spike_only.get(option, False)),
            "considered_in_decision": option in outcome.option_scores,
        }
    return {
        "algorithm": ALGORITHM,
        "rule_profile": RULE_PROFILE,
        "query_text_mode": query_text_mode,
        "query_text_idx": query_text_idx if query_text_mode == "index" else None,
        "query_matrix_aggregation": (
            "single_query_matrix"
            if query_text_mode == "index"
            else "pointwise_mean_query_matrices_per_option"
        ),
        "normalization": {
            "method": "robust_minmax_p5_p95_per_option_per_attribute_per_roi",
            "if_p95_equals_p5": "all_zero",
        },
        "relevant_mask": {
            "threshold": relevant_threshold,
            "neutral_excluded": True,
            "total_windows": total,
            "valid_windows": valid,
            "valid_ratio": float(valid / total) if total else 0.0,
        },
        "rule_profile_parameters": {
            "selection_mode": rule.selection_mode,
            "agg_mode": rule.agg_mode,
            "max_labels": rule.max_labels if rule.max_labels is not None else MAX_LABELS_DEFAULT,
            "neutral_option": rule.neutral_option,
            "absent_option": rule.absent_option,
            "baseline_options": list(rule.baseline_options),
            "positive_options": list(rule.positive_options),
        },
        "thresholds": {
            "K": K,
            "N_VALID_MIN_ANY": N_VALID_MIN_ANY,
            "N_VALID_MIN_ABS": N_VALID_MIN_ABS,
            "MARGIN_SINGLE": MARGIN_SINGLE,
            "MARGIN_MULTI": MARGIN_MULTI,
            "T_KEEP": T_KEEP,
            "T_ABS": T_ABS,
            "C_POS_MAX_FOR_ABS": C_POS_MAX_FOR_ABS,
            "C_MIN_MULTI": C_MIN_MULTI,
            "SPIKE_DELTA": SPIKE_DELTA,
            "MAX_LABELS_DEFAULT": MAX_LABELS_DEFAULT,
        },
        "option_metrics": option_metrics,
        "debug": outcome.debug,
    }
