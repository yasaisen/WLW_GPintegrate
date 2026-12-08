"""CONCH prompt-ensemble scoring with an assessability-based fallback.

Decision policy ``ensemble_assessability`` (Person D 2.1):

1. Every non-neutral option is represented by one CONCH text prototype: the
   re-normalised mean of the unit text embeddings of all of its retrieval
   queries rendered through every prompt template.
2. For every view window, option probabilities are the softmax of the cosine
   similarities scaled by CONCH's learned logit scale; per view they are
   averaged over windows and views are averaged with equal weight.
3. ``Unable to confirm`` is not a text query. It is a fallback whose score ``u``
   is CONCH evidence that the structure an attribute describes cannot be
   assessed: relevant-structure prompts versus non-assessable prompts
   (fat, blur, background, artifact) with equal prior, using the top-quantile
   relevance windows of each unpadded view.
4. Absence fallback (optional, ``conchScoring.absence``): for attributes with
   an absence option (label ``Absent`` or ``Absent, ...``) the absence option
   is decided hierarchically.  Per window, presence is ``1 - softmax([absent +
   log m, positive_1..m])[0]`` (equal prior absent vs present), averaged over
   the top-quantile windows of each unpadded view; then ``p(absent) = 1 -
   presence`` and ``p(option) = presence * p(option | positive options)``.
5. Option scores are ``(1 - u) * p``.  ``Unable to confirm`` is predicted
   exactly when ``u`` exceeds the best option score, so the ranking surface and
   the final label agree.
6. Multi-label output (optional, ``conchScoring.multiLabel``; Person D 2.3):
   for ``morphology`` attributes up to the legacy rule ``max_labels`` options
   and, with ``ordinalAdjacent``, for ``ordinal`` attributes the grade adjacent
   to the top grade (at most two) are added when their score is at least
   ``ratio`` times the top score and above ``u``.  Absence options and
   ``... Not Otherwise Specified`` never take part in a multi-label set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from components.person_d.attribute_rules_v0 import RULE_SPECS

POLICY = "ensemble_assessability"
NEUTRAL_OPTION = "Unable to confirm"
PADDED_VIEW = "global_pad"


@dataclass(frozen=True)
class EnsembleFeature:
    category: str
    feature: str
    options: tuple[str, ...]  # non-neutral options, in vocabulary order
    prompts: tuple[tuple[str, ...], ...]  # per option, rendered prompts
    assess_group: str
    absence_index: int | None = None  # index into options of the absence option
    option_type: str = ""  # visualAttrs.<feature>.type (morphology / ordinal / opposition)
    max_labels: int = 1  # legacy rule max_labels, used for morphology multi-label output


@dataclass(frozen=True)
class MultiLabelSpec:
    ratio: float
    ordinal_adjacent: bool


def is_absence_option(option: str) -> bool:
    return option == "Absent" or option.startswith("Absent,")


@dataclass(frozen=True)
class AssessGroup:
    name: str
    relevant: tuple[str, ...]
    non_assessable: tuple[str, ...]


def softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - values.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def _strings(value: Any, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context} must be a nonempty list of strings")
    result = tuple(item.strip() for item in value if isinstance(item, str) and item.strip())
    if len(result) != len(value):
        raise ValueError(f"{context} contains an empty or non-string entry")
    return result


def multi_label_spec(prompt_document: Mapping[str, Any]) -> MultiLabelSpec | None:
    """Multi-label output settings, or None when single-label output is used."""

    spec = prompt_document.get("conchScoring", {}).get("multiLabel")
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        raise ValueError("conchScoring.multiLabel must be an object")
    ratio = spec.get("ratio")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 < ratio <= 1:
        raise ValueError("conchScoring.multiLabel.ratio must be in (0, 1]")
    adjacent = spec.get("ordinalAdjacent", False)
    if not isinstance(adjacent, bool):
        raise ValueError("conchScoring.multiLabel.ordinalAdjacent must be a boolean")
    return MultiLabelSpec(float(ratio), adjacent)


def excluded_from_multi_label(option: str) -> bool:
    return is_absence_option(option) or "Not Otherwise Specified" in option


def absence_top_fraction(prompt_document: Mapping[str, Any]) -> float | None:
    """Top fraction of the absence fallback, or None when it is disabled."""

    absence = prompt_document.get("conchScoring", {}).get("absence")
    if absence is None:
        return None
    if not isinstance(absence, Mapping):
        raise ValueError("conchScoring.absence must be an object")
    value = absence.get("topFraction")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise ValueError("conchScoring.absence.topFraction must be in (0, 1]")
    return float(value)


def load_ensemble_specs(
    prompt_document: Mapping[str, Any],
) -> tuple[list[EnsembleFeature], dict[str, AssessGroup], float]:
    """Validate prompt metadata 1.2.2 and expand option prompts."""

    scoring = prompt_document.get("conchScoring")
    if not isinstance(scoring, Mapping):
        raise ValueError("Prompt metadata requires a conchScoring object")
    templates = _strings(scoring.get("promptTemplates"), "conchScoring.promptTemplates")
    for template in templates:
        if template.count("{}") != 1:
            raise ValueError(f"Prompt template must contain exactly one '{{}}': {template!r}")
    assess = scoring.get("assessability")
    if not isinstance(assess, Mapping):
        raise ValueError("conchScoring requires an assessability object")
    non_assessable = _strings(assess.get("nonAssessable"), "assessability.nonAssessable")
    top_fraction = assess.get("topFraction")
    if isinstance(top_fraction, bool) or not isinstance(top_fraction, (int, float)) or not 0 < top_fraction <= 1:
        raise ValueError("assessability.topFraction must be in (0, 1]")
    raw_groups = assess.get("groups")
    if not isinstance(raw_groups, Mapping) or not raw_groups:
        raise ValueError("assessability.groups must be a nonempty object")
    groups: dict[str, AssessGroup] = {}
    feature_group: dict[str, str] = {}
    for name, group in raw_groups.items():
        relevant = _strings(group.get("relevant"), f"assessability.groups.{name}.relevant")
        excluded = set(group.get("excludeNonAssessable", []))
        unknown = excluded - set(non_assessable)
        if unknown:
            raise ValueError(f"assessability group {name} excludes unknown prompts {sorted(unknown)}")
        kept = tuple(p for p in non_assessable if p not in excluded)
        if not kept:
            raise ValueError(f"assessability group {name} has no non-assessable prompt")
        groups[name] = AssessGroup(name, relevant, kept)
        for feature in _strings(group.get("attributes"), f"assessability.groups.{name}.attributes"):
            if feature in feature_group:
                raise ValueError(f"Attribute {feature} belongs to two assessability groups")
            feature_group[feature] = name

    definitions = prompt_document.get("visualAttrs")
    if not isinstance(definitions, Mapping):
        raise ValueError("Prompt metadata requires visualAttrs")
    features: list[EnsembleFeature] = []
    for category, attrs in definitions.items():
        for feature, definition in attrs.items():
            if feature not in feature_group:
                raise ValueError(f"Attribute {feature} has no assessability group")
            options = [o for o in definition["options"] if o != NEUTRAL_OPTION]
            if NEUTRAL_OPTION not in definition["options"]:
                raise ValueError(f"Missing {NEUTRAL_OPTION!r} option: {category}.{feature}")
            retrieval = definition.get("visualRetrieval", {})
            prompts = []
            for option in options:
                queries = _strings(retrieval.get(option), f"{category}.{feature}.{option}.visualRetrieval")
                prompts.append(tuple(template.format(q) for q in queries for template in templates))
            absent = [i for i, option in enumerate(options) if is_absence_option(option)]
            if len(absent) > 1:
                raise ValueError(f"{category}.{feature} has more than one absence option")
            rule = RULE_SPECS.get(feature)
            features.append(
                EnsembleFeature(
                    category,
                    feature,
                    tuple(options),
                    tuple(prompts),
                    feature_group[feature],
                    absent[0] if absent else None,
                    str(definition.get("type", "")),
                    int(rule.max_labels or 1) if rule is not None else 1,
                )
            )
    unused = set(feature_group) - {f.feature for f in features}
    if unused:
        raise ValueError(f"assessability groups name unknown attributes {sorted(unused)}")
    return features, groups, float(top_fraction)


def all_prompts(features: Sequence[EnsembleFeature], groups: Mapping[str, AssessGroup]) -> list[str]:
    prompts = [p for f in features for option in f.prompts for p in option]
    for group in groups.values():
        prompts.extend(group.relevant)
        prompts.extend(group.non_assessable)
    return list(dict.fromkeys(prompts))


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def build_text_matrices(
    features: Sequence[EnsembleFeature],
    groups: Mapping[str, AssessGroup],
    embeddings: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Option prototypes per feature, and [relevant; non-assessable...] per group."""

    option_mats = {
        f.feature: np.stack(
            [_unit(np.mean([embeddings[p] for p in prompts], axis=0)) for prompts in f.prompts]
        ).astype(np.float32)
        for f in features
    }
    assess_mats = {
        name: np.stack(
            [_unit(np.mean([embeddings[p] for p in g.relevant], axis=0))]
            + [np.asarray(embeddings[p]) for p in g.non_assessable]
        ).astype(np.float32)
        for name, g in groups.items()
    }
    return option_mats, assess_mats


def option_probabilities(
    views: Mapping[str, np.ndarray], prototypes: np.ndarray, logit_scale: float
) -> np.ndarray:
    total = np.zeros(prototypes.shape[0], dtype=np.float64)
    for embeddings in views.values():
        total += softmax(logit_scale * (embeddings @ prototypes.T), axis=1).mean(axis=0)
    return total / len(views)


def not_assessable_evidence(
    views: Mapping[str, np.ndarray],
    assess_matrix: np.ndarray,
    logit_scale: float,
    top_fraction: float,
) -> float:
    relevance = []
    prior = np.log(assess_matrix.shape[0] - 1)
    for name, embeddings in views.items():
        if name == PADDED_VIEW:
            continue
        logits = logit_scale * (embeddings @ assess_matrix.T)
        logits[:, 0] += prior
        per_window = softmax(logits, axis=1)[:, 0]
        count = max(1, int(round(top_fraction * per_window.shape[0])))
        relevance.append(float(np.sort(per_window)[-count:].mean()))
    if not relevance:
        raise ValueError("Assessability requires at least one unpadded view")
    return 1.0 - float(np.mean(relevance))


def presence_evidence(
    views: Mapping[str, np.ndarray],
    prototypes: np.ndarray,
    absence_index: int,
    logit_scale: float,
    top_fraction: float,
) -> float:
    """CONCH evidence that any positive option is present (equal prior vs absence)."""

    order = [absence_index] + [i for i in range(prototypes.shape[0]) if i != absence_index]
    matrix = prototypes[order]
    prior = np.log(matrix.shape[0] - 1)
    values = []
    for name, embeddings in views.items():
        if name == PADDED_VIEW:
            continue
        logits = logit_scale * (embeddings @ matrix.T)
        logits[:, 0] += prior
        per_window = 1.0 - softmax(logits, axis=1)[:, 0]
        count = max(1, int(round(top_fraction * per_window.shape[0])))
        values.append(float(np.sort(per_window)[-count:].mean()))
    if not values:
        raise ValueError("Absence fallback requires at least one unpadded view")
    return float(np.mean(values))


def feature_probabilities(
    feature: EnsembleFeature,
    views: Mapping[str, np.ndarray],
    prototypes: np.ndarray,
    logit_scale: float,
    absence_fraction: float | None,
) -> np.ndarray:
    a = feature.absence_index
    if absence_fraction is None or a is None:
        return option_probabilities(views, prototypes, logit_scale)
    positive = [i for i in range(prototypes.shape[0]) if i != a]
    presence = presence_evidence(views, prototypes, a, logit_scale, absence_fraction)
    probabilities = np.zeros(prototypes.shape[0], dtype=np.float64)
    probabilities[a] = 1.0 - presence
    probabilities[positive] = presence * option_probabilities(views, prototypes[positive], logit_scale)
    return probabilities


def multi_label_selection(
    feature: EnsembleFeature, scores: Mapping[str, float], top: str, u: float, spec: MultiLabelSpec
) -> list[str]:
    if excluded_from_multi_label(top):
        return [top]
    options = list(feature.options)
    if feature.option_type == "morphology":
        cap = feature.max_labels
        candidates = [o for o in options if o != top and not excluded_from_multi_label(o)]
    elif feature.option_type == "ordinal" and spec.ordinal_adjacent:
        cap = 2
        index = options.index(top)
        candidates = [
            options[j]
            for j in (index - 1, index + 1)
            if 0 <= j < len(options) and not excluded_from_multi_label(options[j])
        ]
    else:
        return [top]
    candidates.sort(key=lambda o: -scores[o])
    selected = [top]
    for option in candidates:
        if len(selected) >= cap:
            break
        if scores[option] >= spec.ratio * scores[top] and scores[option] > u:
            selected.append(option)
    return selected


def decide(
    options: Sequence[str], probabilities: np.ndarray, u: float
) -> tuple[list[str], dict[str, float], dict[str, Any]]:
    scaled = (1.0 - u) * np.asarray(probabilities, dtype=np.float64)
    top = int(np.argmax(scaled))
    scores = {option: float(value) for option, value in zip(options, scaled)}
    scores[NEUTRAL_OPTION] = float(u)
    fallback = bool(u > scaled[top])
    decision = {
        "best_scored_option": options[top],
        "best_scored_similarity": float(scaled[top]),
        "threshold": float(u),
        "comparison": ">=",
        "fallback_used": fallback,
        "fallback_label": NEUTRAL_OPTION,
    }
    return ([NEUTRAL_OPTION] if fallback else [options[top]]), scores, decision


def score_views(
    features: Sequence[EnsembleFeature],
    option_mats: Mapping[str, np.ndarray],
    assess_mats: Mapping[str, np.ndarray],
    views: Mapping[str, np.ndarray],
    *,
    logit_scale: float,
    top_fraction: float,
    absence_fraction: float | None = None,
    multi_label: MultiLabelSpec | None = None,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, dict[str, dict[str, Any]]]]:
    values: dict[str, dict[str, list[str]]] = {}
    predictions: dict[str, dict[str, dict[str, Any]]] = {}
    evidence_cache: dict[str, float] = {}
    for f in features:
        probabilities = feature_probabilities(
            f, views, option_mats[f.feature], logit_scale, absence_fraction
        )
        if f.assess_group not in evidence_cache:
            evidence_cache[f.assess_group] = not_assessable_evidence(
                views, assess_mats[f.assess_group], logit_scale, top_fraction
            )
        u = evidence_cache[f.assess_group]
        selected, scores, decision = decide(f.options, probabilities, u)
        if multi_label is not None and not decision["fallback_used"]:
            selected = multi_label_selection(f, scores, selected[0], u, multi_label)
        values.setdefault(f.category, {})[f.feature] = selected
        predictions.setdefault(f.category, {})[f.feature] = {
            "prediction": selected,
            "decision": decision,
            "scores": scores,
        }
    return values, predictions


__all__ = [
    "POLICY",
    "MultiLabelSpec",
    "multi_label_selection",
    "multi_label_spec",
    "absence_top_fraction",
    "feature_probabilities",
    "is_absence_option",
    "presence_evidence",
    "AssessGroup",
    "EnsembleFeature",
    "all_prompts",
    "build_text_matrices",
    "decide",
    "load_ensemble_specs",
    "not_assessable_evidence",
    "option_probabilities",
    "score_views",
]
