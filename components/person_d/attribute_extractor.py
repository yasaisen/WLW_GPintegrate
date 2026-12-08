"""CONCH sliding-window visual-attribute extraction using legacy v0 rules."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from components.person_d.attribute_rules_v0 import (
    ALGORITHM,
    NEUTRAL_OPTION,
    RULE_PROFILE,
    build_relevant_mask,
    decision_parameters,
    evaluate_attribute,
    normalize_option_matrices,
)
from contracts.paths import resolve_person_reference_path


MODEL_NAME = "conch_ViT-B-16"
UNABLE_LABEL = NEUTRAL_OPTION
QUERY_TEXT_MODES = frozenset({"all", "index"})


@dataclass(frozen=True)
class FeatureSpec:
    """Prompt selection for one controlled visual attribute."""

    category: str
    feature: str
    has_absent: bool
    options: tuple[str, ...]
    prompts_by_option: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class ExtractionResult:
    values: dict[str, dict[str, list[str]]]
    predictions: dict[str, dict[str, dict[str, Any]]]
    input_size: tuple[int, int]
    mpp_rescaled_size: tuple[int, int]
    processed_size: tuple[int, int]
    window_count: int
    current_mpp: Any = None
    target_mpp: float = 0.5
    mpp_imputed: bool = False


def _nonempty_strings(value: Any, *, context: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{context} must be a list")
    result = [item.strip() for item in value if isinstance(item, str) and item.strip()]
    if len(result) != len(value):
        raise ValueError(f"{context} contains an empty or non-string query")
    return result


def visual_attribute_vocabulary(
    prompt_document: Mapping[str, Any],
) -> dict[str, dict[str, list[str]]]:
    definitions = prompt_document.get("visualAttrs")
    if not isinstance(definitions, Mapping) or not definitions:
        raise ValueError("Prompt metadata requires a nonempty visualAttrs object")
    vocabulary: dict[str, dict[str, list[str]]] = {}
    for category, features in definitions.items():
        if not isinstance(category, str) or not isinstance(features, Mapping) or not features:
            raise ValueError("Prompt metadata contains an invalid visualAttrs category")
        vocabulary[category] = {}
        for feature, definition in features.items():
            if not isinstance(feature, str) or not isinstance(definition, Mapping):
                raise ValueError(f"Invalid prompt metadata feature in {category}")
            options = _nonempty_strings(
                definition.get("options"), context=f"{category}.{feature}.options"
            )
            if len(options) != len(set(options)):
                raise ValueError(f"Duplicate options in {category}.{feature}")
            vocabulary[category][feature] = options
    return vocabulary


def load_prompt_specs(
    prompt_document: Mapping[str, Any],
    *,
    query_text_mode: str,
    query_text_idx: int,
    candidate: Mapping[str, Any] | None = None,
) -> tuple[list[FeatureSpec], list[str]]:
    """Validate prompts and select one or all queries for every option."""

    if prompt_document.get("version") not in {"1.2.1", "1.2.2"}:
        raise ValueError("Expected visualAttrs prompt metadata version 1.2.1 or 1.2.2")
    if query_text_mode not in QUERY_TEXT_MODES:
        raise ValueError(f"query_text_mode must be one of {sorted(QUERY_TEXT_MODES)}")
    if isinstance(query_text_idx, bool) or not isinstance(query_text_idx, int) or query_text_idx < 0:
        raise ValueError("query_text_idx must be a nonnegative integer")

    definitions = prompt_document.get("visualAttrs")
    vocabulary = visual_attribute_vocabulary(prompt_document)
    if candidate is not None:
        if set(candidate) != set(vocabulary):
            raise ValueError("candidateReference categories differ from prompt metadata")
        for category, features in vocabulary.items():
            candidate_features = candidate.get(category)
            if not isinstance(candidate_features, Mapping) or set(candidate_features) != set(features):
                raise ValueError(
                    f"candidateReference features differ from prompt metadata in {category}"
                )
            for feature, options in features.items():
                candidate_definition = candidate_features[feature]
                if not isinstance(candidate_definition, Mapping) or candidate_definition.get("options") != options:
                    raise ValueError(
                        f"candidateReference options differ from prompt metadata: {category}.{feature}"
                    )

    specs: list[FeatureSpec] = []
    prompts: list[str] = []
    for category, features in vocabulary.items():
        for feature, options in features.items():
            definition = definitions[category][feature]
            has_absent = bool(definition.get("hasAbsent", False))
            if UNABLE_LABEL not in options:
                raise ValueError(f"Missing {UNABLE_LABEL!r} option: {category}.{feature}")
            retrieval = definition.get("visualRetrieval")
            if not isinstance(retrieval, Mapping):
                raise ValueError(f"Missing visualRetrieval object: {category}.{feature}")
            option_prompts: list[tuple[str, tuple[str, ...]]] = []
            for option in options:
                available = _nonempty_strings(
                    retrieval.get(option),
                    context=f"{category}.{feature}.{option}.visualRetrieval",
                )
                if not available:
                    raise ValueError(f"No query text: {category}.{feature}={option}")
                if query_text_mode == "index":
                    if query_text_idx >= len(available):
                        raise ValueError(
                            f"Missing query_text_idx={query_text_idx}: "
                            f"{category}.{feature}={option}"
                        )
                    selected = (available[query_text_idx],)
                else:
                    selected = tuple(available)
                option_prompts.append((option, selected))
                prompts.extend(selected)
            specs.append(
                FeatureSpec(
                    category=category,
                    feature=feature,
                    has_absent=has_absent,
                    options=tuple(options),
                    prompts_by_option=tuple(option_prompts),
                )
            )
    unique_prompts = list(dict.fromkeys(prompts))
    if not unique_prompts:
        raise ValueError("No CONCH visual-attribute prompts found")
    return specs, unique_prompts


def sliding_window_boxes(
    width: int, height: int, window_size: int, stride: int
) -> list[tuple[int, int, int, int]]:
    """Reference-compatible row-major placement of complete windows only."""

    if width < window_size or height < window_size:
        return []
    return [
        (x, y, x + window_size, y + window_size)
        for y in range(0, height - window_size + 1, stride)
        for x in range(0, width - window_size + 1, stride)
    ]


def resize_min_side(image: Image.Image, window_size: int) -> Image.Image:
    shortest = min(image.size)
    if shortest >= window_size:
        return image
    scale = window_size / shortest
    size = tuple(max(1, round(side * scale)) for side in image.size)
    return image.resize(size, Image.Resampling.BICUBIC)


def _mpp_pair(value: Any) -> tuple[float, float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        pair = (float(value), float(value))
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        pair = (float(value[0]), float(value[1]))
    else:
        raise ValueError(f"Invalid ROI MPP: {value!r}")
    if any(not math.isfinite(part) or part <= 0 for part in pair):
        raise ValueError(f"ROI MPP must be positive and finite: {value!r}")
    return pair


def rescale_to_target_mpp(
    image: Image.Image, current_mpp: Any, target_mpp: float
) -> Image.Image:
    """Apply the reference current-MPP / target-MPP bicubic resize."""

    mpp_x, mpp_y = _mpp_pair(current_mpp)
    if not math.isfinite(target_mpp) or target_mpp <= 0:
        raise ValueError("target_mpp must be positive and finite")
    target_size = (
        max(1, round(image.width * mpp_x / target_mpp)),
        max(1, round(image.height * mpp_y / target_mpp)),
    )
    if target_size == image.size:
        return image
    return image.resize(target_size, Image.Resampling.BICUBIC)


def assign_from_option_matrices(
    specs: Sequence[FeatureSpec],
    option_matrices: Mapping[tuple[str, str, str], np.ndarray],
    option_query_maxima: Mapping[tuple[str, str, str], Sequence[float]],
    *,
    query_text_mode: str,
    query_text_idx: int,
) -> tuple[
    dict[str, dict[str, list[str]]],
    dict[str, dict[str, dict[str, Any]]],
]:
    """Apply the v0 spatial normalization and attribute-specific rule engine."""

    values: dict[str, dict[str, list[str]]] = {}
    predictions: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in specs:
        raw = {
            option: np.asarray(option_matrices[(spec.category, spec.feature, option)], dtype=np.float32)
            for option in spec.options
        }
        shapes = {matrix.shape for matrix in raw.values()}
        if len(shapes) != 1:
            raise ValueError(f"CONCH matrix shape mismatch: {spec.category}.{spec.feature}")
        normalized, stats = normalize_option_matrices(raw)
        mask, relevant_threshold = build_relevant_mask(
            spec.feature, spec.options, normalized
        )
        outcome = evaluate_attribute(spec.feature, normalized, mask)
        parameters = decision_parameters(
            attribute=spec.feature,
            options=spec.options,
            outcome=outcome,
            raw_matrices=raw,
            normalized_matrices=normalized,
            normalization_stats=stats,
            valid_mask=mask,
            relevant_threshold=relevant_threshold,
            query_text_mode=query_text_mode,
            query_text_idx=query_text_idx,
        )
        raw_scores = {
            option: float(np.max(matrix)) if matrix.size else None
            for option, matrix in raw.items()
        }
        query_scores = {
            option: [
                float(value)
                for value in option_query_maxima[(spec.category, spec.feature, option)]
            ]
            for option in spec.options
        }
        selected = list(outcome.selected_options)
        values.setdefault(spec.category, {})[spec.feature] = selected
        predictions.setdefault(spec.category, {})[spec.feature] = {
            "prediction": selected,
            "decision": {
                "algorithm": RULE_PROFILE,
                "selected_options": selected,
                "triggering_conditions": list(outcome.triggering_conditions),
                "parameters": parameters,
            },
            # Raw maxima intentionally remain the Exp-6 score-ranking surface.
            "scores": raw_scores,
            "query_scores": query_scores,
        }
    return values, predictions


class ConchSlidingWindowExtractor:
    """Load CONCH once and apply the v0 rules to every configured attribute."""

    def __init__(
        self,
        model_path: str | Path,
        prompts: Sequence[str],
        specs: Sequence[FeatureSpec],
        *,
        device_name: str,
        batch_size: int,
        target_mpp: float,
        window_size: int,
        stride: int,
        query_text_mode: str,
        query_text_idx: int,
    ) -> None:
        checkpoint = resolve_person_reference_path("person_d", model_path)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"CONCH checkpoint is missing: {checkpoint}")
        import torch
        from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize

        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for Person D but is unavailable")
        self.model, self.preprocess = create_model_from_pretrained(MODEL_NAME, str(checkpoint))
        self.model = self.model.eval().to(self.device)
        self.specs = tuple(specs)
        self.prompts = tuple(prompts)
        self.batch_size = batch_size
        self.target_mpp = target_mpp
        self.window_size = window_size
        self.stride = stride
        self.query_text_mode = query_text_mode
        self.query_text_idx = query_text_idx
        with torch.inference_mode():
            tokens = tokenize(texts=list(self.prompts), tokenizer=get_tokenizer()).to(self.device)
            self.text_embeddings = self.model.encode_text(tokens)

    def extract(self, image: Image.Image, *, current_mpp: Any) -> ExtractionResult:
        import torch

        input_size = image.size
        mpp_imputed = current_mpp is None
        effective_mpp = 1.0 if mpp_imputed else current_mpp
        mpp_image = rescale_to_target_mpp(
            image.convert("RGB"), effective_mpp, self.target_mpp
        )
        mpp_rescaled_size = mpp_image.size
        processed = resize_min_side(mpp_image, self.window_size)
        boxes = sliding_window_boxes(
            processed.width, processed.height, self.window_size, self.stride
        )
        if not boxes:
            raise ValueError("No valid CONCH sliding window after ROI resize")
        rows = 1 + (processed.height - self.window_size) // self.stride
        cols = 1 + (processed.width - self.window_size) // self.stride
        similarities = np.empty((len(self.prompts), len(boxes)), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(boxes), self.batch_size):
                selected_boxes = boxes[start : start + self.batch_size]
                tensors = [self.preprocess(processed.crop(box)) for box in selected_boxes]
                batch = torch.stack(tensors).to(self.device)
                scores = self.model.encode_image(batch) @ self.text_embeddings.T
                batch_scores = scores.detach().cpu().numpy().astype(np.float32)
                similarities[:, start : start + len(selected_boxes)] = batch_scores.T

        prompt_matrices = {
            prompt: similarities[index].reshape(rows, cols)
            for index, prompt in enumerate(self.prompts)
        }
        option_matrices: dict[tuple[str, str, str], np.ndarray] = {}
        option_query_maxima: dict[tuple[str, str, str], list[float]] = {}
        for spec in self.specs:
            for option, prompts in spec.prompts_by_option:
                matrices = [prompt_matrices[prompt] for prompt in prompts]
                if len(matrices) == 1:
                    option_matrix = matrices[0]
                else:
                    option_matrix = np.mean(
                        np.stack(matrices, axis=0), axis=0, dtype=np.float32
                    )
                key = (spec.category, spec.feature, option)
                option_matrices[key] = option_matrix
                option_query_maxima[key] = [float(np.max(matrix)) for matrix in matrices]

        values, predictions = assign_from_option_matrices(
            self.specs,
            option_matrices,
            option_query_maxima,
            query_text_mode=self.query_text_mode,
            query_text_idx=self.query_text_idx,
        )
        return ExtractionResult(
            values=values,
            predictions=predictions,
            input_size=input_size,
            mpp_rescaled_size=mpp_rescaled_size,
            processed_size=processed.size,
            window_count=len(boxes),
            current_mpp=effective_mpp,
            target_mpp=self.target_mpp,
            mpp_imputed=mpp_imputed,
        )


__all__ = [
    "ALGORITHM",
    "MODEL_NAME",
    "QUERY_TEXT_MODES",
    "RULE_PROFILE",
    "ConchSlidingWindowExtractor",
    "ExtractionResult",
    "FeatureSpec",
    "assign_from_option_matrices",
    "load_prompt_specs",
    "rescale_to_target_mpp",
    "sliding_window_boxes",
    "visual_attribute_vocabulary",
]
