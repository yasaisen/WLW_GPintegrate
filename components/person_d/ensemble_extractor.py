"""CONCH multi-view prompt-ensemble extractor (decision policy ensemble_assessability)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from components.person_d.attribute_extractor import (
    MODEL_NAME,
    ExtractionResult,
    resize_min_side,
    rescale_to_target_mpp,
    sliding_window_boxes,
)
from components.person_d.ensemble_scoring import (
    PADDED_VIEW,
    absence_top_fraction,
    all_prompts,
    multi_label_spec,
    build_text_matrices,
    load_ensemble_specs,
    score_views,
)
from contracts.paths import resolve_person_reference_path

VIEW_WINDOW = 448
VIEW_STRIDE = 224
SUPPORTED_VIEWS = ("global_pad", "native_s224", "mpp1_s224")


def pad_square(image: Image.Image) -> Image.Image:
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


def grid_crops(image: Image.Image) -> list[Image.Image]:
    processed = resize_min_side(image, VIEW_WINDOW)
    boxes = sliding_window_boxes(processed.width, processed.height, VIEW_WINDOW, VIEW_STRIDE)
    if not boxes:
        raise ValueError("No CONCH view window after ROI resize")
    return [processed.crop(box) for box in boxes]


def view_crops(image: Image.Image, current_mpp: Any, views: Sequence[str]) -> dict[str, list[Image.Image]]:
    crops: dict[str, list[Image.Image]] = {}
    for view in views:
        if view == "global_pad":
            crops[view] = [pad_square(image)]
        elif view == "native_s224":
            crops[view] = grid_crops(image)
        elif view == "mpp1_s224":
            crops[view] = grid_crops(rescale_to_target_mpp(image, current_mpp, 1.0))
        else:
            raise ValueError(f"Unsupported Person D view {view!r}")
    return crops


class ConchEnsembleExtractor:
    """Load CONCH once; score every attribute with the ensemble_assessability policy."""

    def __init__(
        self,
        model_path: str | Path,
        prompt_document: Mapping[str, Any],
        *,
        device_name: str,
        batch_size: int,
        views: Sequence[str],
    ) -> None:
        checkpoint = resolve_person_reference_path("person_d", model_path)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"CONCH checkpoint is missing: {checkpoint}")
        if not views or any(view not in SUPPORTED_VIEWS for view in views):
            raise ValueError(f"views must be a nonempty subset of {SUPPORTED_VIEWS}")
        if all(view == PADDED_VIEW for view in views):
            raise ValueError("ensemble_assessability requires an unpadded view")
        import torch
        from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize

        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for Person D but is unavailable")
        self.model, self.preprocess = create_model_from_pretrained(MODEL_NAME, str(checkpoint))
        self.model = self.model.eval().to(self.device)
        self.batch_size = batch_size
        self.views = tuple(views)
        self.features, self.groups, self.top_fraction = load_ensemble_specs(prompt_document)
        self.absence_fraction = absence_top_fraction(prompt_document)
        self.multi_label = multi_label_spec(prompt_document)
        prompts = all_prompts(self.features, self.groups)
        embeddings: dict[str, np.ndarray] = {}
        with torch.inference_mode():
            self.logit_scale = float(self.model.logit_scale.exp().item())
            for start in range(0, len(prompts), 256):
                chunk = prompts[start : start + 256]
                tokens = tokenize(texts=chunk, tokenizer=get_tokenizer()).to(self.device)
                encoded = self.model.encode_text(tokens).float().cpu().numpy()
                embeddings.update(zip(chunk, encoded))
        self.option_mats, self.assess_mats = build_text_matrices(self.features, self.groups, embeddings)

    def _encode(self, crops: list[Image.Image]) -> np.ndarray:
        import torch

        chunks = []
        with torch.inference_mode():
            for start in range(0, len(crops), self.batch_size):
                batch = torch.stack([self.preprocess(c) for c in crops[start : start + self.batch_size]])
                chunks.append(self.model.encode_image(batch.to(self.device)).float().cpu().numpy())
        return np.concatenate(chunks, axis=0)

    def extract(self, image: Image.Image, *, current_mpp: Any) -> ExtractionResult:
        mpp_imputed = current_mpp is None
        effective_mpp = 1.0 if mpp_imputed else current_mpp
        rgb = image.convert("RGB")
        crops = view_crops(rgb, effective_mpp, self.views)
        embeddings = {view: self._encode(view_crops_) for view, view_crops_ in crops.items()}
        values, predictions = score_views(
            self.features,
            self.option_mats,
            self.assess_mats,
            embeddings,
            logit_scale=self.logit_scale,
            top_fraction=self.top_fraction,
            absence_fraction=self.absence_fraction,
            multi_label=self.multi_label,
        )
        mpp1_size = rescale_to_target_mpp(rgb, effective_mpp, 1.0).size
        return ExtractionResult(
            values=values,
            predictions=predictions,
            input_size=image.size,
            mpp_rescaled_size=mpp1_size,
            processed_size=rgb.size,
            window_count=sum(len(c) for c in crops.values()),
            current_mpp=effective_mpp,
            target_mpp=1.0,
            mpp_imputed=mpp_imputed,
        )


__all__ = ["ConchEnsembleExtractor", "SUPPORTED_VIEWS", "pad_square", "view_crops"]
