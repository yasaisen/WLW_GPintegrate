"""Read E ROI pixels from an existing crop or the source WSI."""

from __future__ import annotations

import math
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from PIL import Image

from contracts.imaging import to_rgb_on_white
from contracts.paths import resolve_run_path


def _open_openslide(path: str) -> Any:
    import openslide

    return openslide.OpenSlide(path)


def _target_size(roi: Mapping[str, Any]) -> tuple[int, int]:
    raw = roi["main_info"]["roi_wh"]
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError(f"ROI {roi['roi_id']}: invalid main_info.roi_wh")
    size = (int(raw[0]), int(raw[1]))
    if any(value <= 0 for value in size):
        raise ValueError(f"ROI {roi['roi_id']}: roi_wh must be positive")
    return size


@dataclass(frozen=True)
class ReadROI:
    image: Image.Image
    current_mpp: float | list[float]


def _mpp_pair(value: Any) -> tuple[float, float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        pair = (float(value), float(value))
    elif isinstance(value, list) and len(value) == 2:
        pair = (float(value[0]), float(value[1]))
    else:
        raise ValueError(f"Invalid level-zero MPP: {value!r}")
    if any(not math.isfinite(part) or part <= 0 for part in pair):
        raise ValueError(f"Level-zero MPP must be positive and finite: {value!r}")
    return pair


def read_wsi_roi(
    slide: Any, roi: Mapping[str, Any], target_mpp: float
) -> Image.Image:
    raw = roi["level0_info"]["xywh"]
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError(f"ROI {roi['roi_id']}: invalid level0_info.xywh")
    x, y, width, height = (int(value) for value in raw)
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError(f"ROI {roi['roi_id']}: invalid level-zero rectangle")
    if x + width > slide.dimensions[0] or y + height > slide.dimensions[1]:
        raise ValueError(f"ROI {roi['roi_id']}: rectangle exceeds WSI dimensions")
    if not math.isfinite(target_mpp) or target_mpp <= 0:
        raise ValueError("target_mpp must be positive and finite")
    mpp_x, mpp_y = _mpp_pair(roi["level0_info"]["mpp"])
    target = (
        max(1, round(width * mpp_x / target_mpp)),
        max(1, round(height * mpp_y / target_mpp)),
    )
    desired_downsample = max(
        1.0, min(target_mpp / mpp_x, target_mpp / mpp_y)
    )
    level = slide.get_best_level_for_downsample(desired_downsample)
    downsample = float(slide.level_downsamples[level])
    source_size = (math.ceil(width / downsample), math.ceil(height / downsample))
    rgba = slide.read_region((x, y), level, source_size)
    try:
        image = to_rgb_on_white(rgba)
    finally:
        rgba.close()
    if image.size != target:
        resized = image.resize(target, Image.Resampling.BICUBIC)
        image.close()
        image = resized
    return image


class ROIImageReader:
    """Open each WSI once and return RGB images at main_info geometry."""

    def __init__(
        self,
        *,
        target_mpp: float,
        open_slide: Callable[[str], Any] = _open_openslide,
    ):
        if not math.isfinite(target_mpp) or target_mpp <= 0:
            raise ValueError("target_mpp must be positive and finite")
        self._target_mpp = float(target_mpp)
        self._open_slide = open_slide
        self._slides: dict[Path, Any] = {}
        self._stack = ExitStack()

    def __enter__(self) -> "ROIImageReader":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self._stack.close()
        self._slides.clear()

    def read(self, stain: Mapping[str, Any], roi: Mapping[str, Any]) -> ReadROI:
        target = _target_size(roi)
        raw_roi_path = roi["main_info"].get("roi_path")
        if raw_roi_path:
            path = resolve_run_path(raw_roi_path)
            if not path.is_file():
                raise FileNotFoundError(f"ROI image is missing: {path}")
            with Image.open(path) as source:
                if source.size != target:
                    raise ValueError(
                        f"ROI {roi['roi_id']} crop is {source.size}, expected {target}"
                    )
                image = to_rgb_on_white(source)
                image.load()
                return ReadROI(image, roi["main_info"]["mpp"])

        raw_wsi = Path(str(stain["filepath"])).expanduser()
        path = raw_wsi.resolve() if raw_wsi.is_absolute() else resolve_run_path(raw_wsi)
        if not path.is_file():
            raise FileNotFoundError(
                f"WSI is missing for stain {stain['stain_id']}: {path}"
            )
        if path not in self._slides:
            slide = self._open_slide(str(path))
            if hasattr(slide, "close"):
                self._stack.callback(slide.close)
            self._slides[path] = slide
        return ReadROI(
            read_wsi_roi(self._slides[path], roi, self._target_mpp),
            self._target_mpp,
        )
