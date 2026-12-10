"""Shared image helpers for components that read WSI regions or ROI crops."""

from __future__ import annotations

from PIL import Image


def to_rgb_on_white(image: Image.Image) -> Image.Image:
    """Return an RGB copy with any transparency composited onto white.

    OpenSlide ``read_region`` returns RGBA whose non-scanned / out-of-slide pixels are
    transparent (0,0,0,0).  ``Image.convert("RGB")`` drops alpha and turns them black;
    tissue analysis expects slide background (white) instead, as Person C already does.
    Images without an alpha channel are converted unchanged.
    """

    if image.mode == "P" and "transparency" in image.info:
        image = image.convert("RGBA")
    if image.mode in {"RGBA", "LA", "RGBa", "La", "PA"}:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        return background.convert("RGB")
    return image.convert("RGB")
