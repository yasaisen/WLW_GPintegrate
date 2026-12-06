from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from shapely import make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


@dataclass(frozen=True)
class GeometryResult:
    geometry: BaseGeometry | None
    source: str | None
    repaired: bool = False
    error: str | None = None


def _finite_points(points: Sequence[Sequence[Any]]) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    for point in points:
        if not isinstance(point, Sequence) or isinstance(point, (str, bytes)) or len(point) < 2:
            raise ValueError("polygon point is not a coordinate pair")
        x, y = float(point[0]), float(point[1])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("polygon contains a non-finite coordinate")
        result.append((x, y))
    return result


def _polygon_from_coords(raw: Any) -> Polygon | MultiPolygon | None:
    if not isinstance(raw, list) or not raw:
        return None
    if isinstance(raw[0], (list, tuple)) and len(raw[0]) >= 2 and isinstance(raw[0][0], (int, float)):
        points = _finite_points(raw)
        return Polygon(points) if len(points) >= 3 else None
    polygons: list[Polygon] = []
    for part in raw:
        if isinstance(part, list) and part:
            points_raw = part[0] if isinstance(part[0], list) and part[0] and isinstance(part[0][0], (list, tuple)) else part
            points = _finite_points(points_raw)
            if len(points) >= 3:
                polygons.append(Polygon(points))
    if not polygons:
        return None
    merged = unary_union(polygons)
    return merged if isinstance(merged, (Polygon, MultiPolygon)) else None


def _usable_geometry(geometry: BaseGeometry, source: str) -> GeometryResult:
    if geometry.is_empty or not math.isfinite(geometry.area):
        return GeometryResult(None, source, error="zero_or_nonfinite_area")
    if geometry.is_valid and geometry.area > 0:
        return GeometryResult(geometry, source)
    repaired = make_valid(geometry)
    if isinstance(repaired, GeometryCollection):
        repaired = unary_union([part for part in repaired.geoms if isinstance(part, (Polygon, MultiPolygon))])
    if repaired.is_empty or not math.isfinite(repaired.area) or repaired.area <= 0 or not repaired.is_valid:
        return GeometryResult(None, source, repaired=True, error="invalid_polygon_unrepairable")
    return GeometryResult(repaired, source, repaired=True, error="invalid_polygon_repaired")


def geometry_from_level0(level0_info: Mapping[str, Any]) -> GeometryResult:
    try:
        polygon = _polygon_from_coords(level0_info.get("coords_seg"))
        if polygon is not None:
            return _usable_geometry(polygon, "coords_seg")
    except (TypeError, ValueError) as exc:
        polygon_error = str(exc)
    else:
        polygon_error = None
    xywh = level0_info.get("xywh")
    if isinstance(xywh, Sequence) and not isinstance(xywh, (str, bytes)) and len(xywh) == 4:
        try:
            x, y, width, height = (float(value) for value in xywh)
            if all(math.isfinite(value) for value in (x, y, width, height)) and width > 0 and height > 0:
                result = _usable_geometry(box(x, y, x + width, y + height), "fallback_xywh")
                if polygon_error and result.error is None:
                    return GeometryResult(result.geometry, result.source, result.repaired, f"coords_seg_error:{polygon_error}")
                return result
        except (TypeError, ValueError):
            pass
    return GeometryResult(None, None, error=polygon_error or "missing_valid_level0_geometry")


def geometry_from_roi(roi: Mapping[str, Any]) -> GeometryResult:
    return geometry_from_level0(roi.get("level0_info", {}))


def union_geometries(geometries: Iterable[BaseGeometry]) -> BaseGeometry | None:
    valid = [geometry for geometry in geometries if geometry is not None and not geometry.is_empty]
    if not valid:
        return None
    merged = unary_union(valid)
    return merged if not merged.is_empty else None


def overlap_metrics(prediction: BaseGeometry, reference: BaseGeometry) -> dict[str, float]:
    intersection = prediction.intersection(reference).area
    union = prediction.union(reference).area
    return {
        "intersection_area": float(intersection),
        "iou": float(intersection / union) if union else 0.0,
        "iogt": float(intersection / reference.area) if reference.area else 0.0,
        "iop": float(intersection / prediction.area) if prediction.area else 0.0,
    }


def coverage(prediction_union: BaseGeometry | None, reference: BaseGeometry) -> float:
    if prediction_union is None or reference.area <= 0:
        return 0.0
    return float(prediction_union.intersection(reference).area / reference.area)


def best_overlap(predictions: Iterable[BaseGeometry], reference: BaseGeometry) -> dict[str, float]:
    best = {"iogt": 0.0, "iou": 0.0, "iop": 0.0}
    for prediction in predictions:
        current = overlap_metrics(prediction, reference)
        for name in best:
            best[name] = max(best[name], current[name])
    return best

