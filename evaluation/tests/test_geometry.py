from __future__ import annotations

import math

import pytest
from shapely.geometry import box

from evaluation.common.geometry import coverage, geometry_from_level0, overlap_metrics, union_geometries


def test_overlap_identities_and_containment() -> None:
    reference = box(0, 0, 10, 10)
    same = overlap_metrics(reference, reference)
    assert same["iou"] == same["iogt"] == same["iop"] == 1.0

    prediction_inside = overlap_metrics(box(0, 0, 5, 5), reference)
    assert prediction_inside["iogt"] == 0.25
    assert prediction_inside["iop"] == 1.0

    gt_inside = overlap_metrics(box(-5, -5, 15, 15), reference)
    assert gt_inside["iogt"] == 1.0
    assert gt_inside["iop"] == 0.25
    assert overlap_metrics(box(20, 20, 30, 30), reference)["iou"] == 0.0


def test_union_prevents_double_counting() -> None:
    reference = box(0, 0, 10, 10)
    merged = union_geometries([box(0, 0, 7, 10), box(3, 0, 10, 10)])
    assert merged is not None
    assert coverage(merged, reference) == 1.0
    assert merged.area == 100.0


def test_polygon_preferred_and_xywh_fallback() -> None:
    polygon = geometry_from_level0({"coords_seg": [[0, 0], [10, 0], [10, 10], [0, 10]], "xywh": [0, 0, 3, 3]})
    assert polygon.source == "coords_seg"
    assert polygon.geometry is not None and polygon.geometry.area == 100
    fallback = geometry_from_level0({"coords_seg": None, "xywh": [2, 3, 4, 5]})
    assert fallback.source == "fallback_xywh"
    assert fallback.geometry is not None and fallback.geometry.area == 20


def test_invalid_polygon_repair_and_zero_area_rejection() -> None:
    bow_tie = geometry_from_level0({"coords_seg": [[0, 0], [10, 10], [0, 10], [10, 0]], "xywh": None})
    assert bow_tie.geometry is not None
    assert bow_tie.repaired
    zero = geometry_from_level0({"coords_seg": [[0, 0], [1, 1], [2, 2]], "xywh": None})
    assert zero.geometry is None


def test_nonfinite_geometry_is_rejected() -> None:
    result = geometry_from_level0({"coords_seg": [[0, 0], [math.nan, 1], [2, 2]], "xywh": None})
    assert result.geometry is None
    assert result.error

