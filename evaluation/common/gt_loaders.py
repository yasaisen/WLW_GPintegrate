from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .constants import class_abbreviation
from .io_utils import load_json


@dataclass(frozen=True)
class ReferenceROI:
    case_id: str
    wsi_key: str
    stain_id: str
    roi_id: str
    global_idx: int | str
    roi_class: str
    level0_info: Mapping[str, Any]
    visual_attrs: Mapping[str, Any]


@dataclass
class BracsCase:
    case_id: str
    case_class: str
    rois: list[ReferenceROI]
    source: Mapping[str, Any]

    @property
    def target_rois(self) -> list[ReferenceROI]:
        return [roi for roi in self.rois if roi.roi_class == self.case_class]

    @property
    def other_rois(self) -> list[ReferenceROI]:
        return [roi for roi in self.rois if roi.roi_class != self.case_class]


def _wsi_key(stain: Mapping[str, Any]) -> str:
    filename = stain.get("filename") or Path(str(stain.get("filepath") or "")).name
    return Path(str(filename)).name.casefold()


def load_bracs(path: str | Path) -> dict[str, BracsCase]:
    document = load_json(path)
    result: dict[str, BracsCase] = {}
    for case in document["case_list"]:
        case_id = str(case["case_id"])
        pair = case.get("structured_report", {}).get("DxItems", {}).get("Histologic_Type", {})
        case_class = class_abbreviation(pair.get("DxResultCls") if isinstance(pair, Mapping) else pair)
        rois: list[ReferenceROI] = []
        for block in case.get("tissue_blocks", []):
            for stain in block.get("stains", []):
                wsi_key = _wsi_key(stain)
                for roi in stain.get("roi_list", []):
                    global_idx = roi.get("global_idx")
                    rois.append(
                        ReferenceROI(
                            case_id=case_id,
                            wsi_key=wsi_key,
                            stain_id=str(stain.get("stain_id") or ""),
                            roi_id=f"{case_id}:{wsi_key}:{global_idx}",
                            global_idx=global_idx,
                            roi_class=class_abbreviation(roi.get("DxPair", {}).get("Histologic_Type")),
                            level0_info=roi.get("level0_info", {}),
                            visual_attrs=roi.get("visualAttrs", {}),
                        )
                    )
        if case_id in result:
            raise ValueError(f"Duplicate BRACS case_id: {case_id}")
        result[case_id] = BracsCase(case_id, case_class, rois, case)
    return result


def load_golden(path: str | Path) -> list[dict[str, Any]]:
    document = load_json(path)
    if not isinstance(document, list):
        raise ValueError("Golden reference must be a JSON array")
    return [dict(item) for item in document]


def load_report_reference(path: str | Path) -> list[dict[str, Any]]:
    document = load_json(path)
    if not isinstance(document, list):
        raise ValueError("Report reference must be a JSON array")
    return [dict(item) for item in document]


def load_criteria_reference(path: str | Path) -> dict[str, dict[str, Any]]:
    document = load_json(path)
    if not isinstance(document, list):
        raise ValueError("Criteria reference must be a JSON array")
    result = {class_abbreviation(item.get("DxResult")): dict(item) for item in document}
    return result


def flatten_visual_attrs(document: Mapping[str, Any]) -> dict[tuple[str, str], list[str]]:
    result: dict[tuple[str, str], list[str]] = {}
    for category, attributes in document.items():
        if not isinstance(attributes, Mapping):
            continue
        for attribute, raw_labels in attributes.items():
            if isinstance(raw_labels, list):
                labels = [str(label) for label in raw_labels]
            elif raw_labels is None:
                labels = []
            else:
                labels = [str(raw_labels)]
            result[(str(category), str(attribute))] = labels
    return result


def load_retrieval_judgments(path: str | Path) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    document = load_json(path)
    judgments = document.get("judgments", document if isinstance(document, list) else [])
    by_primary: dict[tuple[str, str], dict[str, Any]] = {}
    by_fallback: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in judgments:
        item = dict(raw)
        query = str(item["query_key"])
        primary = str(item.get("document_sha256") or "")
        fallback = str(item.get("content_only_sha256") or "")
        if primary:
            key = (query, primary)
            if key in by_primary and by_primary[key].get("grade") != item.get("grade"):
                raise ValueError(f"Conflicting primary judgments for {key}")
            by_primary[key] = item
        if fallback:
            key = (query, fallback)
            if key in by_fallback and by_fallback[key].get("grade") != item.get("grade"):
                raise ValueError(f"Conflicting fallback judgments for {key}")
            by_fallback[key] = item
    return {**{("primary:" + q, h): v for (q, h), v in by_primary.items()}, **{("fallback:" + q, h): v for (q, h), v in by_fallback.items()}}, dict(document)

