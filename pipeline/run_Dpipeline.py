#!/usr/bin/env python3
"""Run only Person D visual-attribute extraction on ROI-image datasets.

Two source layouts are accepted:

* a metadata CaseList whose ROI pixels are at
  ``case_list[].tissue_blocks[].stains[].roi_list[].main_info.roi_path``;
* a flat golden-dataset array whose ROI pixels are at ``[].img_path``.

The public CLI always launches the pinned Person D Docker environment.  The
source documents are adapted in that container to one contract-valid
``E.ROIs`` artifact per case.  CONCH is loaded once for the whole
invocation, and one ``J_attributes.json`` is written per case.  Person D's
matching stage is deliberately not imported or executed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.imaging import to_rgb_on_white
from contracts.paths import (
    REFERENCE_ROOT,
    RUN_ROOT,
    resolve_component_config_path,
    resolve_run_path,
    sibling_logical_path,
)
from contracts.runtime import validate_artifact


DEFAULT_ARTIFACTS = RUN_ROOT / "output" / "Dpipeline"
DEFAULT_CONFIG = ROOT / "components/person_d/configs/native.extraction_eval.json"
DEFAULT_DOCKER_IMAGE = "wlw/person-d:2.4.0-lab24-production"
LOGS = RUN_ROOT / "logs"
ADAPTER_PRODUCER = "pipeline/person-d-roi-input-adapter:2.0.0"
SELECTION_REASON = "external_roi_supplied_for_visual_attribute_extraction"
INPUT_FORMAT_DYNAMIC = "dynamic_metadata"
INPUT_FORMAT_GOLDEN = "golden_dataset"
MISSING_MPP_FALLBACK = 1.0


@dataclass(frozen=True)
class PreparedCase:
    """One in-memory E artifact and its deterministic output identity."""

    case_id: str
    e_artifact: dict[str, Any]
    roi_count: int
    imputed_mpp_count: int = 0


@dataclass(frozen=True)
class PreparedInput:
    """All single-case E artifacts derived from one source JSON."""

    source_path: Path
    namespace: str
    input_format: str
    sha256: str
    cases: tuple[PreparedCase, ...]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_directory_name(value: str, *, label: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    if not safe:
        raise ValueError(f"{label} cannot be represented as a directory: {value!r}")
    return safe


def _input_namespace(path: Path) -> str:
    return _safe_directory_name(path.stem, label="Input filename")


def _load_json(path: Path) -> Any:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Input JSON does not exist: {resolved}")
    try:
        return json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Input is not valid JSON: {resolved}: {exc}") from exc


def detect_input_format(document: Any) -> str:
    """Return the supported source format, rejecting ambiguous documents."""

    if isinstance(document, Mapping):
        if isinstance(document.get("case_list"), list) and isinstance(
            document.get("DxItem_list"), list
        ):
            return INPUT_FORMAT_DYNAMIC
    elif isinstance(document, list):
        if document and all(
            isinstance(record, Mapping) and "img_path" in record
            for record in document
        ):
            return INPUT_FORMAT_GOLDEN
        if not document:
            raise ValueError("Golden-dataset input must contain at least one record")
    raise ValueError(
        "Unsupported input JSON: expected {DxItem_list, case_list} metadata "
        "or a non-empty array of records containing img_path"
    )


def _resolve_image_path(raw_path: Any, source_path: Path, *, context: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"{context} requires a non-empty image path")
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = source_path.parent / path
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{context} image does not exist: {resolved}")
    return resolved


def _image_size(path: Path, *, context: str) -> tuple[int, int]:
    from PIL import Image

    try:
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
    except Exception as exc:
        raise ValueError(f"{context} image is unreadable: {path}") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"{context} image has invalid size {width} x {height}: {path}")
    return int(width), int(height)


def _positive_mpp(value: Any, *, context: str) -> float | list[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        parsed = float(value)
        if math.isfinite(parsed) and parsed > 0:
            return parsed
    elif (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == 2
    ):
        parsed_pair = [float(value[0]), float(value[1])]
        if all(math.isfinite(part) and part > 0 for part in parsed_pair):
            return parsed_pair
    raise ValueError(f"{context} requires a positive finite MPP, got {value!r}")


def _crop_info(
    path: Path,
    width: int,
    height: int,
    mpp: float | list[float],
) -> dict[str, Any]:
    """Represent a complete input crop in its own local coordinate system."""

    return {
        "area": width * height,
        "coords_seg": None,
        "cxcywh": [width / 2.0, height / 2.0, width, height],
        "mpp": deepcopy(mpp),
        "roi_path": str(path),
        "roi_wh": [width, height],
        "xywh": [0, 0, width, height],
    }


def _selection_event() -> dict[str, Any]:
    return {
        "stage": "interest_pattern_extraction",
        "owner": "pipeline",
        "artifact_contract": "E.ROIs",
        "action": "candidate_generated",
        "status": "selected",
        "selected": True,
        "reason": SELECTION_REASON,
        "producer": ADAPTER_PRODUCER,
    }


def _source_reference(
    *,
    source_path: Path,
    source_sha256: str,
    input_format: str,
) -> dict[str, Any]:
    return {
        "source_path": str(source_path),
        "sha256": source_sha256,
        "input_format": input_format,
        "adapter": ADAPTER_PRODUCER,
        "pixel_source": (
            "main_info.roi_path"
            if input_format == INPUT_FORMAT_DYNAMIC
            else "img_path"
        ),
        "geometry_policy": "complete_crop_in_local_pixel_coordinates",
    }


def _nonempty_string(value: Any, fallback: str) -> str:
    if isinstance(value, str) and value:
        return value
    return fallback


def _optional_string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _dynamic_case(
    document: Mapping[str, Any],
    raw_case: Mapping[str, Any],
    *,
    source_path: Path,
    source_sha256: str,
) -> PreparedCase:
    case_id = raw_case.get("case_id")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("Dynamic metadata case requires a non-empty case_id")

    blocks = raw_case.get("tissue_blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError(f"Dynamic case {case_id!r} requires tissue_blocks")

    output_blocks: list[dict[str, Any]] = []
    seen_global_indices: set[int] = set()
    imputed_mpp_indices: list[int] = []
    roi_count = 0
    stain_ordinal = 0
    for block_ordinal, raw_block in enumerate(blocks):
        if not isinstance(raw_block, Mapping):
            raise ValueError(
                f"Dynamic case {case_id!r} block {block_ordinal} must be an object"
            )
        raw_stains = raw_block.get("stains")
        if not isinstance(raw_stains, list):
            raise ValueError(
                f"Dynamic case {case_id!r} block {block_ordinal} requires stains"
            )
        if not raw_stains:
            continue
        output_stains: list[dict[str, Any]] = []
        for raw_stain in raw_stains:
            if not isinstance(raw_stain, Mapping):
                raise ValueError(f"Dynamic case {case_id!r} contains a non-object stain")
            candidate_stain_id = raw_stain.get("stain_id")
            stain_ordinal += 1
            stain_id = f"stain-{stain_ordinal:06d}"
            preserved_stain_id = raw_stain.get(
                "original_stain_id", candidate_stain_id
            )

            raw_rois = raw_stain.get("roi_list")
            if not isinstance(raw_rois, list):
                raise ValueError(
                    f"Dynamic case {case_id!r} stain {stain_id!r} requires roi_list"
                )
            output_rois: list[dict[str, Any]] = []
            for local_ordinal, raw_roi in enumerate(raw_rois):
                if not isinstance(raw_roi, Mapping):
                    raise ValueError(
                        f"Dynamic case {case_id!r} stain {stain_id!r} contains "
                        "a non-object ROI"
                    )
                global_idx = raw_roi.get("global_idx")
                if (
                    not isinstance(global_idx, int)
                    or isinstance(global_idx, bool)
                    or global_idx < 0
                ):
                    raise ValueError(
                        f"Dynamic case {case_id!r} ROI {local_ordinal} has invalid "
                        f"global_idx {global_idx!r}"
                    )
                if global_idx in seen_global_indices:
                    raise ValueError(
                        f"Dynamic case {case_id!r} repeats global_idx {global_idx}"
                    )
                seen_global_indices.add(global_idx)

                main_info = raw_roi.get("main_info")
                if not isinstance(main_info, Mapping):
                    raise ValueError(
                        f"Dynamic case {case_id!r} ROI {global_idx} requires main_info"
                    )
                context = f"Dynamic case {case_id!r} ROI {global_idx}"
                image_path = _resolve_image_path(
                    main_info.get("roi_path"), source_path, context=context
                )
                width, height = _image_size(image_path, context=context)
                declared_size = main_info.get("roi_wh")
                if list(declared_size or []) != [width, height]:
                    raise ValueError(
                        f"{context} declares main_info.roi_wh={declared_size!r}, "
                        f"but the crop is {width} x {height}"
                    )
                raw_mpp = main_info.get("mpp")
                if raw_mpp is None:
                    mpp: float | list[float] = MISSING_MPP_FALLBACK
                    imputed_mpp_indices.append(global_idx)
                else:
                    mpp = _positive_mpp(raw_mpp, context=context)
                crop_info = _crop_info(image_path, width, height, mpp)
                local_idx = raw_roi.get("local_idx")
                if local_idx is None:
                    normalized_local_idx: int | None = None
                elif (
                    isinstance(local_idx, int)
                    and not isinstance(local_idx, bool)
                    and local_idx >= 0
                ):
                    normalized_local_idx = local_idx
                else:
                    raise ValueError(f"{context} has invalid local_idx {local_idx!r}")
                dx_pair = raw_roi.get("DxPair")
                if dx_pair is not None and not isinstance(dx_pair, Mapping):
                    raise ValueError(f"{context} has invalid DxPair")
                output_rois.append(
                    {
                        "roi_id": f"dynamic-{case_id}-roi-{global_idx:06d}",
                        "global_idx": global_idx,
                        "local_idx": normalized_local_idx,
                        "level0_info": deepcopy(crop_info),
                        "main_info": deepcopy(crop_info),
                        "DxPair": deepcopy(dict(dx_pair)) if dx_pair is not None else None,
                        "visualAttrs": None,
                        "visualAttrs_info": None,
                        "selection_history": [_selection_event()],
                    }
                )
                roi_count += 1

            output_stain: dict[str, Any] = {
                "stain_id": stain_id,
                "stain_type": _nonempty_string(raw_stain.get("stain_type"), "HE"),
                "filename": _nonempty_string(
                    raw_stain.get("filename"), f"{stain_id}.roi"
                ),
                "filepath": _nonempty_string(
                    raw_stain.get("filepath"),
                    str(output_rois[0]["main_info"]["roi_path"])
                    if output_rois
                    else f"unavailable://{stain_id}",
                ),
                "memo": _optional_string(raw_stain.get("memo")),
                "roi_num": len(output_rois),
                "roi_list": output_rois,
            }
            if isinstance(preserved_stain_id, str) and preserved_stain_id:
                output_stain["original_stain_id"] = preserved_stain_id
            filepath_pse_msk = raw_stain.get("filepath_pseMsk")
            if isinstance(filepath_pse_msk, str) and filepath_pse_msk:
                output_stain["filepath_pseMsk"] = filepath_pse_msk
            output_stains.append(output_stain)
        output_blocks.append(
            {
                "block_id": _optional_string(raw_block.get("block_id")),
                "stains": output_stains,
                "memo": _optional_string(raw_block.get("memo")),
            }
        )

    if not output_blocks:
        raise ValueError(
            f"Dynamic case {case_id!r} has no stains after empty blocks were ignored"
        )

    raw_source = raw_case.get("source")
    case_source = deepcopy(dict(raw_source)) if isinstance(raw_source, Mapping) else {}
    case_source["person_d_input_adapter"] = {
        "source_path": str(source_path),
        "input_format": INPUT_FORMAT_DYNAMIC,
        "source_case_id": case_id,
        "labels_supplied_to_model": False,
        "missing_mpp_fallback": MISSING_MPP_FALLBACK,
        "imputed_mpp_global_indices": imputed_mpp_indices,
    }
    output_case = {
        "sample_idx": raw_case.get("sample_idx", 0),
        "case_id": case_id,
        "hospital": _nonempty_string(raw_case.get("hospital"), "BRACS"),
        "patient_info": deepcopy(raw_case.get("patient_info", {}))
        if isinstance(raw_case.get("patient_info", {}), Mapping)
        else {},
        "date": _optional_string(raw_case.get("date")),
        "source": case_source,
        "organ": _nonempty_string(raw_case.get("organ"), "Breast"),
        "report_raw_content": _optional_string(raw_case.get("report_raw_content")),
        "tissue_blocks": output_blocks,
        "memo": _optional_string(raw_case.get("memo")),
    }
    e_artifact = {
        "contract": "E.ROIs",
        "schema_version": "2.0",
        "artifact_id": f"E-adapted-{case_id}",
        "case_id": case_id,
        "producer": ADAPTER_PRODUCER,
        "payload": {
            "data_mode": "evaluation",
            "DxItem_list": deepcopy(list(document.get("DxItem_list", []))),
            "reference_versions": {
                "source_input": {
                    **_source_reference(
                    source_path=source_path,
                    source_sha256=source_sha256,
                    input_format=INPUT_FORMAT_DYNAMIC,
                    ),
                    "missing_mpp_fallback": MISSING_MPP_FALLBACK,
                }
            },
            "case_list": [output_case],
        },
    }
    validate_artifact(e_artifact, "E.ROIs")
    return PreparedCase(
        case_id=case_id,
        e_artifact=e_artifact,
        roi_count=roi_count,
        imputed_mpp_count=len(imputed_mpp_indices),
    )


def _golden_case(
    record: Mapping[str, Any],
    *,
    source_path: Path,
    source_sha256: str,
) -> PreparedCase:
    idx = record.get("idx")
    if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
        raise ValueError(f"Golden record requires a non-negative integer idx, got {idx!r}")
    case_id = f"golden-{idx:06d}"
    context = f"Golden record idx={idx}"
    image_path = _resolve_image_path(record.get("img_path"), source_path, context=context)
    width, height = _image_size(image_path, context=context)
    raw_mpp = record.get("MPP")
    imputed = raw_mpp is None
    mpp = (
        MISSING_MPP_FALLBACK
        if imputed
        else _positive_mpp(raw_mpp, context=context)
    )
    crop_info = _crop_info(image_path, width, height, mpp)
    roi_id = f"{case_id}-roi-000000"
    img_idx = record.get("img_idx")
    case_source = {
        "person_d_input_adapter": {
            "source_path": str(source_path),
            "input_format": INPUT_FORMAT_GOLDEN,
            "record_idx": idx,
            "img_idx": img_idx,
            "img_path": str(image_path),
            "img_src": record.get("img_src"),
            "labels_supplied_to_model": False,
            "excluded_label_fields": ["attr_list", "type", "diagnosis"],
            "mpp_imputed": imputed,
            "mpp_value": deepcopy(mpp),
        }
    }
    output_case = {
        "sample_idx": idx,
        "case_id": case_id,
        "hospital": "IARC-WHO",
        "patient_info": {},
        "date": "",
        "source": case_source,
        "organ": "Breast",
        "report_raw_content": "",
        "tissue_blocks": [
            {
                "block_id": "image",
                "stains": [
                    {
                        "stain_id": "stain-000001",
                        "original_stain_id": f"{case_id}-he",
                        "stain_type": "HE",
                        "filename": image_path.name,
                        "filepath": str(image_path),
                        "memo": "",
                        "roi_num": 1,
                        "roi_list": [
                            {
                                "roi_id": roi_id,
                                "global_idx": idx,
                                "local_idx": 0,
                                "level0_info": deepcopy(crop_info),
                                "main_info": deepcopy(crop_info),
                                "DxPair": None,
                                "visualAttrs": None,
                                "visualAttrs_info": None,
                                "selection_history": [_selection_event()],
                            }
                        ],
                    }
                ],
                "memo": "",
            }
        ],
        "memo": "",
    }
    source_reference = _source_reference(
        source_path=source_path,
        source_sha256=source_sha256,
        input_format=INPUT_FORMAT_GOLDEN,
    )
    source_reference["missing_mpp_fallback"] = MISSING_MPP_FALLBACK
    e_artifact = {
        "contract": "E.ROIs",
        "schema_version": "2.0",
        "artifact_id": f"E-adapted-{case_id}",
        "case_id": case_id,
        "producer": ADAPTER_PRODUCER,
        "payload": {
            "data_mode": "evaluation",
            "DxItem_list": ["Histologic_Type"],
            "reference_versions": {"source_input": source_reference},
            "case_list": [output_case],
        },
    }
    validate_artifact(e_artifact, "E.ROIs")
    return PreparedCase(
        case_id=case_id,
        e_artifact=e_artifact,
        roi_count=1,
        imputed_mpp_count=int(imputed),
    )


def prepare_input(path: Path) -> PreparedInput:
    source_path = path.expanduser().resolve()
    document = _load_json(source_path)
    input_format = detect_input_format(document)
    source_sha256 = _sha256_file(source_path)
    if input_format == INPUT_FORMAT_DYNAMIC:
        assert isinstance(document, Mapping)
        raw_cases = document["case_list"]
        if not raw_cases:
            raise ValueError("Dynamic metadata input must contain at least one case")
        cases = tuple(
            _dynamic_case(
                document,
                raw_case,
                source_path=source_path,
                source_sha256=source_sha256,
            )
            for raw_case in raw_cases
        )
    else:
        assert isinstance(document, list)
        cases = tuple(
            _golden_case(
                record,
                source_path=source_path,
                source_sha256=source_sha256,
            )
            for record in document
        )

    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        duplicates = sorted(
            case_id for case_id in set(case_ids) if case_ids.count(case_id) > 1
        )
        raise ValueError(f"Input contains duplicate derived case_id values: {duplicates}")
    normalized_directories = [
        _safe_directory_name(case_id, label="case_id") for case_id in case_ids
    ]
    if len(normalized_directories) != len(set(normalized_directories)):
        raise ValueError("Input case IDs collide after output-directory normalization")
    return PreparedInput(
        source_path=source_path,
        namespace=_input_namespace(source_path),
        input_format=input_format,
        sha256=source_sha256,
        cases=cases,
    )


class DirectCropReader:
    """Read only the complete ROI crop named by the adapted E artifact."""

    def read(self, stain: Mapping[str, Any], roi: Mapping[str, Any]) -> Any:
        from PIL import Image

        del stain
        raw_path = roi["main_info"]["roi_path"]
        path = Path(str(raw_path)).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"ROI image is missing: {path}")
        target_size = tuple(int(value) for value in roi["main_info"]["roi_wh"])
        try:
            with Image.open(path) as source:
                if source.size != target_size:
                    raise ValueError(
                        f"ROI {roi['roi_id']} crop {path} is "
                        f"{source.size[0]} x {source.size[1]} px, but the adapted "
                        f"main_info.roi_wh is {target_size[0]} x {target_size[1]}"
                    )
                image = to_rgb_on_white(source)
                image.load()
                return image
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"ROI {roi['roi_id']} image is unreadable: {path}") from exc


def _atomic_write_json(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(document, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_name, 0o644)
        Path(temporary_name).replace(path)
    finally:
        if temporary_name is not None:
            temporary_path = Path(temporary_name)
            if temporary_path.exists():
                temporary_path.unlink()


def _write_j_artifact(path: Path, artifact: dict[str, Any]) -> None:
    validate_artifact(artifact, "J.VisualAttributes")
    _atomic_write_json(path, artifact)
    print(f"wrote J.VisualAttributes -> {path}", flush=True)


def execute_prepared_inputs(
    prepared_inputs: Iterable[PreparedInput],
    *,
    artifacts: Path,
    config: Mapping[str, Any],
    extraction_info: Mapping[str, Any],
    vocabulary: Mapping[str, Mapping[str, list[str]]],
    extractor_factory: Callable[[], Any],
    requested_case_ids: set[str] | None = None,
    force: bool = False,
    execution_environment: str = "in-process",
    environment_artifact: str | None = None,
    log_path: str | None = None,
) -> dict[str, Any]:
    """Extract selected cases, sharing exactly one lazily-created extractor."""

    from components.person_d.visual_attribute_extraction import build_native_artifact

    inputs = tuple(prepared_inputs)
    requested = set(requested_case_ids or ())
    known_case_ids = {case.case_id for item in inputs for case in item.cases}
    unknown = requested - known_case_ids
    if unknown:
        raise ValueError(f"Unknown --case-id values: {sorted(unknown)}")

    namespaces = [item.namespace for item in inputs]
    if len(namespaces) != len(set(namespaces)):
        raise ValueError(
            "Input filenames collide after output namespace normalization: "
            f"{namespaces}"
        )

    if config.get("mode") != "native":
        raise ValueError("D-only pipeline requires a Person D config with mode='native'")
    component_version = config.get("component_version")
    if not isinstance(component_version, str) or not component_version:
        raise ValueError("D-only pipeline config requires component_version")

    selected_cases = [
        (prepared, case)
        for prepared in inputs
        for case in prepared.cases
        if not requested or case.case_id in requested
    ]
    output_paths = [
        artifacts
        / prepared.namespace
        / "cases"
        / _safe_directory_name(case.case_id, label="case_id")
        / "J_attributes.json"
        for prepared, case in selected_cases
    ]
    existing = [path for path in output_paths if path.exists()]
    if existing and not force:
        preview = ", ".join(str(path) for path in existing[:3])
        suffix = " ..." if len(existing) > 3 else ""
        raise FileExistsError(
            f"Refusing to overwrite {len(existing)} existing J artifact(s): "
            f"{preview}{suffix}; pass --force to replace them"
        )

    shared_extractor: Any = None
    model_load_seconds = 0.0

    def shared_factory() -> Any:
        nonlocal shared_extractor, model_load_seconds
        if shared_extractor is None:
            started = time.perf_counter()
            shared_extractor = extractor_factory()
            model_load_seconds = time.perf_counter() - started
        return shared_extractor

    reader = DirectCropReader()
    started_at = _utc_now()
    run_started = time.perf_counter()
    completed: list[dict[str, Any]] = []
    for (prepared, case), output_path in zip(selected_cases, output_paths):
        case_started = time.perf_counter()
        artifact = build_native_artifact(
            case.e_artifact,
            config,
            extractor_factory=shared_factory,
            image_reader=reader,
            extraction_info=extraction_info,
            vocabulary=vocabulary,
        )
        _write_j_artifact(output_path, artifact)
        elapsed = time.perf_counter() - case_started
        completed.append(
            {
                "input_namespace": prepared.namespace,
                "input_format": prepared.input_format,
                "case_id": case.case_id,
                "roi_count": case.roi_count,
                "imputed_mpp_count": case.imputed_mpp_count,
                "output": output_path.relative_to(artifacts).as_posix(),
                "elapsed_seconds": round(elapsed, 6),
            }
        )
        print(
            f"completed case {case.case_id}: {case.roi_count} ROI(s), "
            f"{elapsed:.3f} s",
            flush=True,
        )

    manifest = {
        "schema_version": "1.0",
        "pipeline": "person-d-visual-attribute-extraction-only",
        "matching_filter_executed": False,
        "executor": execution_environment,
        "environment_artifact": environment_artifact,
        "log_path": log_path,
        "config_mode": config["mode"],
        "component_version": component_version,
        "started_utc": started_at,
        "completed_utc": _utc_now(),
        "wall_seconds": round(time.perf_counter() - run_started, 6),
        "model_loaded": shared_extractor is not None,
        "model_load_seconds": round(model_load_seconds, 6),
        "source_inputs": [
            {
                "namespace": item.namespace,
                "path": str(item.source_path),
                "sha256": item.sha256,
                "input_format": item.input_format,
                "case_count": len(item.cases),
                "roi_count": sum(case.roi_count for case in item.cases),
                "imputed_mpp_count": sum(
                    case.imputed_mpp_count for case in item.cases
                ),
            }
            for item in inputs
        ],
        "selection": {"case_ids": sorted(requested)},
        "completed_case_count": len(completed),
        "completed_roi_count": sum(record["roi_count"] for record in completed),
        "completed_cases": completed,
        "extraction_provenance": deepcopy(dict(extraction_info)),
    }
    _atomic_write_json(artifacts / "run_manifest.json", manifest)
    return manifest


def _declared_image_paths(source_path: Path) -> tuple[Path, ...]:
    """Resolve the ROI files needed to construct read-only Docker mounts."""

    document = _load_json(source_path)
    input_format = detect_input_format(document)
    paths: list[Path] = []
    if input_format == INPUT_FORMAT_DYNAMIC:
        assert isinstance(document, Mapping)
        for case_index, raw_case in enumerate(document["case_list"]):
            if not isinstance(raw_case, Mapping):
                raise ValueError(f"Dynamic case_list[{case_index}] must be an object")
            for block_index, raw_block in enumerate(raw_case.get("tissue_blocks", [])):
                if not isinstance(raw_block, Mapping):
                    raise ValueError(
                        f"Dynamic case_list[{case_index}] block {block_index} "
                        "must be an object"
                    )
                for stain_index, raw_stain in enumerate(raw_block.get("stains", [])):
                    if not isinstance(raw_stain, Mapping):
                        raise ValueError(
                            f"Dynamic case_list[{case_index}] stain {stain_index} "
                            "must be an object"
                        )
                    for roi_index, raw_roi in enumerate(raw_stain.get("roi_list", [])):
                        if not isinstance(raw_roi, Mapping):
                            raise ValueError(
                                f"Dynamic case_list[{case_index}] ROI {roi_index} "
                                "must be an object"
                            )
                        main_info = raw_roi.get("main_info")
                        if not isinstance(main_info, Mapping):
                            raise ValueError(
                                f"Dynamic case_list[{case_index}] ROI {roi_index} "
                                "requires main_info"
                            )
                        paths.append(
                            _resolve_image_path(
                                main_info.get("roi_path"),
                                source_path,
                                context=(
                                    f"Dynamic case_list[{case_index}] ROI {roi_index}"
                                ),
                            )
                        )
    else:
        assert isinstance(document, list)
        paths.extend(
            _resolve_image_path(
                record.get("img_path"),
                source_path,
                context=f"Golden record[{index}]",
            )
            for index, record in enumerate(document)
        )
    return tuple(paths)


def _readonly_mount_directories(input_paths: Sequence[Path]) -> tuple[Path, ...]:
    """Return the smallest safe set of same-path input/ROI directory mounts."""

    candidates: set[Path] = set()
    for raw_input in input_paths:
        source_path = raw_input.expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Input JSON does not exist: {source_path}")
        candidates.add(source_path.parent)
        candidates.update(path.parent for path in _declared_image_paths(source_path))

    broad_roots = {
        Path("/"),
        Path("/home"),
        Path("/media"),
        Path("/mnt"),
        Path.home().resolve(),
    }
    unsafe = sorted(path for path in candidates if path in broad_roots)
    if unsafe:
        raise ValueError(
            "Refusing to expose a broad host directory to Person D Docker: "
            + ", ".join(str(path) for path in unsafe)
        )

    selected: list[Path] = []
    for candidate in sorted(candidates, key=lambda path: (len(path.parts), str(path))):
        if any(candidate.is_relative_to(parent) for parent in selected):
            continue
        selected = [
            existing
            for existing in selected
            if not existing.is_relative_to(candidate)
        ]
        selected.append(candidate)
    return tuple(sorted(selected, key=str))


def _container_run_path(path: Path) -> str:
    resolved = resolve_run_path(path)
    return "/run/" + resolved.relative_to(RUN_ROOT.resolve()).as_posix()


def _container_config_path(path: Path) -> str:
    resolved = resolve_component_config_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Person D config does not exist: {resolved}")
    return "/app/" + resolved.relative_to(ROOT.resolve()).as_posix()


def build_docker_command(
    *,
    input_paths: Sequence[Path],
    artifacts: Path,
    config_path: Path,
    case_ids: Sequence[str],
    force: bool,
    log_path: Path,
) -> tuple[list[str], str]:
    """Build one hermetic Person D Docker invocation for all selected cases."""

    resolved_inputs = tuple(path.expanduser().resolve() for path in input_paths)
    image = os.environ.get("WLW_IMAGE_PERSON_D", DEFAULT_DOCKER_IMAGE)
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--shm-size",
        "8g",
        "--gpus",
        "all",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
        "-e",
        "TOKENIZERS_PARALLELISM=false",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "-e",
        "TORCHINDUCTOR_CACHE_DIR=/run/cache/person_d/torchinductor",
        "-v",
        f"{REFERENCE_ROOT.resolve()}:/reference:ro",
        "-v",
        f"{RUN_ROOT.resolve()}:/run",
    ]
    for directory in _readonly_mount_directories(resolved_inputs):
        rendered = str(directory)
        if "," in rendered:
            raise ValueError(
                "Docker bind source cannot contain a comma in this runner: "
                f"{rendered}"
            )
        command.extend(
            [
                "--mount",
                f"type=bind,source={rendered},target={rendered},readonly",
            ]
        )
    command.extend(
        [
            "--entrypoint",
            "python",
            image,
            "-m",
            "pipeline.run_Dpipeline",
            "--_docker-worker",
        ]
    )
    for input_path in resolved_inputs:
        command.extend(["--input", str(input_path)])
    command.extend(
        [
            "--artifacts",
            _container_run_path(artifacts),
            "--config",
            _container_config_path(config_path),
            "--_environment-artifact",
            image,
            "--_log-path",
            sibling_logical_path(log_path),
        ]
    )
    for case_id in case_ids:
        command.extend(["--case-id", case_id])
    if force:
        command.append("--force")
    return command, image


def _load_native_dependencies(
    config_path: Path,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    Mapping[str, Mapping[str, list[str]]],
    Callable[[], Any],
]:
    from components.person_d.visual_attribute_extraction import (
        extraction_provenance,
        load_extractor,
        load_prompt_document,
    )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Person D config must be a JSON object: {config_path}")
    if config.get("mode") != "native":
        raise ValueError("D-only pipeline requires a native Person D config")
    extraction_config = config.get("extraction")
    if not isinstance(extraction_config, Mapping):
        raise ValueError("Person D config requires an extraction object")
    device = config.get("device")
    if not isinstance(device, str) or not device:
        raise ValueError("Person D native config requires a device")
    prompt_document = load_prompt_document(extraction_config)[1]
    vocabulary = prompt_document.get("attributes")
    if not isinstance(vocabulary, Mapping):
        raise ValueError("Person D prompt asset requires an attributes vocabulary")
    provenance = extraction_provenance(extraction_config, device)
    return (
        config,
        provenance,
        vocabulary,
        lambda: load_extractor(extraction_config, device),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        type=Path,
        required=True,
        help=(
            "Dynamic metadata or flat golden-dataset JSON; repeat to process "
            "both formats while sharing one model load"
        ),
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=DEFAULT_ARTIFACTS,
        help="Output root below sibling run/ (default: run/output/Dpipeline)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Native Person D config under components/person_d/configs",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help=(
            "Run only this derived case ID; repeat as needed. Golden IDs use "
            "golden-<idx padded to six digits>."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing selected J_attributes.json files",
    )
    parser.add_argument(
        "--_docker-worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--_environment-artifact",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--_log-path",
        help=argparse.SUPPRESS,
    )
    return parser


def _run_docker_worker(args: argparse.Namespace) -> None:
    artifacts = resolve_run_path(args.artifacts)
    config_path = resolve_component_config_path(args.config)
    prepared_inputs = tuple(prepare_input(path) for path in args.input)
    config, provenance, vocabulary, extractor_factory = _load_native_dependencies(
        config_path
    )
    manifest = execute_prepared_inputs(
        prepared_inputs,
        artifacts=artifacts,
        config=config,
        extraction_info=provenance,
        vocabulary=vocabulary,
        extractor_factory=extractor_factory,
        requested_case_ids=set(args.case_ids or ()),
        force=args.force,
        execution_environment="docker",
        environment_artifact=args._environment_artifact,
        log_path=args._log_path,
    )
    print(
        f"\nD extraction pipeline complete: "
        f"{manifest['completed_case_count']} case(s), "
        f"{manifest['completed_roi_count']} ROI(s). "
        f"Manifest: {artifacts / 'run_manifest.json'}",
        flush=True,
    )


def _launch_docker(args: argparse.Namespace) -> None:
    from pipeline import run_pipeline as full_pipeline

    artifacts = resolve_run_path(args.artifacts)
    config_path = resolve_component_config_path(args.config)
    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = LOGS / f"Dpipeline-docker-{stamp}.log"
    command, image = build_docker_command(
        input_paths=args.input,
        artifacts=artifacts,
        config_path=config_path,
        case_ids=tuple(args.case_ids or ()),
        force=args.force,
        log_path=log_path,
    )
    with log_path.open("w", encoding="utf-8") as log:
        log.write(
            json.dumps(
                {
                    "started_utc": _utc_now(),
                    "pipeline": "person-d-visual-attribute-extraction-only",
                    "executor": "docker",
                    "image": image,
                    "inputs": [str(path.expanduser().resolve()) for path in args.input],
                    "artifacts": str(artifacts),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        log.flush()
        full_pipeline._run_logged(command, log)


def main() -> None:
    args = _parser().parse_args()
    if args._docker_worker:
        _run_docker_worker(args)
        return
    _launch_docker(args)


if __name__ == "__main__":
    main()
