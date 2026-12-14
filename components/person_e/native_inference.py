"""Self-contained, inference-only CLEE runtime for the WLW Person E component."""

from __future__ import annotations

from contextlib import ExitStack, nullcontext
from copy import copy, deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from PIL import Image
import torch
import torch.nn.functional as F

from components.person_e.embedding_catalog import (
    load_embedding_bank as load_catalog_embedding_bank,
)
from components.person_e.dynamic_embedding import (
    DYNAMIC_EMBEDDING_VERSION,
    dynamic_embedding_options,
    generate_missing_embeddings,
)
from components.person_e.model.contracts import Case, ROI
from components.person_e.selection import (
    ALGORITHM,
    ALGORITHM_VERSION,
    SELECTION_SCOPE,
    select_layer,
)
from contracts.imaging import to_rgb_on_white
from contracts.paths import (
    resolve_person_reference_path,
    resolve_run_path,
    sibling_logical_path,
)


FINAL_RESULT_KEY = "finalResult"


@dataclass(frozen=True)
class NativeArtifacts:
    checkpoint_dir: Path
    config_path: Path
    model_checkpoint_path: Path
    checkpoint_epoch: int


@dataclass(frozen=True)
class _InputRecord:
    roi_id: str
    roi: ROI


@dataclass(frozen=True)
class NativeInferenceResult:
    predictions_by_roi_id: dict[str, dict[str, Any]]
    selection_by_roi_id: dict[str, dict[str, Any]]
    selection_summary: dict[str, Any]
    execution_metadata: dict[str, Any]


def _json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return value


def _path(raw: Any, name: str) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"Native CLEE requires a nonempty {name}")
    return resolve_person_reference_path("person_e", raw)


def resolve_native_artifacts(config: Mapping[str, Any]) -> NativeArtifacts:
    checkpoint_dir = _path(config.get("checkpoint_dir"), "checkpoint_dir")
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"CLEE checkpoint directory is missing: {checkpoint_dir}")

    config_path = checkpoint_dir / "config.json"
    manifest_path = checkpoint_dir / "[checkpoint]best_model.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"CLEE checkpoint config is missing: {config_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"CLEE checkpoint manifest is missing: {manifest_path}")

    manifest = _json_object(manifest_path)
    metadata = manifest.get("checkpoint_metadata")
    if not isinstance(metadata, Mapping) or metadata.get("epoch_idx") is None:
        raise ValueError(f"checkpoint_metadata.epoch_idx is missing in {manifest_path}")
    epoch = int(metadata["epoch_idx"])
    model_filename = manifest.get("model_filename")
    if not isinstance(model_filename, str) or not model_filename:
        raise ValueError(f"model_filename is missing in {manifest_path}")
    model_checkpoint_path = checkpoint_dir / model_filename
    if not model_checkpoint_path.is_file():
        raise FileNotFoundError(f"CLEE prefix checkpoint is missing: {model_checkpoint_path}")

    return NativeArtifacts(
        checkpoint_dir=checkpoint_dir,
        config_path=config_path,
        model_checkpoint_path=model_checkpoint_path,
        checkpoint_epoch=epoch,
    )


def _native_options(config: Mapping[str, Any]) -> Mapping[str, Any]:
    backend = config.get("backend")
    if not isinstance(backend, Mapping):
        raise ValueError("CLEE config requires a backend object")
    options = backend.get("model")
    if not isinstance(options, Mapping):
        raise ValueError("backend.mode='native' requires backend.model")
    return options


def _embedding_path(
    checkpoint_config: Mapping[str, Any], options: Mapping[str, Any], weight_path: Path
) -> Path:
    explicit = options.get("embedding_path")
    if explicit:
        result = _path(explicit, "backend.model.embedding_path")
    else:
        checkpoint_value = checkpoint_config.get("embedding_path")
        if not isinstance(checkpoint_value, str) or not checkpoint_value:
            raise ValueError("Checkpoint config has no embedding_path")
        result = weight_path / Path(checkpoint_value).name
    if not result.is_dir():
        raise FileNotFoundError(
            f"CLEE embedding catalog directory is missing: {result}"
        )
    return result


def _validate_checkpoint_metadata(checkpoint_config: Mapping[str, Any]) -> None:
    if checkpoint_config.get("model_variant", "CLEE") != "CLEE":
        raise ValueError("Native inference requires checkpoint model_variant='CLEE'")


def _dtype(name: Any) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported backend.model.dtype: {name!r}")
    return mapping[str(name)]


def _build_model_config(
    checkpoint_config: Mapping[str, Any],
    options: Mapping[str, Any],
    weight_path: Path,
    embedding_path: Path,
) -> SimpleNamespace:
    values = dict(checkpoint_config)
    if values.get("model_name") != "medgemma-1.5-4b-it":
        raise ValueError(
            "The bundled inference-only modelBuilder supports checkpoint "
            "model_name='medgemma-1.5-4b-it'"
        )
    values.update(
        {
            "weight_path": str(weight_path),
            "embedding_path": str(embedding_path),
            "device": str(options.get("device", "cuda")),
            "torch_dtype": _dtype(options.get("dtype", "bfloat16")),
            "attn_implementation": str(options.get("attn_implementation", "sdpa")),
            "pp_num_gpus": options.get("pp_num_gpus"),
            "pp_vision_split_index": options.get("pp_vision_split_index"),
            "deep_prefix_debug_log": bool(options.get("deep_prefix_debug_log", False)),
            "deep_prefix_debug_log_freq": int(
                options.get("deep_prefix_debug_log_freq", 50)
            ),
        }
    )
    required = (
        "DxItem_list",
        "active_DxItem_list",
        "active_DxResult_dict",
        "prefix_len",
        "sep_str",
        "boc_str",
        "input_img",
        "input_attr",
        "input_loc",
        "level_key",
        "embedding_key",
    )
    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError(f"CLEE checkpoint config is missing: {', '.join(missing)}")
    if values["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Native CLEE requested CUDA, but PyTorch cannot access a CUDA device")
    return SimpleNamespace(**values)


def _mpp_pair(value: Any, name: str) -> tuple[float, float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        pair = (float(value), float(value))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        pair = (float(value[0]), float(value[1]))
    else:
        raise ValueError(f"Invalid {name}: {value!r}")
    if any(not math.isfinite(part) or part <= 0 for part in pair):
        raise ValueError(f"{name} must contain positive finite values: {value!r}")
    return pair


def _resolve_data_path(
    raw: Any,
    image_root: Path | None,
    name: str,
    *,
    allow_external_absolute: bool = False,
) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"Missing {name}")
    path = Path(raw).expanduser()
    if path.is_absolute() and allow_external_absolute:
        return path.resolve()
    if not path.is_absolute():
        if image_root is None:
            raise ValueError(f"Relative {name} requires image_root: {raw}")
        path = image_root / path
    return resolve_run_path(path)


def _read_wsi_roi(slide: Any, roi: Mapping[str, Any]) -> Image.Image:
    level0 = roi["level0_info"]
    x, y, width, height = (int(value) for value in level0["xywh"])
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError(f"ROI {roi['roi_id']} has invalid level0_info.xywh")
    if x + width > slide.dimensions[0] or y + height > slide.dimensions[1]:
        raise ValueError(f"ROI {roi['roi_id']} exceeds the WSI dimensions")

    level0_mpp = _mpp_pair(level0["mpp"], "level0_info.mpp")
    target_pair = _mpp_pair(roi["main_info"]["mpp"], "main_info.mpp")
    target_mpp = sum(target_pair) / 2.0
    desired = min(target_mpp / level0_mpp[0], target_mpp / level0_mpp[1])
    level = slide.get_best_level_for_downsample(max(1.0, desired))
    downsample = float(slide.level_downsamples[level])
    source_size = (math.ceil(width / downsample), math.ceil(height / downsample))
    rgba = slide.read_region((x, y), level, source_size)
    try:
        image = to_rgb_on_white(rgba)
    finally:
        rgba.close()
    target_size = (
        max(1, round(width * level0_mpp[0] / target_mpp)),
        max(1, round(height * level0_mpp[1] / target_mpp)),
    )
    if image.size != target_size:
        resized = image.resize(target_size, Image.Resampling.BICUBIC)
        image.close()
        image = resized
    return image


def _roi_image(
    stack: ExitStack,
    slides: dict[Path, Any],
    stain: Mapping[str, Any],
    roi: Mapping[str, Any],
    image_root: Path | None,
) -> Image.Image:
    roi_path = roi["main_info"].get("roi_path")
    if roi_path:
        path = _resolve_data_path(roi_path, image_root, "main_info.roi_path")
        if not path.is_file():
            raise FileNotFoundError(f"ROI image is missing: {path}")
        with Image.open(path) as source:
            return to_rgb_on_white(source)

    wsi_path = _resolve_data_path(
        stain.get("filepath"),
        image_root,
        "stain.filepath",
        allow_external_absolute=True,
    )
    if not wsi_path.is_file():
        raise FileNotFoundError(
            f"WSI is missing for stain {stain.get('stain_id')}: {wsi_path}"
        )
    if wsi_path not in slides:
        import openslide

        slides[wsi_path] = stack.enter_context(openslide.OpenSlide(str(wsi_path)))
    return _read_wsi_roi(slides[wsi_path], roi)


def _case_records(
    payload: Mapping[str, Any],
    DxItem: str,
    case_label: str,
    cfg: SimpleNamespace,
    embedding_bank: Mapping[str, Mapping[str, torch.Tensor]],
    image_root: Path | None,
) -> tuple[Case, list[_InputRecord], ExitStack]:
    cases = payload.get("case_list")
    if not isinstance(cases, list) or len(cases) != 1:
        raise ValueError("Native CLEE expects exactly one case")
    case_data = cases[0]
    stack = ExitStack()
    slides: dict[Path, Any] = {}
    records: list[_InputRecord] = []
    try:
        for block in case_data["tissue_blocks"]:
            for stain in block["stains"]:
                for raw_roi in stain["roi_list"]:
                    image = (
                        _roi_image(stack, slides, stain, raw_roi, image_root)
                        if bool(cfg.input_img)
                        else None
                    )
                    if image is not None:
                        stack.callback(image.close)
                    mpp = (
                        sum(_mpp_pair(raw_roi[cfg.level_key]["mpp"], "ROI mpp")) / 2.0
                        if bool(cfg.input_loc)
                        else None
                    )
                    cxcywh = (
                        tuple(float(value) for value in raw_roi[cfg.level_key]["cxcywh"])
                        if bool(cfg.input_loc)
                        else None
                    )
                    visual_attrs = raw_roi.get("visualAttrs") if bool(cfg.input_attr) else None
                    roi = ROI(
                        global_idx=int(raw_roi["global_idx"]),
                        image=image,
                        mpp=mpp,
                        cxcywh=cxcywh,
                        visualAttrs=visual_attrs,
                        roi_wh=tuple(int(value) for value in raw_roi[cfg.level_key]["roi_wh"]),
                        DxItem=DxItem,
                        DxResult=case_label,
                        DxResult_embeddings=embedding_bank[DxItem][case_label],
                    )
                    records.append(_InputRecord(roi_id=str(raw_roi["roi_id"]), roi=roi))

        if len({record.roi_id for record in records}) != len(records):
            raise ValueError("Native CLEE input contains duplicate roi_id values")
        if len({record.roi.global_idx for record in records}) != len(records):
            raise ValueError("Native CLEE input contains duplicate ROI global_idx values")

        if len(records) > 1:
            seed_value = (
                f"{int(getattr(cfg, 'roi_shuffle_seed', 42))}:"
                f"inference:{case_data['sample_idx']}"
            ).encode("utf-8")
            seed = int.from_bytes(sha256(seed_value).digest()[:8], byteorder="big")
            shuffled = list(records)
            random.Random(seed).shuffle(shuffled)
            if all(left is right for left, right in zip(shuffled, records)):
                shuffled = shuffled[1:] + shuffled[:1]
            records = shuffled

        patient = case_data.get("patient_info", {})
        case = Case(
            global_idx=case_data["sample_idx"],
            case_id=case_data["case_id"],
            pid=patient.get("pid"),
            roi_ExistCounts=case_data.get("roi_ExistCounts"),
            rois=[record.roi for record in records],
            DxPair_dict={
                DxItem: {
                    "DxResult": case_label,
                    "DxResult_embeddings": embedding_bank[DxItem][case_label],
                }
            },
        )
        return case, records, stack
    except Exception:
        stack.close()
        raise


def _vector(value: torch.Tensor) -> torch.Tensor:
    result = value.detach().to(device="cpu", dtype=torch.float32)
    if result.ndim == 1:
        return result
    if result.ndim == 2:
        return result.mean(dim=0)
    if result.ndim > 2:
        return result.reshape(-1)
    raise ValueError(f"Unsupported embedding shape: {tuple(result.shape)}")


def _cosine_score(predicted: torch.Tensor, anchor: torch.Tensor) -> float:
    predicted_vector = _vector(predicted)
    anchor_vector = _vector(anchor)
    if anchor_vector.shape != predicted_vector.shape:
        raise ValueError(
            "Embedding shape mismatch: "
            f"{tuple(predicted_vector.shape)} != {tuple(anchor_vector.shape)}"
        )
    return float(
        F.cosine_similarity(predicted_vector, anchor_vector, dim=0).item()
    )


def _chunk_case(source: Case, records: Sequence[_InputRecord]) -> Case:
    result = copy(source)
    result.rois = [record.roi for record in records]
    return result


def run_native_inference(
    *,
    input_payload: dict[str, Any],
    DxItem: str,
    case_label: str,
    support: Any,
    config: Mapping[str, Any],
) -> NativeInferenceResult:
    """Load the real checkpoint and return layered pseudo labels by stable ROI ID."""

    artifacts = resolve_native_artifacts(config)
    options = _native_options(config)
    checkpoint_config = _json_object(artifacts.config_path)
    weight_path = _path(options.get("weight_path"), "backend.model.weight_path")
    embedding_path = _embedding_path(checkpoint_config, options, weight_path)
    _validate_checkpoint_metadata(checkpoint_config)
    cfg = _build_model_config(checkpoint_config, options, weight_path, embedding_path)

    if DxItem not in support.effective_DxItem_list:
        raise ValueError(f"Native CLEE received unsupported DxItem: {DxItem}")
    dynamic = dynamic_embedding_options(config)
    labels = support.active_DxResult_dict[DxItem]
    checkpoint_seen = case_label in labels
    if not checkpoint_seen and dynamic is None:
        raise ValueError(f"Native CLEE received unsupported {DxItem} result: {case_label}")
    overlay_dir = dynamic["overlay_dir"] if dynamic is not None else None
    embeddings = load_catalog_embedding_bank(
        embedding_path, cfg.embedding_key, cfg.model_name, overlay_dir
    )
    generated_pairs: list[list[str]] = []
    if case_label not in embeddings.get(DxItem, {}):
        if dynamic is None:
            raise ValueError(
                f"CLEE embeddings are missing {DxItem}/{case_label}"
            )
        # Generate before the CLEE model is built so the two MedGemma copies
        # never occupy GPU memory at the same time.
        generate_missing_embeddings(
            pairs=[(DxItem, case_label)],
            base_dir=embedding_path,
            overlay_dir=overlay_dir,
            model_name=cfg.model_name,
            model_path=weight_path / cfg.model_name,
            device=cfg.device,
            dtype=_dtype(options.get("dtype", "bfloat16")),
            batch_size=dynamic["batch_size"],
            max_length=dynamic["max_length"],
        )
        generated_pairs.append([DxItem, case_label])
        embeddings = load_catalog_embedding_bank(
            embedding_path, cfg.embedding_key, cfg.model_name, overlay_dir
        )
        if case_label not in embeddings.get(DxItem, {}):
            raise RuntimeError(
                "Dynamic embedding remains unavailable after extraction: "
                f"{DxItem}/{case_label}"
            )
    dynamic_metadata = {
        "enabled": dynamic is not None,
        "version": DYNAMIC_EMBEDDING_VERSION if dynamic is not None else None,
        "overlay_dir": (
            sibling_logical_path(overlay_dir) if overlay_dir is not None else None
        ),
        "DxItem": DxItem,
        "DxResult": case_label,
        "checkpoint_seen_DxResult": checkpoint_seen,
        "generated_pairs": generated_pairs,
    }

    image_root_raw = config.get("image_root")
    image_root = resolve_run_path(image_root_raw) if image_root_raw else None
    source_case, records, resources = _case_records(
        input_payload, DxItem, case_label, cfg, embeddings, image_root
    )
    try:
        from components.person_e.model.modeling_CLEE import CaseLevelEvidenceEvaluator

        model = CaseLevelEvidenceEvaluator.from_config(cfg)
        parallelism_metadata = dict(
            getattr(model.vlm_model, "_wlw_parallelism_metadata", {})
        )
        attention_metadata = dict(
            getattr(model.vlm_model, "_wlw_attention_metadata", {})
        )
        model.load_shared_prefix(
            str(artifacts.model_checkpoint_path), strict=True, map_location=cfg.device
        )
        model.eval()

        maximum = int(config["max_roi_dxitem_inputs_per_forward"])
        if maximum <= 0:
            raise ValueError("max_roi_dxitem_inputs_per_forward must be positive")
        traces: dict[str, dict[str, Any]] = {record.roi_id: {} for record in records}
        selection_by_roi_id: dict[str, dict[str, Any]] = {}
        pending = list(records)
        layers: list[dict[str, Any]] = []
        layer_idx = 0
        termination_reason = "no_rois"
        device_type = torch.device(cfg.device).type
        use_autocast = bool(getattr(cfg, "amp", True)) and device_type == "cuda"
        autocast = (
            torch.autocast(
                device_type="cuda",
                dtype=_dtype(options.get("dtype", "bfloat16")),
            )
            if use_autocast
            else nullcontext()
        )
        from components.person_e.adapter import (
            build_evidence_prediction,
            build_selection_detail,
        )

        with torch.inference_mode(), autocast:
            while pending:
                chunks = [
                    pending[start : start + maximum]
                    for start in range(0, len(pending), maximum)
                ]
                layer_records: list[dict[str, Any]] = []
                for chunk_idx, chunk in enumerate(chunks):
                    outputs = model(case=_chunk_case(source_case, chunk))
                    positions = outputs["prefix_positions"]
                    if len(positions) != len(chunk):
                        raise RuntimeError("CLEE prefix/ROI count mismatch")
                    for record, position in zip(chunk, positions):
                        predicted = outputs["last_hidden"][
                            0, position : position + int(model.prefix_len), :
                        ]
                        layer_records.append(
                            {
                                "input_record": record,
                                "stable_key": record.roi.global_idx,
                                "score": _cosine_score(
                                    predicted,
                                    embeddings[DxItem][case_label],
                                ),
                                "chunk_idx": chunk_idx,
                            }
                        )
                    del outputs

                result = select_layer(layer_records)
                selected: list[_InputRecord] = []
                for layer_record, annotation in zip(
                    layer_records, result.annotations
                ):
                    record = layer_record["input_record"]
                    prediction = build_evidence_prediction(
                        score=layer_record["score"],
                        chunk_idx=layer_record["chunk_idx"],
                        layer_idx=layer_idx,
                        annotation=annotation,
                    )
                    traces[record.roi_id][str(layer_idx)] = {
                        DxItem: prediction
                    }
                    traces[record.roi_id][FINAL_RESULT_KEY] = {
                        DxItem: deepcopy(prediction)
                    }
                    selection_by_roi_id[record.roi_id] = build_selection_detail(
                        DxItem=DxItem,
                        global_idx=record.roi.global_idx,
                        score=layer_record["score"],
                        layer_idx=layer_idx,
                        annotation=annotation,
                    )
                    if annotation["assigned_as_ref"]:
                        selected.append(record)

                layer_summary = {
                    **result.summary,
                    "layer_idx": int(layer_idx),
                    "input_count": len(pending),
                    "forward_count": len(chunks),
                }
                layers.append(layer_summary)
                if len(chunks) == 1:
                    termination_reason = "single_chunk_completed"
                elif not selected:
                    termination_reason = "no_selected_references"
                elif len(selected) == len(pending):
                    termination_reason = "no_reduction"
                else:
                    pending = selected
                    layer_idx += 1
                    continue
                layer_summary["termination_reason"] = termination_reason
                break

        selection_summary = {
            "algorithm": ALGORITHM,
            "algorithm_version": ALGORITHM_VERSION,
            "scope": SELECTION_SCOPE,
            "DxItem": DxItem,
            "initial_input_count": len(records),
            "layer_count": len(layers),
            "termination_reason": termination_reason,
            "layers": layers,
        }
        return NativeInferenceResult(
            predictions_by_roi_id=traces,
            selection_by_roi_id=selection_by_roi_id,
            selection_summary=selection_summary,
            execution_metadata={
                "model_parallelism": parallelism_metadata,
                "attention_backend": attention_metadata,
                "dynamic_embedding": dynamic_metadata,
            },
        )
    finally:
        resources.close()
