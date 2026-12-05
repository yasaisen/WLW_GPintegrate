"""Thin WLW adapter primitives for a replaceable inference-only CLEE backend."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

from components.person_e.selection import (
    ALGORITHM,
    ALGORITHM_VERSION,
    SELECTION_SCOPE,
    SELECTION_SOURCE,
    select_layer,
)
from contracts.metadata import iter_rois
from contracts.histologic_type import require_canonical_histologic_type
from contracts.paths import (
    PROJECT_ROOT,
    RUN_ROOT,
    resolve_person_reference_path,
    resolve_run_path,
)


FINAL_RESULT_KEY = "finalResult"
_FORBIDDEN_SELECTION_CONFIG_KEYS = {
    "fallback_enable",
    "fallback_top_k",
    "selection_max_k",
    "threshold_bundle_path",
    "threshold_policy",
}


@dataclass(frozen=True)
class CheckpointSupport:
    config_path: Path
    model_checkpoint_path: Path | None
    active_DxItem_list: tuple[str, ...]
    active_DxResult_dict: dict[str, tuple[str, ...]]
    effective_DxItem_list: tuple[str, ...]
    checkpoint_epoch: int | None

    def supports(self, DxItem: str, DxResult: str | None = None) -> bool:
        if DxItem not in self.effective_DxItem_list:
            return False
        if DxResult is None:
            return True
        return DxResult in self.active_DxResult_dict.get(DxItem, ())


@dataclass(frozen=True)
class BackendResult:
    predictions_by_roi_id: dict[str, dict[str, Any]]
    execution_status: str
    selection_by_roi_id: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )
    selection_summary: dict[str, Any] = field(default_factory=dict)
    execution_metadata: dict[str, Any] = field(default_factory=dict)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return value


def resolve_project_path(raw_path: str | None) -> Path | None:
    """Resolve a configured CLEE asset below the sibling reference root."""

    if raw_path is None:
        return None
    return resolve_person_reference_path("person_e", raw_path)


def _checkpoint_paths(
    config: Mapping[str, Any],
) -> tuple[Path, Path | None, int | None]:
    checkpoint_dir = resolve_project_path(config.get("checkpoint_dir"))
    model_checkpoint_path: Path | None = None
    checkpoint_epoch: int | None = None
    if checkpoint_dir is not None:
        if not checkpoint_dir.is_dir():
            raise FileNotFoundError(
                f"CLEE checkpoint directory does not exist: {checkpoint_dir}"
            )
        manifest_path = checkpoint_dir / "[checkpoint]best_model.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"CLEE checkpoint manifest does not exist: {manifest_path}"
            )
        manifest = _load_json(manifest_path)
        metadata = manifest.get("checkpoint_metadata")
        if not isinstance(metadata, Mapping) or metadata.get("epoch_idx") is None:
            raise ValueError(
                f"checkpoint_metadata.epoch_idx is missing in {manifest_path}"
            )
        checkpoint_epoch = int(metadata["epoch_idx"])
        model_filename = manifest.get("model_filename")
        if not isinstance(model_filename, str) or not model_filename:
            raise ValueError(f"model_filename is missing in {manifest_path}")
        model_checkpoint_path = checkpoint_dir / model_filename
        if not model_checkpoint_path.is_file():
            raise FileNotFoundError(
                f"CLEE prefix checkpoint does not exist: {model_checkpoint_path}"
            )

    config_path = resolve_project_path(config.get("checkpoint_config_path"))
    if config_path is None and checkpoint_dir is not None:
        config_path = checkpoint_dir / "config.json"
    if config_path is None or not config_path.is_file():
        raise FileNotFoundError(
            "CLEE checkpoint config is required and must exist: "
            f"{config_path}"
        )

    return config_path, model_checkpoint_path, checkpoint_epoch


def _prefix_label_space(
    checkpoint_config: Mapping[str, Any],
    model_checkpoint_path: Path | None,
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    def normalized(
        source: Mapping[str, Any],
        description: str,
    ) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
        raw_items = source.get("active_DxItem_list")
        raw_results = source.get("active_DxResult_dict")
        if (
            not isinstance(raw_items, Sequence)
            or isinstance(raw_items, (str, bytes))
            or not isinstance(raw_results, Mapping)
        ):
            raise ValueError(
                f"{description} has no usable active CLEE label space"
            )
        active_items = tuple(str(item) for item in raw_items)
        active_results = {
            str(item): tuple(str(result) for result in results)
            for item, results in raw_results.items()
            if isinstance(results, Sequence)
            and not isinstance(results, (str, bytes))
        }
        if not active_items or len(set(active_items)) != len(active_items):
            raise ValueError(
                f"{description} active_DxItem_list must be non-empty and unique"
            )
        if set(active_items) != set(active_results):
            raise ValueError(
                f"{description} active DxItems and active DxResults disagree"
            )
        if any(
            not results or len(set(results)) != len(results)
            for results in active_results.values()
        ):
            raise ValueError(
                f"{description} active_DxResult_dict must contain unique labels"
            )
        for result in active_results.get("Histologic_Type", ()):
            require_canonical_histologic_type(
                result,
                context=f"{description} Histologic_Type label",
            )
        return active_items, active_results

    config_space = normalized(checkpoint_config, "CLEE checkpoint config")
    if model_checkpoint_path is None:
        return config_space

    import torch

    try:
        payload = torch.load(
            model_checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        payload = torch.load(model_checkpoint_path, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise ValueError(
            "CLEE prefix checkpoint must contain an object payload: "
            f"{model_checkpoint_path}"
        )
    prefix_space = normalized(payload, "CLEE prefix checkpoint")
    if config_space != prefix_space:
        raise ValueError(
            "CLEE checkpoint config/prefix active label-space mismatch"
        )

    configured_items = checkpoint_config.get("DxItem_list")
    prefix_items = payload.get("DxItem_list")
    if (
        isinstance(configured_items, Sequence)
        and not isinstance(configured_items, (str, bytes))
        and isinstance(prefix_items, Sequence)
        and not isinstance(prefix_items, (str, bytes))
        and tuple(str(item) for item in configured_items)
        != tuple(str(item) for item in prefix_items)
    ):
        raise ValueError(
            "CLEE checkpoint config/prefix declared DxItem_list mismatch"
        )
    return prefix_space


def load_checkpoint_support(config: Mapping[str, Any]) -> CheckpointSupport:
    """Read checkpoint-declared label support without calibration artifacts."""

    obsolete = sorted(_FORBIDDEN_SELECTION_CONFIG_KEYS.intersection(config))
    if obsolete:
        raise ValueError(
            "Exact KM2 does not accept threshold, cap, or fallback options: "
            f"{obsolete}"
        )
    config_path, model_checkpoint_path, manifest_epoch = _checkpoint_paths(config)
    checkpoint_config = _load_json(config_path)
    config_active_items, config_active_results = _prefix_label_space(
        checkpoint_config,
        model_checkpoint_path,
    )

    raw_policy = config.get("wlw_supported_dx_items")
    if raw_policy is None:
        # The checkpoint is authoritative for the label space. A deployment
        # may still provide an explicit list to narrow (never expand) it.
        effective_items = config_active_items
    elif (
        isinstance(raw_policy, Sequence)
        and not isinstance(raw_policy, (str, bytes))
        and all(isinstance(item, str) and item for item in raw_policy)
    ):
        wlw_whitelist = tuple(dict.fromkeys(str(item) for item in raw_policy))
        unknown_items = set(wlw_whitelist) - set(config_active_items)
        if unknown_items:
            raise ValueError(
                "wlw_supported_dx_items cannot expand checkpoint support: "
                f"{sorted(unknown_items)}"
            )
        effective_items = tuple(
            item for item in wlw_whitelist if item in config_active_items
        )
    else:
        raise ValueError(
            "wlw_supported_dx_items must be null or a list of nonempty strings"
        )
    if not effective_items:
        raise ValueError("No effective CLEE DxItems remain after deployment policy")

    return CheckpointSupport(
        config_path=config_path,
        model_checkpoint_path=model_checkpoint_path,
        active_DxItem_list=config_active_items,
        active_DxResult_dict=config_active_results,
        effective_DxItem_list=effective_items,
        checkpoint_epoch=manifest_epoch,
    )


def build_evidence_prediction(
    *,
    score: float,
    chunk_idx: int,
    layer_idx: int,
    annotation: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the contract payload for one KM2-annotated ROI assignment."""

    km2 = deepcopy(dict(annotation["km2"]))
    km2["layer_idx"] = int(layer_idx)
    return {
        "chunk_idx": int(chunk_idx),
        "importance": float(score),
        "assigned_as_ref": bool(annotation["assigned_as_ref"]),
        "cluster": str(annotation["cluster"]),
        "cluster_high": annotation["cluster_high"],
        "cluster_selected": bool(annotation["cluster_selected"]),
        "selection_source": str(annotation["selection_source"]),
        "km2": km2,
    }


def build_selection_detail(
    *,
    DxItem: str,
    global_idx: Any,
    score: float,
    layer_idx: int,
    annotation: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "DxItem": DxItem,
        "global_idx": global_idx,
        "effective_assigned_as_ref": bool(annotation["assigned_as_ref"]),
        "evidence_score": float(score),
        "selection_source": str(annotation["selection_source"]),
        "last_layer_idx": int(layer_idx),
        "cluster": str(annotation["cluster"]),
        "cluster_high": annotation["cluster_high"],
        "cluster_selected": bool(annotation["cluster_selected"]),
        "km2": deepcopy(dict(annotation["km2"])),
    }


def run_fixture_backend(
    input_payload: dict[str, Any],
    DxItem: str,
    case_label: str,
    support: CheckpointSupport,
    max_inputs_per_forward: int,
    score_cycle: Sequence[float],
) -> BackendResult:
    """Produce deterministic KM2 traces for contract/E2E tests only."""

    if max_inputs_per_forward <= 0:
        raise ValueError("max_roi_dxitem_inputs_per_forward must be positive")
    if not score_cycle:
        raise ValueError("fixture_importance_score_cycle must not be empty")
    if not support.supports(DxItem, case_label):
        raise ValueError(f"Unsupported fixture label: {DxItem}/{case_label}")

    roi_records = [
        (roi["roi_id"], int(roi["global_idx"]))
        for _, roi in iter_rois(input_payload)
    ]
    traces: dict[str, dict[str, Any]] = {roi_id: {} for roi_id, _ in roi_records}
    selection_by_roi_id: dict[str, dict[str, Any]] = {}
    pending = list(roi_records)
    layers: list[dict[str, Any]] = []
    layer_idx = 0
    termination_reason = "no_rois"
    while pending:
        chunks = [
            pending[index : index + max_inputs_per_forward]
            for index in range(0, len(pending), max_inputs_per_forward)
        ]
        layer_records: list[dict[str, Any]] = []
        for chunk_idx, chunk in enumerate(chunks):
            for roi_id, global_idx in chunk:
                layer_records.append(
                    {
                        "roi_id": roi_id,
                        "global_idx": global_idx,
                        "stable_key": global_idx,
                        "score": float(
                            score_cycle[global_idx % len(score_cycle)]
                        ),
                        "chunk_idx": chunk_idx,
                    }
                )

        result = select_layer(layer_records)
        selected: list[tuple[str, int]] = []
        for record, annotation in zip(layer_records, result.annotations):
            roi_id = record["roi_id"]
            prediction = build_evidence_prediction(
                score=record["score"],
                chunk_idx=record["chunk_idx"],
                layer_idx=layer_idx,
                annotation=annotation,
            )
            traces[roi_id][str(layer_idx)] = {DxItem: prediction}
            traces[roi_id][FINAL_RESULT_KEY] = {DxItem: deepcopy(prediction)}
            selection_by_roi_id[roi_id] = build_selection_detail(
                DxItem=DxItem,
                global_idx=record["global_idx"],
                score=record["score"],
                layer_idx=layer_idx,
                annotation=annotation,
            )
            if annotation["assigned_as_ref"]:
                selected.append((roi_id, record["global_idx"]))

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
        "initial_input_count": len(roi_records),
        "layer_count": len(layers),
        "termination_reason": termination_reason,
        "layers": layers,
    }

    return BackendResult(
        predictions_by_roi_id=traces,
        execution_status="fixture_completed",
        selection_by_roi_id=selection_by_roi_id,
        selection_summary=selection_summary,
    )


def _format_command(
    template: Sequence[str],
    replacements: Mapping[str, str],
) -> list[str]:
    if not template:
        raise ValueError("external_command backend requires command_template")
    return [str(part).format_map(replacements) for part in template]


def _canonical_external_prediction(
    prediction: Mapping[str, Any], *, layer_idx: int
) -> dict[str, Any]:
    """Normalize a CAES-KM2 payload to the WLW prediction contract."""

    raw_score = prediction.get("evidence_score", prediction.get("importance"))
    if isinstance(raw_score, bool):
        raise ValueError("External CLEE evidence score must be numeric")
    try:
        score = float(raw_score)
    except (TypeError, ValueError) as error:
        raise ValueError("External CLEE evidence score must be numeric") from error
    if not math.isfinite(score) or not -1.0 <= score <= 1.0:
        raise ValueError("External CLEE evidence score is invalid")

    km2 = prediction.get("km2")
    if not isinstance(km2, Mapping) or km2.get("algorithm") != ALGORITHM:
        raise ValueError("External CLEE prediction has no KM2 diagnostics")
    assigned_as_ref = prediction.get("assigned_as_ref")
    cluster = prediction.get("cluster", km2.get("cluster"))
    cluster_high = prediction.get("cluster_high")
    cluster_selected = prediction.get("cluster_selected")
    if not isinstance(assigned_as_ref, bool):
        raise ValueError("External CLEE assigned_as_ref must be boolean")
    if cluster not in ("low", "high", "undifferentiated"):
        raise ValueError("External CLEE cluster is invalid")
    expected_cluster_high = {
        "low": False,
        "high": True,
        "undifferentiated": None,
    }[cluster]
    if cluster_high is not expected_cluster_high:
        raise ValueError("External CLEE cluster_high is inconsistent")
    if cluster_selected is not assigned_as_ref:
        raise ValueError("External CLEE cluster selection is inconsistent")
    if prediction.get("selection_source") != SELECTION_SOURCE:
        raise ValueError("External CLEE decision is not KM2")

    normalized_km2 = deepcopy(dict(km2))
    normalized_km2["layer_idx"] = int(layer_idx)
    return {
        "chunk_idx": int(prediction["chunk_idx"]),
        "importance": score,
        "assigned_as_ref": assigned_as_ref,
        "cluster": cluster,
        "cluster_high": cluster_high,
        "cluster_selected": cluster_selected,
        "selection_source": SELECTION_SOURCE,
        "km2": normalized_km2,
    }


def run_external_backend(
    input_payload: dict[str, Any],
    DxItem: str,
    support: CheckpointSupport,
    config: Mapping[str, Any],
) -> BackendResult:
    """Invoke an inference-only CLEE CLI and read its metadata output."""

    backend = config["backend"]
    work_root = RUN_ROOT / "output" / "work"
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="wlw-clee-", dir=work_root
    ) as temp_dir:
        temporary_dir = Path(temp_dir)
        input_path = temporary_dir / "input_metadata.json"
        output_path = temporary_dir / "output_metadata.json"
        input_path.write_text(
            json.dumps(input_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        replacements = {
            "input_metadata": str(input_path),
            "output_metadata": str(output_path),
            "output_dir": str(temporary_dir),
            "checkpoint_dir": str(
                resolve_project_path(config.get("checkpoint_dir")) or ""
            ),
            "image_root": str(
                resolve_run_path(config["image_root"])
                if config.get("image_root")
                else ""
            ),
            "weight_path": str(
                resolve_project_path(config.get("model_weight_path")) or ""
            ),
            "max_roi_dxitem_inputs_per_forward": str(
                int(config["max_roi_dxitem_inputs_per_forward"])
            ),
            "selection_method": "km2",
        }
        command = _format_command(backend.get("command_template", []), replacements)
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        if not output_path.is_file():
            raise FileNotFoundError(
                "Inference-only CLEE did not create its declared output: "
                f"{output_path}"
            )
        output_metadata = _load_json(output_path)

    predictions: dict[str, dict[str, Any]] = {}
    global_idx_by_roi_id: dict[str, Any] = {}
    for _, roi in iter_rois(output_metadata):
        roi_id = str(roi.get("roi_id") or "")
        pseudo_DxPair = roi.get("pseudo_DxPair")
        if not roi_id or not isinstance(pseudo_DxPair, dict):
            raise ValueError(
                "Inference-only CLEE output must preserve roi_id and add "
                "pseudo_DxPair to every submitted ROI"
            )
        numeric_layers = sorted(
            int(layer_key)
            for layer_key in pseudo_DxPair
            if str(layer_key).isdigit()
        )
        if not numeric_layers:
            raise ValueError(
                f"External CLEE trace for {roi_id}/{DxItem} has no numeric layer"
            )
        normalized_trace: dict[str, Any] = {}
        for layer_idx in numeric_layers:
            layer = pseudo_DxPair.get(str(layer_idx))
            prediction = layer.get(DxItem) if isinstance(layer, Mapping) else None
            if not isinstance(prediction, Mapping):
                raise ValueError(
                    f"External CLEE trace for {roi_id}/{DxItem} has an invalid "
                    f"layer {layer_idx}"
                )
            normalized_trace[str(layer_idx)] = {
                DxItem: _canonical_external_prediction(
                    prediction, layer_idx=layer_idx
                )
            }
        final = pseudo_DxPair.get(FINAL_RESULT_KEY)
        final_prediction = final.get(DxItem) if isinstance(final, Mapping) else None
        if not isinstance(final_prediction, Mapping):
            raise ValueError(
                f"External CLEE trace for {roi_id}/{DxItem} has no finalResult"
            )
        normalized_trace[FINAL_RESULT_KEY] = {
            DxItem: _canonical_external_prediction(
                final_prediction, layer_idx=numeric_layers[-1]
            )
        }
        predictions[roi_id] = normalized_trace
        global_idx_by_roi_id[roi_id] = roi["global_idx"]
    selection_by_roi_id: dict[str, dict[str, Any]] = {}
    for roi_id, trace in predictions.items():
        final = trace.get(FINAL_RESULT_KEY)
        prediction = final.get(DxItem) if isinstance(final, Mapping) else None
        if not isinstance(prediction, Mapping):
            raise ValueError(
                f"External CLEE trace for {roi_id}/{DxItem} has no finalResult"
            )
        if prediction.get("selection_source") != SELECTION_SOURCE:
            raise ValueError(
                f"External CLEE trace for {roi_id}/{DxItem} is not a KM2 decision"
            )
        km2 = prediction.get("km2")
        if not isinstance(km2, Mapping) or km2.get("algorithm") != ALGORITHM:
            raise ValueError(
                f"External CLEE trace for {roi_id}/{DxItem} has no KM2 diagnostics"
            )
        numeric_layers = sorted(
            int(layer_key)
            for layer_key, layer in trace.items()
            if str(layer_key).isdigit()
            and isinstance(layer, Mapping)
            and DxItem in layer
        )
        if not numeric_layers:
            raise ValueError(
                f"External CLEE trace for {roi_id}/{DxItem} has no numeric layer"
            )
        score = float(prediction["importance"])
        if not math.isfinite(score) or not -1.0 <= score <= 1.0:
            raise ValueError(
                f"External CLEE score for {roi_id}/{DxItem} is invalid"
            )
        selection_by_roi_id[roi_id] = {
            "DxItem": DxItem,
            "global_idx": global_idx_by_roi_id[roi_id],
            "effective_assigned_as_ref": bool(prediction["assigned_as_ref"]),
            "evidence_score": score,
            "selection_source": SELECTION_SOURCE,
            "last_layer_idx": numeric_layers[-1],
            "cluster": prediction["cluster"],
            "cluster_high": prediction["cluster_high"],
            "cluster_selected": bool(prediction["cluster_selected"]),
            "km2": deepcopy(dict(km2)),
        }
    selection_summary = {
        "algorithm": ALGORITHM,
        "algorithm_version": ALGORITHM_VERSION,
        "scope": SELECTION_SCOPE,
        "DxItem": DxItem,
        "candidate_assignment_count": len(predictions),
        "external_trace_validated": True,
    }
    return BackendResult(
        predictions_by_roi_id=predictions,
        execution_status="external_completed",
        selection_by_roi_id=selection_by_roi_id,
        selection_summary=selection_summary,
    )


def run_backend(
    input_payload: dict[str, Any],
    DxItem: str,
    case_label: str,
    support: CheckpointSupport,
    config: Mapping[str, Any],
) -> BackendResult:
    mode = str(config["backend"]["mode"])
    if mode == "fixture":
        return run_fixture_backend(
            input_payload=input_payload,
            DxItem=DxItem,
            case_label=case_label,
            support=support,
            max_inputs_per_forward=int(
                config["max_roi_dxitem_inputs_per_forward"]
            ),
            score_cycle=[
                float(value)
                for value in config["backend"]["fixture_importance_score_cycle"]
            ],
        )
    if mode == "external_command":
        return run_external_backend(
            input_payload=input_payload,
            DxItem=DxItem,
            support=support,
            config=config,
        )
    if mode == "native":
        # Keep torch/transformers/OpenSlide imports out of fixture and contract
        # tests; the production dependencies are loaded only for real inference.
        from components.person_e.native_inference import run_native_inference

        result = run_native_inference(
            input_payload=input_payload,
            DxItem=DxItem,
            case_label=case_label,
            support=support,
            config=config,
        )
        return BackendResult(
            predictions_by_roi_id=result.predictions_by_roi_id,
            execution_status="native_completed",
            selection_by_roi_id=result.selection_by_roi_id,
            selection_summary=result.selection_summary,
            execution_metadata=result.execution_metadata,
        )
    if mode == "deferred":
        return BackendResult(
            predictions_by_roi_id={},
            execution_status="backend_deferred",
        )
    raise ValueError(f"Unsupported CLEE backend mode: {mode!r}")
