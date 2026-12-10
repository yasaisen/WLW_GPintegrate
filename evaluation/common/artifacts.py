from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Mapping

from .constants import class_abbreviation
from .contracts import ContractError, validate_pipeline_artifact
from .io_utils import load_json, stable_hash


ARTIFACT_CONTRACTS = {
    "D_dx_pairs.json": "D.DxPairs",
    "E_rois.json": "E.ROIs",
    "F_chunks.json": "F.Chunks",
    "G_queries.json": "G.VisualAttributeQueries",
    "G_static_queries.json": "G.VisualAttributeQueries",
    "H_matches.json": "H.MatchedROIs",
    "H_ce_direct.json": "H.MatchedROIs",
    "I_selected_rois.json": "I.CLEESelectedROIs",
    "J_attributes.json": "J.VisualAttributes",
}


def load_artifact(path: str | Path, expected_contract: str | None = None) -> dict[str, Any]:
    path = Path(path)
    artifact = load_json(path)
    contract = expected_contract or ARTIFACT_CONTRACTS.get(path.name)
    validate_pipeline_artifact(artifact, contract)
    return artifact


def case_directories(run_root: str | Path) -> dict[str, Path]:
    root = Path(run_root)
    cases = root / "cases"
    if not cases.is_dir():
        raise FileNotFoundError(f"Run root has no cases directory: {root}")
    return {path.name: path for path in sorted(cases.iterdir()) if path.is_dir()}


def manifest_case_status(run_root: str | Path, *, require_hpc: bool = False) -> tuple[dict[str, str], list[dict[str, Any]]]:
    root = Path(run_root)
    manifest = load_json(root / "run_manifest.json")
    statuses: dict[str, str] = {}
    for item in manifest.get("completed_cases", []):
        statuses[str(item.get("case_id"))] = "completed"
    for item in manifest.get("passed_cases", []):
        statuses[str(item.get("case_id"))] = "passed_to_hpc"
    for item in manifest.get("skipped_cases", []):
        statuses[str(item.get("case_id"))] = "failed"
    errors = [dict(item) for item in manifest.get("skipped_cases", [])]
    # Local CLEE runs (no --pass-to-hpc-clee) record every case as completed and need no HPC manifest.
    if require_hpc and any(status == "passed_to_hpc" for status in statuses.values()):
        hpc_path = root / "E_run_manifest.json"
        if not hpc_path.is_file():
            raise FileNotFoundError(f"Missing HPC completion manifest: {hpc_path}")
        hpc = load_json(hpc_path)
        completed = {str(item.get("case_id")) for item in hpc.get("completed_cases", [])}
        for case_id in list(statuses):
            if statuses[case_id] == "passed_to_hpc":
                statuses[case_id] = "completed" if case_id in completed else "failed"
        for case_id in completed:
            statuses[case_id] = "completed"
    return statuses, errors


OFFICIAL_CLEE = {"context": 500, "pp_num_gpus": 4, "attention": "flash_attention_3"}


def clee_run_mode(run_root: str | Path) -> dict[str, Any]:
    """Which CLEE produced the I artifacts: HPC (E_run_manifest) or a local run.

    The official setting is context 500 / PP4 / FlashAttention-3; any other
    effective setting (e.g. the single-GPU context-8 SDPA feasibility run) is
    marked ``provisional`` and must not be compared with HPC results.
    """

    root = Path(run_root)
    e_manifest_path = root / "E_run_manifest.json"
    source = "hpc_e_manifest" if e_manifest_path.is_file() else "local_run_manifest"
    if e_manifest_path.is_file():
        # pipeline/run_Epipeline_SIF.py records the fixed HPC setting at top level.
        e_manifest = load_json(e_manifest_path)
        effective = {
            "context": e_manifest.get("max_roi_dxitem_inputs_per_forward"),
            "pp_num_gpus": e_manifest.get("pp_num_gpus"),
            "attention": e_manifest.get("attention_implementation"),
        }
    else:
        manifest_path = root / "run_manifest.json"
        configuration = (
            load_json(manifest_path).get("clee_configuration") or {}
            if manifest_path.is_file()
            else {}
        )
        effective = {
            "context": configuration.get("effective_max_roi_dxitem_inputs_per_forward"),
            "pp_num_gpus": configuration.get("effective_pp_num_gpus"),
            "attention": configuration.get("effective_attention_implementation"),
        }
    return {
        "source": source,
        "effective": effective,
        "official": dict(OFFICIAL_CLEE),
        "provisional": effective != OFFICIAL_CLEE,
    }


def single_case(artifact: Mapping[str, Any]) -> Mapping[str, Any]:
    cases = artifact.get("payload", {}).get("case_list", [])
    if not isinstance(cases, list) or len(cases) != 1:
        raise ContractError("Evaluation requires a one-case pipeline artifact")
    return cases[0]


def iter_stains(artifact_or_case: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    case = single_case(artifact_or_case) if "payload" in artifact_or_case else artifact_or_case
    for block in case.get("tissue_blocks", []):
        for stain in block.get("stains", []):
            yield stain


def iter_rois(artifact_or_case: Mapping[str, Any]) -> Iterator[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    for stain in iter_stains(artifact_or_case):
        for roi in stain.get("roi_list", []):
            yield stain, roi


def roi_index(artifact: Mapping[str, Any]) -> dict[str, tuple[Mapping[str, Any], Mapping[str, Any]]]:
    result: dict[str, tuple[Mapping[str, Any], Mapping[str, Any]]] = {}
    for stain, roi in iter_rois(artifact):
        roi_id = str(roi.get("roi_id") or "")
        if not roi_id or roi_id in result:
            raise ContractError(f"Missing or duplicate roi_id: {roi_id!r}")
        result[roi_id] = (stain, roi)
    return result


def dx_pair(artifact: Mapping[str, Any], dx_item: str = "Histologic_Type") -> Mapping[str, Any] | None:
    value = single_case(artifact).get("structured_report", {}).get("DxItems", {}).get(dx_item)
    if isinstance(value, list):
        return value[0] if value and isinstance(value[0], Mapping) else None
    return value if isinstance(value, Mapping) else None


def case_class(artifact: Mapping[str, Any]) -> str:
    pair = dx_pair(artifact)
    if pair is None:
        return ""
    return class_abbreviation(pair.get("DxResultCls") or pair.get("DxResultTxt"))


def dx_pair_id(artifact: Mapping[str, Any]) -> str | None:
    pair = dx_pair(artifact)
    return str(pair.get("dx_pair_id")) if pair and pair.get("dx_pair_id") else None


def selection_events(roi: Mapping[str, Any], stage: str, target_dx_pair_id: str | None = None) -> list[Mapping[str, Any]]:
    events = [event for event in roi.get("selection_history", []) if event.get("stage") == stage]
    if target_dx_pair_id:
        # Events of another DxPair never count for the target; dx_pair-less events (e.g. CE bridge) do.
        events = [event for event in events if event.get("dx_pair_id") in (None, target_dx_pair_id)]
    return events


def is_selected(roi: Mapping[str, Any], stage: str, target_dx_pair_id: str | None = None) -> bool:
    return any(event.get("selected") is True for event in selection_events(roi, stage, target_dx_pair_id))


def selection_status(roi: Mapping[str, Any], stage: str, target_dx_pair_id: str | None = None) -> str:
    events = selection_events(roi, stage, target_dx_pair_id)
    if not events:
        return "missing"
    if any(event.get("selected") is True for event in events):
        return "selected"
    statuses = [str(event.get("status") or "unknown") for event in events]
    return Counter(statuses).most_common(1)[0][0]


def clee_score(roi: Mapping[str, Any], dx_item: str = "Histologic_Type") -> float | None:
    pseudo = roi.get("pseudo_DxPair")
    if not isinstance(pseudo, Mapping):
        return None
    layer_zero = pseudo.get("0")
    if not isinstance(layer_zero, Mapping):
        return None
    item = layer_zero.get(dx_item)
    if not isinstance(item, Mapping):
        return None
    score = item.get("importance")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    value = float(score)
    return value if math.isfinite(value) else None


def validate_clee_crosscheck(roi: Mapping[str, Any], target_dx_pair_id: str | None) -> str | None:
    events = selection_events(roi, "clee", target_dx_pair_id)
    if not events:
        return "missing_clee_event"
    selected = any(event.get("selected") is True for event in events)
    assigned_values = [event.get("assigned_as_ref") for event in events if "assigned_as_ref" in event]
    pseudo = roi.get("pseudo_DxPair")
    if isinstance(pseudo, Mapping):
        final = pseudo.get("finalResult")
        if isinstance(final, Mapping):
            item = final.get("Histologic_Type")
            if isinstance(item, Mapping) and "assigned_as_ref" in item:
                assigned_values.append(item.get("assigned_as_ref"))
    if assigned_values and any(bool(value) != selected for value in assigned_values):
        return "clee_selection_assigned_as_ref_mismatch"
    return None


def identity_set_hash(artifact: Mapping[str, Any]) -> str:
    identities = []
    for stain, roi in iter_rois(artifact):
        identities.append(
            {
                "roi_id": roi.get("roi_id"),
                "filename": stain.get("filename"),
                "level0_xywh": roi.get("level0_info", {}).get("xywh"),
            }
        )
    return stable_hash(sorted(identities, key=lambda item: str(item["roi_id"])))


def artifact_paths(run_root: str | Path) -> list[Path]:
    root = Path(run_root)
    paths = [path for path in (root / "run_manifest.json", root / "E_run_manifest.json") if path.is_file()]
    for case_dir in case_directories(root).values():
        paths.extend(sorted(path for path in case_dir.glob("*.json") if path.name in ARTIFACT_CONTRACTS))
    return paths

