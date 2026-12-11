"""Resume an explicit local CLEE handoff with the Person E SIF on HPC."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.metadata import ensure_same_case, iter_stains
from contracts.paths import RUN_ROOT, resolve_run_path, sibling_logical_path
from contracts.runtime import validate_artifact
from pipeline import run_pipeline as full_pipeline


LOGS = RUN_ROOT / "logs"
HANDOFF_FILENAME = "clee_handoff.json"
OUTPUT_MANIFEST_FILENAME = "E_run_manifest.json"
EXTERNAL_WSI_TARGET = re.compile(r"^/external_wsi/[0-9a-f]{16}$")


def _load_object(path: Path, label: str) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is unreadable or invalid: {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return document


def _relative_path(root: Path, raw: object, label: str) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{label} must be a non-empty relative path")
    candidate = Path(raw)
    if candidate.is_absolute():
        raise ValueError(f"{label} must be relative: {raw!r}")
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} escapes the passing result: {raw!r}") from exc
    return resolved


def _external_wsi_mounts(
    raw_mounts: object,
    data_prefix_path: Path,
    *,
    case_id: str,
) -> list[tuple[Path, str]]:
    if not isinstance(raw_mounts, list):
        raise ValueError(f"Handoff case {case_id!r} has invalid external_wsi_mounts")
    mounts: list[tuple[Path, str]] = []
    seen_targets: set[str] = set()
    for index, raw_mount in enumerate(raw_mounts):
        if not isinstance(raw_mount, Mapping):
            raise ValueError(
                f"Handoff case {case_id!r} mount {index} must be an object"
            )
        raw_source = raw_mount.get("source_relative_path")
        target = raw_mount.get("container_target")
        if not isinstance(raw_source, str) or not raw_source:
            raise ValueError(
                f"Handoff case {case_id!r} mount {index} has no relative source"
            )
        relative_source = Path(raw_source)
        if relative_source.is_absolute():
            raise ValueError(
                f"Handoff case {case_id!r} mount source must be relative: "
                f"{raw_source!r}"
            )
        source = (data_prefix_path / relative_source).resolve()
        try:
            source.relative_to(data_prefix_path)
        except ValueError as exc:
            raise ValueError(
                f"Handoff case {case_id!r} mount escapes --data-prefix-path: "
                f"{raw_source!r}"
            ) from exc
        if not source.is_dir():
            raise FileNotFoundError(
                f"Handoff case {case_id!r} WSI directory does not exist: {source}"
            )
        if not isinstance(target, str) or EXTERNAL_WSI_TARGET.fullmatch(target) is None:
            raise ValueError(
                f"Handoff case {case_id!r} has invalid external WSI target: "
                f"{target!r}"
            )
        if target in seen_targets:
            raise ValueError(
                f"Handoff case {case_id!r} repeats WSI target {target!r}"
            )
        seen_targets.add(target)
        mounts.append((source, target))
    return mounts


def _validate_wsi_paths(
    h_artifact: Mapping[str, Any],
    mounts: list[tuple[Path, str]],
    *,
    case_id: str,
) -> None:
    """Verify every materialized H WSI path is reachable in the future SIF."""

    for stain in iter_stains(h_artifact["payload"]):
        raw_path = stain.get("filepath")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(
                f"Handoff case {case_id!r} stain has no WSI filepath"
            )
        if raw_path.startswith("/run/"):
            host_path = RUN_ROOT / raw_path.removeprefix("/run/")
        elif raw_path.startswith("/external_wsi/"):
            matches = [
                (source, target)
                for source, target in mounts
                if raw_path == target or raw_path.startswith(target + "/")
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Handoff case {case_id!r} WSI path {raw_path!r} has "
                    f"{len(matches)} matching external binds"
                )
            source, target = matches[0]
            suffix = raw_path[len(target) :].lstrip("/")
            if not suffix:
                raise ValueError(
                    f"Handoff case {case_id!r} WSI path names no file: {raw_path!r}"
                )
            host_path = source / suffix
        else:
            raise ValueError(
                f"Handoff case {case_id!r} contains a non-materialized WSI path: "
                f"{raw_path!r}"
            )
        if not host_path.is_file():
            raise FileNotFoundError(
                f"Handoff case {case_id!r} WSI does not exist on this host: "
                f"{host_path}"
            )


def _validate_handoff(
    passing_root: Path,
    data_prefix_path: Path,
    requested_case_ids: set[str] | None = None,
) -> tuple[dict[str, Any], Path, list[dict[str, Any]]]:
    run_manifest_path = passing_root / "run_manifest.json"
    run_manifest = _load_object(run_manifest_path, "Source run manifest")
    if run_manifest.get("profile") != "production":
        raise ValueError("CLEE handoff source must use the production profile")
    if run_manifest.get("pass_to_hpc_clee") is not True:
        raise ValueError(
            "--load-passing-result-path accepts only an explicit "
            "--pass-to-hpc-clee result"
        )
    if run_manifest.get("clee_handoff") != HANDOFF_FILENAME:
        raise ValueError("Source run manifest does not name clee_handoff.json")

    handoff_path = passing_root / HANDOFF_FILENAME
    handoff = _load_object(handoff_path, "CLEE handoff")
    if handoff.get("handoff_type") != "WLW.PersonE.CLEE":
        raise ValueError("Unsupported CLEE handoff_type")
    if handoff.get("schema_version") != "1.0":
        raise ValueError("Unsupported CLEE handoff schema_version")
    if handoff.get("status") != "pending":
        raise ValueError("CLEE handoff is not pending")
    if handoff.get("source_profile") != "production":
        raise ValueError("CLEE handoff source_profile must be production")
    if handoff.get("source_pipeline") not in {
        "full",
        "cde-static-criteria",
        "ce-direct",
    }:
        raise ValueError("CLEE handoff has an unsupported source_pipeline")
    if handoff.get("source_run_manifest") != "run_manifest.json":
        raise ValueError("CLEE handoff has an invalid source_run_manifest")

    configuration = handoff.get("clee_configuration")
    if not isinstance(configuration, Mapping):
        raise ValueError("CLEE handoff has no clee_configuration")
    if configuration.get("effective_max_roi_dxitem_inputs_per_forward") != 500:
        raise ValueError("HPC Person E requires max_roi_dxitem_inputs_per_forward=500")
    if configuration.get("effective_pp_num_gpus") != 4:
        raise ValueError("HPC Person E requires pp_num_gpus=4")
    if configuration.get("effective_attention_implementation") != "flash_attention_3":
        raise ValueError("HPC Person E requires flash_attention_3")
    if configuration.get("effective_model_dtype") != "bfloat16":
        raise ValueError("HPC Person E requires BF16 model kernels")

    runtime_config = _relative_path(
        passing_root,
        handoff.get("clee_runtime_config"),
        "clee_runtime_config",
    )
    if not runtime_config.is_file():
        raise FileNotFoundError(f"CLEE runtime config does not exist: {runtime_config}")
    expected_runtime_sha = handoff.get("clee_runtime_config_sha256")
    if (
        not isinstance(expected_runtime_sha, str)
        or full_pipeline._sha256_file(runtime_config) != expected_runtime_sha
    ):
        raise ValueError("CLEE runtime config checksum does not match the handoff")
    runtime_document = _load_object(runtime_config, "CLEE runtime config")
    if runtime_document.get("backend", {}).get("mode") != "native":
        raise ValueError("HPC Person E runtime config must use backend.mode='native'")
    if runtime_document.get("max_roi_dxitem_inputs_per_forward") != 500:
        raise ValueError("CLEE runtime config does not contain the required maximum 500")
    runtime_model = runtime_document.get("backend", {}).get("model", {})
    if not isinstance(runtime_model, Mapping) or runtime_model.get("pp_num_gpus") != 4:
        raise ValueError("CLEE runtime config does not contain the required PP4 setting")
    if runtime_model.get("attn_implementation") != "flash_attention_3":
        raise ValueError(
            "CLEE runtime config does not contain the required "
            "flash_attention_3 setting"
        )
    if runtime_model.get("dtype") != "bfloat16":
        raise ValueError(
            "CLEE runtime config does not contain the required BF16 dtype"
        )

    raw_cases = handoff.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("CLEE handoff must contain at least one case")
    cases: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    seen_outputs: set[Path] = set()
    for index, raw_case in enumerate(raw_cases):
        if not isinstance(raw_case, Mapping):
            raise ValueError(f"CLEE handoff case {index} must be an object")
        case_id = raw_case.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"CLEE handoff case {index} has no case_id")
        if case_id in seen_case_ids:
            raise ValueError(f"CLEE handoff repeats case_id {case_id!r}")
        seen_case_ids.add(case_id)
        if raw_case.get("status") != "pending_person_e_on_hpc":
            raise ValueError(f"CLEE handoff case {case_id!r} is not pending")

        d_path = _relative_path(
            passing_root, raw_case.get("d_artifact"), f"case {case_id} D artifact"
        )
        h_path = _relative_path(
            passing_root, raw_case.get("h_artifact"), f"case {case_id} H artifact"
        )
        i_path = _relative_path(
            passing_root, raw_case.get("i_artifact"), f"case {case_id} I artifact"
        )
        if i_path in seen_outputs:
            raise ValueError(f"CLEE handoff repeats output path {i_path}")
        seen_outputs.add(i_path)
        for label, path, expected_sha in (
            ("D", d_path, raw_case.get("d_sha256")),
            ("H", h_path, raw_case.get("h_sha256")),
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Handoff case {case_id!r} {label} artifact is missing: {path}"
                )
            if (
                not isinstance(expected_sha, str)
                or full_pipeline._sha256_file(path) != expected_sha
            ):
                raise ValueError(
                    f"Handoff case {case_id!r} {label} checksum does not match"
                )
        d_artifact = _load_object(d_path, f"Case {case_id} D artifact")
        h_artifact = _load_object(h_path, f"Case {case_id} H artifact")
        validate_artifact(d_artifact, "D.DxPairs")
        validate_artifact(h_artifact, "H.MatchedROIs")
        if ensure_same_case(d_artifact, h_artifact) != case_id:
            raise ValueError(f"Handoff case {case_id!r} D/H identity differs")
        if i_path.exists() and (
            requested_case_ids is None or case_id in requested_case_ids
        ):
            raise FileExistsError(
                f"Refusing to overwrite an existing Person E artifact: {i_path}"
            )
        mounts = _external_wsi_mounts(
            raw_case.get("external_wsi_mounts"),
            data_prefix_path,
            case_id=case_id,
        )
        _validate_wsi_paths(h_artifact, mounts, case_id=case_id)
        cases.append(
            {
                "case_id": case_id,
                "d_path": d_path,
                "h_path": h_path,
                "i_path": i_path,
                "external_wsi_mounts": mounts,
            }
        )
    manifest_passed_cases = run_manifest.get("passed_cases")
    if not isinstance(manifest_passed_cases, list):
        raise ValueError("Source run manifest has no passed_cases list")
    manifest_case_ids = [
        item.get("case_id") if isinstance(item, Mapping) else None
        for item in manifest_passed_cases
    ]
    handoff_case_ids = [case["case_id"] for case in cases]
    if manifest_case_ids != handoff_case_ids:
        raise ValueError(
            "Source run manifest passed_cases do not match the CLEE handoff"
        )
    return handoff, runtime_config, cases


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resume an explicit WLW Person E handoff with a SIF"
    )
    parser.add_argument(
        "--load-passing-result-path",
        type=Path,
        required=True,
        help="result directory created with --pass-to-hpc-clee",
    )
    parser.add_argument(
        "--data-prefix-path",
        type=Path,
        required=True,
        help="HPC dataset directory used to rebuild external WSI binds",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help="run only this handed-off case_id; repeat to select multiple cases",
    )
    parser.add_argument(
        "--case-list",
        type=Path,
        help=(
            "CaseList JSON below the run directory (e.g. "
            "../run/input/pipeline/BRACStest-labeled-cases.json); only handed-off "
            "cases whose case_id appears in its case_list are run. Combined with "
            "--case-id as a union and with --resume as an intersection; listed "
            "cases absent from the handoff are reported and skipped"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "run every handed-off case not yet recorded in E_run_manifest.json; "
            "an I artifact left by an interrupted run without a manifest record "
            "is moved aside (*.orphan-<UTC>) and recomputed"
        ),
    )
    args = parser.parse_args()
    if args.resume and args.case_ids:
        parser.error(
            "--resume selects cases itself; do not combine it with --case-id "
            "(use --case-list to restrict --resume)"
        )

    passing_root = resolve_run_path(args.load_passing_result_path)
    if not passing_root.is_dir():
        raise ValueError(
            "--load-passing-result-path must be an existing directory below "
            f"{RUN_ROOT.resolve()}: {passing_root}"
        )
    data_prefix_path = full_pipeline._resolve_data_prefix_path(
        args.data_prefix_path
    )
    requested = set(args.case_ids or [])
    case_list_ids: set[str] | None = None
    if args.case_list is not None:
        case_list_ids = _case_list_selection(passing_root, args.case_list)
        if not case_list_ids:
            raise ValueError(
                f"--case-list selects no handed-off case: {args.case_list}"
            )
        requested |= case_list_ids
    if args.resume:
        requested = _resume_selection(passing_root, restrict_to=case_list_ids)
        if not requested:
            print("All handed-off cases are already recorded in E_run_manifest.json; nothing to resume.")
            return
    handoff, runtime_config, cases = _validate_handoff(
        passing_root,
        data_prefix_path,
        requested if requested else None,
    )

    cases_all_ids = {
        str(item.get("case_id"))
        for item in handoff.get("cases", [])
        if isinstance(item, Mapping)
    }
    known = {case["case_id"] for case in cases}
    unknown = requested - known
    if unknown:
        raise ValueError(f"Unknown --case-id values: {sorted(unknown)}")
    selected_cases = [
        case for case in cases if not requested or case["case_id"] in requested
    ]
    if not selected_cases:
        raise ValueError("No handed-off cases were selected")

    output_manifest_path = passing_root / OUTPUT_MANIFEST_FILENAME
    prior_completed_cases: list[dict[str, Any]] = []
    prior_executions: list[dict[str, Any]] = []
    prior_log_paths: list[str] = []
    if output_manifest_path.is_file():
        prior_manifest = _load_object(
            output_manifest_path,
            "Existing Person E run manifest",
        )
        if (
            prior_manifest.get("pipeline") != "person-e-hpc-resume"
            or prior_manifest.get("source_handoff") != HANDOFF_FILENAME
            or prior_manifest.get("max_roi_dxitem_inputs_per_forward") != 500
            or prior_manifest.get("pp_num_gpus") != 4
        ):
            raise ValueError(
                f"Existing {OUTPUT_MANIFEST_FILENAME} is incompatible"
            )
        for key in ("completed_cases", "executions"):
            if not isinstance(prior_manifest.get(key), list):
                raise ValueError(
                    f"Existing {OUTPUT_MANIFEST_FILENAME} has invalid {key}"
                )
        prior_completed_cases = list(prior_manifest["completed_cases"])
        prior_executions = list(prior_manifest["executions"])
        prior_case_ids = {
            item.get("case_id")
            for item in prior_completed_cases
            if isinstance(item, Mapping)
        }
        selected_case_ids = {case["case_id"] for case in selected_cases}
        overlap = prior_case_ids & selected_case_ids
        if overlap:
            raise ValueError(
                "Selected cases already appear in the existing Person E manifest: "
                f"{sorted(overlap)}"
            )
        raw_log_paths = prior_manifest.get("log_paths", [])
        if not isinstance(raw_log_paths, list) or any(
            not isinstance(value, str) for value in raw_log_paths
        ):
            raise ValueError(
                f"Existing {OUTPUT_MANIFEST_FILENAME} has invalid log_paths"
            )
        prior_log_paths = list(raw_log_paths)
        if not prior_log_paths and isinstance(prior_manifest.get("log_path"), str):
            prior_log_paths = [prior_manifest["log_path"]]

    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = LOGS / f"Epipeline-sif-{stamp}.log"
    executions: list[dict[str, Any]] = []
    completed_cases: list[dict[str, Any]] = []
    config = full_pipeline.PROFILES["production"]["clee"]

    with log_path.open("w", encoding="utf-8") as log:
        log.write(
            json.dumps(
                {
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                    "pipeline": "person-e-hpc-resume",
                    "executor": "sif",
                    "passing_result": sibling_logical_path(passing_root),
                    "data_prefix_path": str(data_prefix_path),
                    "max_roi_dxitem_inputs_per_forward": 500,
                    "pp_num_gpus": 4,
                    "attention_implementation": "flash_attention_3",
                    "model_dtype": "bfloat16",
                    "case_ids": [case["case_id"] for case in selected_cases],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        for case in selected_cases:
            case_id = case["case_id"]
            print(f"\n##### case {case_id} / Person E #####", flush=True)
            record = full_pipeline.run_component(
                "clee",
                [case["d_path"], case["h_path"]],
                case["i_path"],
                config,
                executor="sif",
                log=log,
                external_wsi_mounts=case["external_wsi_mounts"],
                runtime_config=runtime_config,
                max_roi_dxitem_inputs_per_forward=500,
            )
            record["case_id"] = case_id
            executions.append(record)

            output = _load_object(case["i_path"], f"Case {case_id} I artifact")
            validate_artifact(output, "I.CLEESelectedROIs")
            if output.get("case_id") != case_id:
                raise ValueError(f"Person E output case_id differs for {case_id!r}")
            inference = output["payload"].get("reference_versions", {}).get(
                "clee_inference", {}
            )
            if inference.get("max_roi_dxitem_inputs_per_forward") != 500:
                raise ValueError(
                    f"Person E output for {case_id!r} does not record maximum 500"
                )
            parallelism = inference.get("model_parallelism", {})
            if parallelism.get("requested_num_gpus") != 4:
                raise ValueError(
                    f"Person E output for {case_id!r} does not record PP4"
                )
            if "native_completed" in inference.get("execution_statuses", []) and (
                parallelism.get("mode") != "pipeline_parallel"
                or parallelism.get("text_layers_on_gpu") != [0, 11, 11, 12]
            ):
                raise ValueError(
                    f"Person E output for {case_id!r} does not record the "
                    "expected PP4 layer distribution"
                )
            attention = inference.get("attention_backend", {})
            if attention.get("implementation") != "flash_attention_3":
                raise ValueError(
                    f"Person E output for {case_id!r} does not record "
                    "flash_attention_3"
                )
            if "native_completed" in inference.get("execution_statuses", []) and (
                attention.get("package") != "flash-attn-3"
                or not attention.get("package_version")
            ):
                raise ValueError(
                    f"Person E output for {case_id!r} does not record the "
                    "loaded flash-attn-3 package"
                )
            completed_cases.append(
                {
                    "case_id": case_id,
                    "selected_rois_path": case["i_path"].relative_to(
                        passing_root
                    ).as_posix(),
                    "selected_rois_sha256": full_pipeline._sha256_file(
                        case["i_path"]
                    ),
                    "elapsed_seconds": record["elapsed_seconds"],
                }
            )
            _write_output_manifest(
                output_manifest_path,
                handoff=handoff,
                data_prefix_path=data_prefix_path,
                log_path=log_path,
                prior_log_paths=prior_log_paths,
                completed_cases=[*prior_completed_cases, *completed_cases],
                executions=[*prior_executions, *executions],
                handoff_case_count=len(cases_all_ids),
                final=False,
            )

    _write_output_manifest(
        output_manifest_path,
        handoff=handoff,
        data_prefix_path=data_prefix_path,
        log_path=log_path,
        prior_log_paths=prior_log_paths,
        completed_cases=[*prior_completed_cases, *completed_cases],
        executions=[*prior_executions, *executions],
        handoff_case_count=len(cases_all_ids),
        final=True,
    )
    print(
        f"\nPerson E SIF pipeline complete: {len(completed_cases)} completed. "
        f"Manifest: {output_manifest_path}\nLog: {log_path}"
    )


def _write_output_manifest(
    output_manifest_path: Path,
    *,
    handoff: Mapping[str, Any],
    data_prefix_path: Path,
    log_path: Path,
    prior_log_paths: list[str],
    completed_cases: list[dict[str, Any]],
    executions: list[dict[str, Any]],
    handoff_case_count: int,
    final: bool,
) -> None:
    """Persist progress after every case so an interrupted run never orphans finished I files."""

    recorded = {item.get("case_id") for item in completed_cases if isinstance(item, Mapping)}
    output_manifest = {
        "pipeline": "person-e-hpc-resume",
        "executor": "sif",
        "source_handoff": HANDOFF_FILENAME,
        "source_pipeline": handoff["source_pipeline"],
        "data_prefix_path": str(data_prefix_path),
        "max_roi_dxitem_inputs_per_forward": 500,
        "pp_num_gpus": 4,
        "attention_implementation": "flash_attention_3",
        "model_dtype": "bfloat16",
        "log_path": sibling_logical_path(log_path),
        "log_paths": [*prior_log_paths, sibling_logical_path(log_path)],
        "completed_cases": completed_cases,
        "executions": executions,
        "handoff_case_count": handoff_case_count,
        "all_handoff_cases_completed": len(recorded) == handoff_case_count,
        "run_state": "finished" if final else "in_progress",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    if final:
        output_manifest["completed_utc"] = output_manifest["updated_utc"]
    temporary = output_manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_manifest_path)


def _case_list_selection(passing_root: Path, case_list: Path) -> set[str]:
    """case_ids of a CaseList JSON that are present in the CLEE handoff."""

    path = resolve_run_path(case_list)
    if not path.is_file():
        raise ValueError(f"--case-list must be an existing file below {RUN_ROOT.resolve()}: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    raw_cases = document.get("case_list") if isinstance(document, Mapping) else document
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError(f"--case-list must contain a non-empty case_list array: {path}")
    listed: list[str] = []
    for index, item in enumerate(raw_cases):
        case_id = item.get("case_id") if isinstance(item, Mapping) else item
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"--case-list entry {index} has no string case_id: {path}")
        listed.append(case_id)
    handoff = _load_object(passing_root / HANDOFF_FILENAME, "CLEE handoff")
    handed_off = {
        str(item.get("case_id"))
        for item in handoff.get("cases", [])
        if isinstance(item, Mapping)
    }
    missing = sorted(set(listed) - handed_off)
    if missing:
        print(
            f"--case-list: {len(missing)} listed case(s) are not in {HANDOFF_FILENAME} "
            f"and are skipped (see the pipeline run_manifest.json skipped_cases): {missing}"
        )
    return set(listed) & handed_off


def _resume_selection(
    passing_root: Path, restrict_to: set[str] | None = None
) -> set[str]:
    """Handed-off cases missing from E_run_manifest.json; move aside unrecorded I files.

    With ``restrict_to``, only those case_ids are considered (and only their
    unrecorded I files are moved aside).
    """

    handoff = _load_object(passing_root / HANDOFF_FILENAME, "CLEE handoff")
    raw_cases = handoff.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("CLEE handoff must contain a case list")
    manifest_path = passing_root / OUTPUT_MANIFEST_FILENAME
    recorded: set[str] = set()
    if manifest_path.is_file():
        manifest = _load_object(manifest_path, "Existing Person E run manifest")
        recorded = {
            str(item.get("case_id"))
            for item in manifest.get("completed_cases", [])
            if isinstance(item, Mapping)
        }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pending: set[str] = set()
    for raw_case in raw_cases:
        if not isinstance(raw_case, Mapping) or not isinstance(raw_case.get("case_id"), str):
            raise ValueError("CLEE handoff contains an invalid case entry")
        case_id = raw_case["case_id"]
        if restrict_to is not None and case_id not in restrict_to:
            continue
        if case_id in recorded:
            continue
        pending.add(case_id)
        i_path = _relative_path(passing_root, raw_case.get("i_artifact"), f"case {case_id} I artifact")
        if i_path.exists():
            orphan = i_path.with_name(f"{i_path.name}.orphan-{stamp}")
            i_path.replace(orphan)
            print(f"Moved unrecorded Person E artifact aside: {orphan}")
    return pending


if __name__ == "__main__":
    main()
