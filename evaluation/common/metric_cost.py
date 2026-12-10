"""Exp-9: per-stage runtime cost and case-level completion/failure accounting from run manifests."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from .io_utils import load_json, metric_record
from .statistics import percentiles


def _execution_records(manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    for key in ("executions", "component_executions"):
        value = manifest.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, Mapping)]
    return []


def _case_ids(items: Any) -> list[str]:
    return [str(item.get("case_id")) for item in items or [] if isinstance(item, Mapping)]


def evaluate_cost_and_failures(run_roots: Mapping[str, str | Path]) -> dict[str, Any]:
    per_case: list[dict[str, Any]] = []
    per_stage: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    errors: list[dict[str, Any]] = []
    details: dict[str, Any] = {}

    for run_name, raw_root in run_roots.items():
        root = Path(raw_root)
        manifest_path = root / "run_manifest.json"
        if not manifest_path.is_file():
            errors.append({"run": run_name, "status": "missing_manifest", "path": str(manifest_path)})
            continue
        manifest = load_json(manifest_path)
        records = list(_execution_records(manifest))
        completed = _case_ids(manifest.get("completed_cases"))
        passed = _case_ids(manifest.get("passed_cases"))
        skipped_items = [item for item in manifest.get("skipped_cases", []) or [] if isinstance(item, Mapping)]
        skipped = _case_ids(skipped_items)

        e_manifest_path = root / "E_run_manifest.json"
        hpc_completed: set[str] = set()
        e_info: dict[str, Any] = {"present": e_manifest_path.is_file()}
        if e_manifest_path.is_file():
            e_manifest = load_json(e_manifest_path)
            records.extend({**item, "stage": item.get("stage", "clee"), "source": "E_run_manifest"} for item in _execution_records(e_manifest))
            hpc_completed = set(_case_ids(e_manifest.get("completed_cases")))
            e_info.update({
                "executor": e_manifest.get("executor"),
                "max_roi_dxitem_inputs_per_forward": e_manifest.get("max_roi_dxitem_inputs_per_forward"),
                "pp_num_gpus": e_manifest.get("pp_num_gpus"),
                "attention_implementation": e_manifest.get("attention_implementation"),
                "run_state": e_manifest.get("run_state", "legacy_manifest_without_run_state"),
                "all_handoff_cases_completed": e_manifest.get("all_handoff_cases_completed"),
            })

        # Exp-6 style (D-only) manifests record per-case elapsed directly.
        if not records and manifest.get("pipeline") == "person-d-visual-attribute-extraction-only":
            records = [
                {"stage": "visual_attribute_extraction", "case_id": f"{item.get('input_namespace')}/{item.get('case_id')}",
                 "elapsed_seconds": item.get("elapsed_seconds"), "execution_status": "executed", "roi_count": item.get("roi_count")}
                for item in manifest.get("completed_cases", []) if isinstance(item, Mapping)
            ]
            completed = [record["case_id"] for record in records]

        status_by_case: dict[str, str] = {}
        for case_id in completed:
            status_by_case[case_id] = "completed"
        for case_id in passed:
            status_by_case[case_id] = "completed_with_hpc_clee" if case_id in hpc_completed else "passed_to_hpc_pending"
        for case_id in skipped:
            status_by_case[case_id] = "skipped"

        stage_times: dict[str, list[float]] = defaultdict(list)
        stage_status: dict[str, Counter] = defaultdict(Counter)
        case_time: dict[str, float] = defaultdict(float)
        for record in records:
            stage = str(record.get("stage"))
            status = str(record.get("execution_status") or "unknown")
            stage_status[stage][status] += 1
            elapsed = record.get("elapsed_seconds")
            if isinstance(elapsed, (int, float)) and status == "executed":
                stage_times[stage].append(float(elapsed))
                case_time[str(record.get("case_id"))] += float(elapsed)
        images = sorted({str(record.get("image")) for record in records if record.get("image")})
        for stage, values in sorted(stage_times.items()):
            per_stage.append({
                "run": run_name, "stage": stage, "n_executed": len(values),
                "status_counts": dict(stage_status[stage]),
                "total_seconds": sum(values), **{f"seconds_{key}": value for key, value in percentiles(values).items()},
            })
        for stage, counter in stage_status.items():
            if stage not in stage_times:
                per_stage.append({"run": run_name, "stage": stage, "n_executed": 0, "status_counts": dict(counter), "total_seconds": 0.0})
        skip_reasons = Counter(
            f"{item.get('failed_stage', 'unknown')}:{item.get('error_type') or item.get('reason') or 'unspecified'}"
            for item in skipped_items
        )
        for case_id, status in sorted(status_by_case.items()):
            per_case.append({"run": run_name, "case_id": case_id, "status": status, "recorded_stage_seconds": case_time.get(case_id)})

        n_cases = len(status_by_case)
        n_ok = sum(status in {"completed", "completed_with_hpc_clee"} for status in status_by_case.values())
        metrics[f"{run_name}.case_completion_rate"] = metric_record(
            f"{run_name}.case_completion_rate", n_ok / n_cases if n_cases else None, aggregation="case",
            numerator=n_ok, denominator=n_cases, eligible_n=n_cases, total_n=n_cases, null_reason="no_cases_in_manifest")
        metrics[f"{run_name}.skipped_cases"] = metric_record(
            f"{run_name}.skipped_cases", len(skipped), aggregation="count", unit="count", total_n=n_cases)
        metrics[f"{run_name}.pending_hpc_cases"] = metric_record(
            f"{run_name}.pending_hpc_cases", sum(status == "passed_to_hpc_pending" for status in status_by_case.values()),
            aggregation="count", unit="count", total_n=n_cases)
        total_seconds = sum(sum(values) for values in stage_times.values())
        metrics[f"{run_name}.recorded_stage_seconds_total"] = metric_record(
            f"{run_name}.recorded_stage_seconds_total", total_seconds, aggregation="sum", unit="seconds", total_n=n_cases)
        per_case_seconds = [value for value in case_time.values()]
        metrics[f"{run_name}.recorded_stage_seconds_per_case_median"] = metric_record(
            f"{run_name}.recorded_stage_seconds_per_case_median", percentiles(per_case_seconds).get("median"),
            aggregation="case_median", unit="seconds", eligible_n=len(per_case_seconds), total_n=n_cases, null_reason="no_timed_cases")
        details[run_name] = {
            "pipeline": manifest.get("pipeline", "full_or_legacy"),
            "profile": manifest.get("profile"),
            "executor": manifest.get("executor"),
            "images": images,
            "skip_reasons": dict(skip_reasons),
            "hpc_e_manifest": e_info,
            "load_interest_pattern_path": manifest.get("load_interest_pattern_path"),
            "load_visual_attribute_path": manifest.get("load_visual_attribute_path"),
            "clee_configuration": manifest.get("clee_configuration"),
            "wall_seconds": manifest.get("wall_seconds"),
        }

    return {
        "summary": {
            "experiment_id": "Exp-9",
            "cohort": {"expected_case_count": None, "observed_case_count": len(per_case)},
            "metrics": metrics,
            "status_counts": dict(Counter(f"{row['run']}|{row['status']}" for row in per_case)),
        },
        "per_case": per_case,
        "per_class": per_stage,
        "metric_details": details,
        "errors": errors,
    }
