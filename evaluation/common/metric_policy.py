"""Exp-7: offline Person D matching-policy sensitivity (G only, no CLEE).

Every policy is applied to the *same* J (extracted visual attributes) and G
(conditions) artifacts of a finished Exp-1/Exp-2 run, so differences between
policies are caused by the selection rule alone.  The production policy is
recomputed with the production implementation and must reproduce the H
artifact exactly; any mismatch invalidates the case.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping

from components.person_d.matching_filter import POLICY as PRODUCTION_POLICY
from components.person_d.matching_filter import evaluate_condition_hits, load_null_options

from .artifacts import case_directories, dx_pair_id, is_selected, load_artifact, roi_index
from .constants import COVERAGE_THRESHOLDS, FIVE_CLASSES, SEVEN_CLASSES
from .gt_loaders import load_bracs
from .io_utils import metric_record
from .metric_evidence import (
    _other_mean,
    _prediction_geometries,
    _reference_geometries,
    _reference_measurements,
    _target_mean,
)
from .statistics import bootstrap_mean, finite_mean, paired_bootstrap

MATCHING_STAGE = "visual_attributes_matching_filter"
POSITIVE = frozenset({"Must_True", "High_Possibly_True", "Low_Possibly_True"})
SCORE_THRESHOLDS = tuple(round(0.1 * step, 1) for step in range(0, 11))


def _labels(observed: Mapping[str, Any], category: str, feature: str) -> set[str]:
    raw = observed.get(category, {}).get(feature, [])
    return set(raw if isinstance(raw, list) else [raw])


def _strict_must(observed: Mapping[str, Any], criteria: Mapping[str, Any]) -> bool:
    """person_d 2.3.0: every Must_True present and no Must_False present."""

    for category, features in criteria["visualAttrs"].items():
        for feature, definition in features.items():
            present = _labels(observed, category, feature)
            for option, condition in definition["conditions"].items():
                if condition == "Must_True" and option not in present:
                    return False
                if condition == "Must_False" and option in present:
                    return False
    return True


_NULL_OPTIONS_CACHE: dict[str, Any] = {}


def production_null_options() -> tuple[dict[str, Any], dict[str, Any]]:
    """Null options named by the production Person D config (hash-checked)."""

    if not _NULL_OPTIONS_CACHE:
        import json

        config_path = Path(__file__).resolve().parents[2] / "components/person_d/configs/native.json"
        matching = json.loads(config_path.read_text(encoding="utf-8"))["matching"]
        null_options, provenance = load_null_options(matching)
        _NULL_OPTIONS_CACHE.update({"null_options": null_options, "provenance": provenance})
    return _NULL_OPTIONS_CACHE["null_options"], _NULL_OPTIONS_CACHE["provenance"]


def production_normal_options() -> dict[str, dict[str, list[str]]]:
    """``normal`` lists from the same hash-checked null-options reference."""

    if "normal_options" not in _NULL_OPTIONS_CACHE:
        import json

        from contracts.paths import resolve_person_reference_path

        provenance = production_null_options()[1]
        document = json.loads(
            resolve_person_reference_path("person_d", provenance["path"]).read_text(encoding="utf-8")
        )
        _NULL_OPTIONS_CACHE["normal_options"] = {
            category: {feature: list(definition["normal"]) for feature, definition in features.items()}
            for category, features in document["visualAttrs"].items()
        }
    return _NULL_OPTIONS_CACHE["normal_options"]


def _positive_non_normal(observed: Mapping[str, Any], criteria: Mapping[str, Any]) -> bool:
    """(b) every normal option (not only null options) is non-selecting; Normal(N) exempt."""

    return bool(evaluate_condition_hits(observed, criteria, production_normal_options())["selected"])


def _tiered_normal(observed: Mapping[str, Any], criteria: Mapping[str, Any]) -> bool:
    """(c) non-normal positive hit selects; a normal non-null option selects only via
    Must_True/High_Possibly_True (Low_Possibly_True does not); null options never; Normal(N) exempt."""

    from components.person_d.matching_filter import is_null_exempt

    if is_null_exempt(criteria):
        return bool(evaluate_condition_hits(observed, criteria)["selected"])
    nulls = production_null_options()[0]
    normals = production_normal_options()
    for category, features in criteria["visualAttrs"].items():
        for feature, definition in features.items():
            for option in dict.fromkeys(_labels(observed, category, feature)):
                condition = definition["conditions"].get(option)
                if condition not in POSITIVE:
                    continue
                if option in nulls.get(category, {}).get(feature, []):
                    continue
                if option in normals.get(category, {}).get(feature, []):
                    if condition in {"Must_True", "High_Possibly_True"}:
                        return True
                    continue
                return True
    return False


def _production(observed: Mapping[str, Any], criteria: Mapping[str, Any]) -> bool:
    return bool(evaluate_condition_hits(observed, criteria, production_null_options()[0])["selected"])


def _positive_without_must_false(observed: Mapping[str, Any], criteria: Mapping[str, Any]) -> bool:
    hits = evaluate_condition_hits(observed, criteria)
    return hits["n_positive_hits"] >= 1 and hits["n_must_false_hits"] == 0


POLICIES: dict[str, Callable[[Mapping[str, Any], Mapping[str, Any]], bool]] = {
    PRODUCTION_POLICY: _production,
    "positive_non_normal_condition_hit": _positive_non_normal,
    "tiered_normal_condition_hit": _tiered_normal,
    "any_positive_condition_hit": lambda observed, criteria: bool(evaluate_condition_hits(observed, criteria)["selected"]),
    "positive_hit_and_no_must_false": _positive_without_must_false,
    "strict_must_true_and_must_false": _strict_must,
    "no_filter": lambda observed, criteria: True,
}
POLICY_DESCRIPTIONS = {
    PRODUCTION_POLICY: "production (person_d >= 2.4.0): a Must_True/High/Low_Possibly_True hit on a non-null option; null (exclusion-type) option hits count only for Normal(N) criteria; Must_False never vetoes",
    "positive_non_normal_condition_hit": "candidate (b): a positive hit on a non-normal option (every meta `normal` option is non-selecting); Normal(N) exempt",
    "tiered_normal_condition_hit": "candidate (c): non-normal positive hit, or Must_True/High_Possibly_True hit on a normal non-null option; LPT on normal and any null option do not select; Normal(N) exempt",
    "any_positive_condition_hit": "person_d 2.3.1-2.3.2: any positive label hit (null options included); Must_False never vetoes",
    "positive_hit_and_no_must_false": "ablation: any positive hit (null options included) AND no Must_False hit",
    "strict_must_true_and_must_false": "person_d 2.3.0: all Must_True present AND no Must_False present",
    "no_filter": "control: every eligible extracted ROI passes (G = eligible F)",
}


def _target_queries(g_artifact: Mapping[str, Any], target_dx_id: str | None) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    case = g_artifact["payload"]["case_list"][0]
    result = []
    for record in case["structured_report"]["DxItems"].values():
        records = record if isinstance(record, list) else [record]
        for item in records:
            if not isinstance(item, Mapping):
                continue
            for query in item.get("visualAttrQueries", []) or []:
                if target_dx_id is None or query.get("dx_pair_id") == target_dx_id:
                    result.append((dict(item), dict(query)))
    return result


def _policy_selection(
    *,
    rois: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]],
    queries: list[tuple[dict[str, Any], dict[str, Any]]],
) -> tuple[dict[str, set[str]], dict[str, dict[str, float]], Counter]:
    """Return selected ROI ids per policy (OR over queries) and per-ROI production score."""

    selected: dict[str, set[str]] = {name: set() for name in POLICIES}
    scores: dict[str, dict[str, float]] = defaultdict(dict)
    eligibility: Counter = Counter()
    for record, query in queries:
        references = set(record.get("referenceWSI") or [])
        for roi_id, (stain, roi) in rois.items():
            if query.get("criteria_status") != "mapped":
                eligibility["diagnostic_criteria_unmapped"] += 1
                continue
            if references and stain.get("stain_id") not in references:
                eligibility["outside_reference_wsi"] += 1
                continue
            if roi.get("visualAttrs_info", {}).get("status") != "extracted":
                eligibility["visual_attributes_not_extracted"] += 1
                continue
            eligibility["eligible"] += 1
            observed = roi.get("visualAttrs", {})
            criteria = query["diagnosticCriteria"]
            for name, rule in POLICIES.items():
                if rule(observed, criteria):
                    selected[name].add(roi_id)
            hits = evaluate_condition_hits(observed, criteria, production_null_options()[0])
            if hits["selected"]:
                scores[roi_id][query["query_id"]] = float(hits["score"])
    best_score = {roi_id: max(values.values()) for roi_id, values in scores.items()}
    return selected, {"production_score": best_score}, eligibility


def _g_metrics(
    *,
    f_ids: set[str],
    g_ids: set[str],
    references: list,
    predictions: Mapping[str, Any],
    case_class: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    measurements = _reference_measurements(references, {"F": f_ids, "G": g_ids}, predictions)
    coverage_f = _target_mean(measurements, case_class, "coverage_f") or 0.0
    coverage_g = _target_mean(measurements, case_class, "coverage_g") or 0.0
    has_other = any(item["reference_class"] != case_class for item in measurements)
    other_f = _other_mean(measurements, case_class, "coverage_f") or 0.0
    other_g = _other_mean(measurements, case_class, "coverage_g") or 0.0
    cer_target = coverage_g / coverage_f if coverage_f else None
    cer_other = other_g / other_f if (has_other and other_f) else None
    row: dict[str, Any] = {
        "n_f": len(f_ids),
        "n_g": len(g_ids),
        "candidate_retention_g": len(g_ids) / len(f_ids) if f_ids else None,
        "empty_g": int(bool(f_ids) and not g_ids),
        "coverage_f_target": coverage_f,
        "coverage_g_target": coverage_g,
        "cer_g_given_f_target": cer_target,
        "cer_g_given_f_other": cer_other,
        "selectivity_delta_paired": (cer_target - cer_other) if cer_target is not None and cer_other is not None else None,
        "g_status": "upstream_unreachable" if not coverage_f else ("empty_prediction" if not g_ids else "evaluated"),
    }
    for threshold in COVERAGE_THRESHOLDS:
        reachable = [item for item in measurements if item["reference_class"] == case_class and item["coverage_f"] >= threshold]
        row[f"g_reference_hit_retention_{threshold}"] = (
            finite_mean(int(item["coverage_g"] >= threshold) for item in reachable) if reachable else None
        )
        row[f"n_f_reachable_target_{threshold}"] = len(reachable)
        row[f"n_g_retained_target_{threshold}"] = sum(int(item["coverage_g"] >= threshold) for item in reachable)
    return row, measurements


def evaluate_policy_sensitivity(
    *,
    run_roots: Mapping[str, str | Path],
    bracs_reference_path: str | Path,
    bootstrap_repetitions: int = 5000,
) -> dict[str, Any]:
    bracs = load_bracs(bracs_reference_path)
    per_case: list[dict[str, Any]] = []
    per_reference: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    parity: dict[str, dict[str, int]] = {}
    eligibility_by_run: dict[str, dict[str, int]] = {}

    for run_name, run_root in run_roots.items():
        dirs = case_directories(run_root)
        parity[run_name] = {"cases_checked": 0, "cases_mismatched": 0}
        eligibility_total: Counter = Counter()
        for case_id, gt_case in sorted(bracs.items()):
            base = {"run": run_name, "case_id": case_id, "class": gt_case.case_class}
            case_dir = dirs.get(case_id)
            g_path = None
            if case_dir is not None:
                g_path = next((case_dir / name for name in ("G_queries.json", "G_static_queries.json") if (case_dir / name).is_file()), None)
            if case_dir is None or g_path is None or not (case_dir / "J_attributes.json").is_file():
                for policy in POLICIES:
                    per_case.append({**base, "policy": policy, "status": "failed", "failure_reason": "missing_D_E_J_or_G_artifact"})
                continue
            try:
                d_artifact = load_artifact(case_dir / "D_dx_pairs.json", "D.DxPairs")
                e_artifact = load_artifact(case_dir / "E_rois.json", "E.ROIs")
                j_artifact = load_artifact(case_dir / "J_attributes.json", "J.VisualAttributes")
                g_artifact = load_artifact(g_path, "G.VisualAttributeQueries")
                h_path = case_dir / "H_matches.json"
                h_artifact = load_artifact(h_path, "H.MatchedROIs") if h_path.is_file() else None
            except Exception as exc:  # noqa: BLE001 - recorded as invalid artifact
                errors.append({"run": run_name, "case_id": case_id, "status": "invalid_artifact", "reason": str(exc)})
                for policy in POLICIES:
                    per_case.append({**base, "policy": policy, "status": "invalid_artifact", "failure_reason": str(exc)})
                continue

            target_dx_id = dx_pair_id(d_artifact)
            e_index = roi_index(e_artifact)
            j_index = roi_index(j_artifact)
            f_ids = set(e_index)
            if set(j_index) != f_ids:
                reason = "J ROI identity differs from E"
                errors.append({"run": run_name, "case_id": case_id, "status": "invalid_artifact", "reason": reason})
                for policy in POLICIES:
                    per_case.append({**base, "policy": policy, "status": "invalid_artifact", "failure_reason": reason})
                continue
            queries = _target_queries(g_artifact, target_dx_id)
            selected, score_maps, eligibility = _policy_selection(rois=j_index, queries=queries)
            eligibility_total.update(eligibility)

            if h_artifact is not None:
                h_index = roi_index(h_artifact)
                recorded = {roi_id for roi_id, (_, roi) in h_index.items() if is_selected(roi, MATCHING_STAGE, target_dx_id)}
                parity[run_name]["cases_checked"] += 1
                if recorded != selected[PRODUCTION_POLICY]:
                    parity[run_name]["cases_mismatched"] += 1
                    errors.append({
                        "run": run_name, "case_id": case_id, "status": "invalid_artifact", "severity": "hard",
                        "reason": "production policy recomputation differs from H",
                        "only_in_h": sorted(recorded - selected[PRODUCTION_POLICY])[:20],
                        "only_in_recomputation": sorted(selected[PRODUCTION_POLICY] - recorded)[:20],
                    })
                    for policy in POLICIES:
                        per_case.append({**base, "policy": policy, "status": "invalid_artifact", "failure_reason": "h_parity_mismatch"})
                    continue

            predictions, geometry_errors = _prediction_geometries(e_artifact)
            errors.extend({"run": run_name, "case_id": case_id, "severity": "warning", **item} for item in geometry_errors)
            references, reference_errors = _reference_geometries(gt_case)
            errors.extend({"run": run_name, "severity": "warning", **item} for item in reference_errors)
            if not any(item.reference.roi_class == gt_case.case_class for item in references):
                for policy in POLICIES:
                    per_case.append({**base, "policy": policy, "status": "no_gt", "failure_reason": "no_valid_target_reference_geometry"})
                continue

            n_queries = len(queries)
            n_unmapped = sum(query.get("criteria_status") != "mapped" for _, query in queries)
            for policy in POLICIES:
                row, measurements = _g_metrics(
                    f_ids=f_ids, g_ids=selected[policy], references=references,
                    predictions=predictions, case_class=gt_case.case_class,
                )
                per_case.append({**base, "policy": policy, "status": "evaluated", "n_target_queries": n_queries, "n_unmapped_queries": n_unmapped, **row})
                for item in measurements:
                    per_reference.append({"run": run_name, "policy": policy, "case_id": case_id, "case_class": gt_case.case_class, **item})

            production_scores = score_maps["production_score"]
            for threshold in SCORE_THRESHOLDS:
                g_ids = {roi_id for roi_id, score in production_scores.items() if score >= threshold}
                row, _ = _g_metrics(f_ids=f_ids, g_ids=g_ids, references=references, predictions=predictions, case_class=gt_case.case_class)
                curves.append({"run": run_name, "case_id": case_id, "class": gt_case.case_class, "score_threshold": threshold,
                               "candidate_retention_g": row["candidate_retention_g"], "cer_g_given_f_target": row["cer_g_given_f_target"],
                               "cer_g_given_f_other": row["cer_g_given_f_other"]})
        eligibility_by_run[run_name] = dict(eligibility_total)

    metrics = _aggregate(per_case, per_reference, bootstrap_repetitions)
    curve_summary = _curve_summary(curves)
    per_class = _per_class(per_case)
    status_counts = Counter(f"{row['run']}|{row['policy']}|{row['status']}" for row in per_case)
    return {
        "summary": {
            "experiment_id": "Exp-7",
            "cohort": {"expected_case_count": len(bracs), "observed_case_count": len({(r['run'], r['case_id']) for r in per_case}) // max(len(run_roots), 1)},
            "metrics": metrics,
            "status_counts": dict(status_counts),
            "production_policy": PRODUCTION_POLICY,
            "production_null_options_sha256": production_null_options()[1]["sha256"],
            "policies": POLICY_DESCRIPTIONS,
            "h_parity": parity,
        },
        "per_case": per_case,
        "per_roi": per_reference,
        "per_class": per_class,
        "metric_details": {
            "score_threshold_curve": curve_summary,
            "score_definition": "production score = n_positive_hits / n_observed_labels, max over target queries; curve keeps ROIs with n_positive_hits>=1 and score>=threshold (offline description, not production selection)",
            "eligibility_events_by_run": eligibility_by_run,
            "h_parity": parity,
        },
        "errors": errors,
    }


def _aggregate(per_case: list[dict[str, Any]], per_reference: list[dict[str, Any]], repetitions: int) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    runs = sorted({row["run"] for row in per_case})
    fields = {
        "candidate_retention": ("candidate_retention_g", "fraction"),
        "empty_g_rate": ("empty_g", "fraction"),
        "target_cer_given_f": ("cer_g_given_f_target", "fraction"),
        "other_cer_given_f": ("cer_g_given_f_other", "fraction"),
        "selectivity_delta_paired": ("selectivity_delta_paired", "difference"),
    }
    for run in runs:
        rows_by_policy = {policy: [row for row in per_case if row["run"] == run and row["policy"] == policy] for policy in POLICIES}
        for policy, rows in rows_by_policy.items():
            evaluated = [row for row in rows if row.get("status") == "evaluated"]
            for short, (field, unit) in fields.items():
                name = f"{run}.{policy}.{short}"
                boot = bootstrap_mean((row.get(field) for row in evaluated), repetitions=repetitions)
                ci = boot.get("ci_95") or [None, None]
                metrics[name] = metric_record(
                    name, boot.get("value"), aggregation="case_macro", unit=unit,
                    eligible_n=boot.get("eligible_n"), total_n=len(rows), null_reason="no_eligible_cases",
                    ci_low=ci[0], ci_high=ci[1],
                )
            refs = [row for row in per_reference if row["run"] == run and row["policy"] == policy and row["reference_class"] == row["case_class"]]
            for threshold in COVERAGE_THRESHOLDS:
                reachable = [row for row in refs if row["coverage_f"] >= threshold]
                retained = sum(row["coverage_g"] >= threshold for row in reachable)
                name = f"{run}.{policy}.target_reference_hit_retention_{str(threshold).replace('.', '_')}_reference_micro"
                metrics[name] = metric_record(
                    name, retained / len(reachable) if reachable else None, aggregation="target_reference_roi_micro",
                    numerator=retained, denominator=len(reachable), eligible_n=len(reachable), total_n=len(refs),
                    null_reason="no_f_reachable_target_reference",
                )
            pooled_f = sum(row["coverage_f"] for row in refs)
            pooled_g = sum(row["coverage_g"] for row in refs)
            name = f"{run}.{policy}.pooled_target_cer_given_f"
            metrics[name] = metric_record(
                name, pooled_g / pooled_f if pooled_f else None, aggregation="target_reference_pooled",
                numerator=pooled_g, denominator=pooled_f, eligible_n=len(refs), total_n=len(refs), null_reason="no_f_coverage",
            )
        production = {row["case_id"]: row for row in rows_by_policy[PRODUCTION_POLICY] if row.get("status") == "evaluated"}
        for policy, rows in rows_by_policy.items():
            if policy == PRODUCTION_POLICY:
                continue
            other = {row["case_id"]: row for row in rows if row.get("status") == "evaluated"}
            for short in ("candidate_retention", "target_cer_given_f"):
                field = fields[short][0]
                result = paired_bootstrap(
                    {case: row.get(field) for case, row in other.items()},
                    {case: row.get(field) for case, row in production.items()},
                    repetitions=repetitions,
                )
                ci = result.get("ci_95") or [None, None]
                name = f"{run}.{policy}_minus_production.{short}"
                metrics[name] = metric_record(
                    name, result.get("delta"), aggregation="paired_case_macro_difference", unit="difference",
                    eligible_n=result.get("paired_n"), total_n=len(rows), null_reason=result.get("null_reason"),
                    ci_low=ci[0], ci_high=ci[1],
                )
    return metrics


def _curve_summary(curves: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in curves:
        grouped[(row["run"], row["score_threshold"])].append(row)
    result = []
    for (run, threshold), rows in sorted(grouped.items()):
        result.append({
            "run": run,
            "score_threshold": threshold,
            "n_cases": len(rows),
            "candidate_retention_case_macro": finite_mean(row["candidate_retention_g"] for row in rows),
            "target_cer_case_macro": finite_mean(row["cer_g_given_f_target"] for row in rows),
            "other_cer_case_macro": finite_mean(row["cer_g_given_f_other"] for row in rows),
        })
    return result


def _per_class(per_case: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_case:
        if row.get("status") != "evaluated":
            continue
        groups[(row["run"], row["policy"], row["class"])].append(row)
        if row["class"] in FIVE_CLASSES:
            groups[(row["run"], row["policy"], "five_class")].append(row)
        groups[(row["run"], row["policy"], "seven_class")].append(row)
    order = {name: index for index, name in enumerate((*SEVEN_CLASSES, "five_class", "seven_class"))}
    for (run, policy, klass), items in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1], order.get(item[0][2], 99))):
        rows.append({
            "run": run, "policy": policy, "class": klass, "n_cases": len(items),
            "candidate_retention": finite_mean(row.get("candidate_retention_g") for row in items),
            "empty_g_rate": finite_mean(row.get("empty_g") for row in items),
            "target_cer_given_f": finite_mean(row.get("cer_g_given_f_target") for row in items),
            "other_cer_given_f": finite_mean(row.get("cer_g_given_f_other") for row in items),
            "selectivity_delta_paired": finite_mean(row.get("selectivity_delta_paired") for row in items),
        })
    return rows
