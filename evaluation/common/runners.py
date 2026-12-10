from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from evaluation import METRIC_VERSION

from .artifacts import artifact_paths
from .constants import BOOTSTRAP_REPETITIONS, COVERAGE_THRESHOLDS, HIT_THRESHOLDS, RANDOM_REPETITIONS, SEED, TOP_K
from .io_utils import build_provenance, load_json, write_json
from .metric_attributes import evaluate_visual_attribute_extraction
from .metric_evidence import compare_frameworks, evaluate_evidence_pipeline
from .metric_retrieval import evaluate_retrieval_and_conditions
from .metric_text import evaluate_report_decomposition
from .reporting import write_evaluation


REPO_ROOT = Path(__file__).resolve().parents[2]


def _base_config(experiment_id: str) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "metric_version": METRIC_VERSION,
        "seed": SEED,
        "coverage_thresholds": list(COVERAGE_THRESHOLDS),
        "hit_thresholds": list(HIT_THRESHOLDS),
        "top_k": list(TOP_K),
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
    }


def run_evidence(
    *,
    experiment_id: str,
    run_root: str | Path,
    gt_bracs: str | Path,
    output_dir: str | Path,
    random_repetitions: int = RANDOM_REPETITIONS,
    comparison_dirs: Mapping[str, str | Path] | None = None,
) -> Path:
    result = evaluate_evidence_pipeline(
        experiment_id=experiment_id,
        run_root=run_root,
        bracs_reference_path=gt_bracs,
        random_repetitions=random_repetitions,
    )
    config = _base_config(experiment_id)
    config.update(
        {
            "run_root": str(Path(run_root).resolve()),
            "gt_bracs": str(Path(gt_bracs).resolve()),
            "random_repetitions": random_repetitions,
            "geometry": {"coordinate_space": "WSI level-0 pixels", "polygon_preferred": True, "xywh_fallback": True, "union_before_intersection": True},
            "top_k_score_policy": "all submitted ROIs require finite CLEE layer-0 scores; otherwise case Top-K is N/A",
            "hard_integrity_error_policy": "invalidate case and exclude from core geometry metrics",
            "random_baseline_uncertainty": "Monte Carlo SE/CI for per-case expected means; paired case bootstrap for aggregate deltas",
        }
    )
    provenance = build_provenance(
        repo=REPO_ROOT,
        source_paths={"gt_bracs": gt_bracs},
        artifact_paths=artifact_paths(run_root),
    )
    output = write_evaluation(output_dir, result, config=config, provenance=provenance)
    if comparison_dirs:
        directories = {experiment_id: output, **comparison_dirs}
        write_json(output / "framework_comparison.json", compare_frameworks(directories, BOOTSTRAP_REPETITIONS))
    return output


def run_exp4(
    *,
    run_roots: Mapping[int, str | Path],
    mapping_table: str | Path,
    criteria_reference: str | Path,
    judgments: str | Path,
    output_dir: str | Path,
    accept_unverified_judgments: bool = False,
) -> Path:
    result = evaluate_retrieval_and_conditions(
        run_roots, mapping_table, criteria_reference, judgments,
        accept_unverified_judgments=accept_unverified_judgments,
    )
    result.setdefault("per_case", result.get("per_query", []))
    result.setdefault("per_roi", result.get("per_chunk_judgment", []))
    result.setdefault("per_class", result.get("condition_per_query", []))
    config = _base_config("Exp-4")
    config.update({
        "run_roots": {str(k): str(Path(v).resolve()) for k, v in run_roots.items()},
        "judgment_join": ["query_key+document_sha256", "query_key+content_only_sha256"],
        "missing_judgment_policy": "N/A; never grade 0",
        "content_metric_release_gate": (
            "all retrieval queries judged; human_verified and K3/K5/K7 union-pool checks WAIVED by --accept-unverified-judgments"
            if accept_unverified_judgments
            else "all retrieval queries judged + human_verified + verified K3/K5/K7 union pool"
        ),
        "accept_unverified_judgments": accept_unverified_judgments,
        "stage_status_policy": "evaluate retrieval F independently from generation G",
    })
    artifacts = [path for root in run_roots.values() for path in artifact_paths(root)]
    provenance = build_provenance(
        repo=REPO_ROOT,
        source_paths={"mapping_table": mapping_table, "criteria_reference": criteria_reference, "retrieval_judgments": judgments},
        artifact_paths=artifacts,
    )
    return write_evaluation(output_dir, result, config=config, provenance=provenance)


def run_exp5(
    *, run_root: str | Path, report_reference: str | Path, mapping_table: str | Path, output_dir: str | Path
) -> Path:
    result = evaluate_report_decomposition(run_root, report_reference, mapping_table)
    result.setdefault("per_class", result.get("per_dxitem", []))
    config = _base_config("Exp-5")
    config.update({
        "run_root": str(Path(run_root).resolve()),
        "normalization": "NFKC+casefold+whitespace+punctuation+deterministic unit conversion",
        "semantic_model_matching": False,
        "production_scope": ["Histologic_Type"],
        "all_reference_dxitems_policy": "delivery coverage diagnostics, not formal production scope",
        "numeric_matching": "independent one-to-one occurrence pairing using DxItem and non-numeric identifiers",
    })
    provenance = build_provenance(
        repo=REPO_ROOT,
        source_paths={"report_reference": report_reference, "mapping_table": mapping_table},
        artifact_paths=artifact_paths(run_root),
    )
    return write_evaluation(output_dir, result, config=config, provenance=provenance)


def run_exp6(
    *,
    golden_run_root: str | Path,
    bracs_run_root: str | Path,
    golden_reference: str | Path,
    bracs_reference: str | Path,
    label_map: str | Path | None = None,
    output_dir: str | Path,
) -> Path:
    result = evaluate_visual_attribute_extraction(
        golden_run_root=golden_run_root,
        bracs_run_root=bracs_run_root,
        golden_reference_path=golden_reference,
        bracs_reference_path=bracs_reference,
        label_map_path=label_map,
    )
    result.setdefault("per_roi", result.get("per_image_attribute", []))
    result.setdefault("per_class", result.get("per_attribute", []))
    config = _base_config("Exp-6")
    config.update({
        "golden_run_root": str(Path(golden_run_root).resolve()),
        "bracs_run_root": str(Path(bracs_run_root).resolve()),
        "sparse_gt_policy": "unobserved is not negative",
        "bracs_metric_name": "pseudo-label agreement",
        "bracs_unable_to_confirm_policy": "reference_unverified; excluded from primary agreement denominator",
        "consensus_metric_semantics": "consensus_any_hit; consensus_top1 is N/A without ranking",
    })
    provenance = build_provenance(
        repo=REPO_ROOT,
        source_paths={"golden_reference": golden_reference, "bracs_reference": bracs_reference, "label_map": label_map},
        artifact_paths=[*artifact_paths(golden_run_root), *artifact_paths(bracs_run_root)],
    )
    return write_evaluation(output_dir, result, config=config, provenance=provenance)



def run_exp7(
    *,
    run_roots: Mapping[str, str | Path],
    gt_bracs: str | Path,
    output_dir: str | Path,
) -> Path:
    from .metric_policy import POLICY_DESCRIPTIONS, SCORE_THRESHOLDS, evaluate_policy_sensitivity

    result = evaluate_policy_sensitivity(
        run_roots=run_roots, bracs_reference_path=gt_bracs, bootstrap_repetitions=BOOTSTRAP_REPETITIONS
    )
    config = _base_config("Exp-7")
    config.update({
        "run_roots": {name: str(Path(root).resolve()) for name, root in run_roots.items()},
        "gt_bracs": str(Path(gt_bracs).resolve()),
        "policies": POLICY_DESCRIPTIONS,
        "score_thresholds": list(SCORE_THRESHOLDS),
        "inputs": "D, E, J, G (+H for production parity) of finished Exp-1/Exp-2 runs; CLEE is not re-run",
        "eligibility_rules": "identical to production matching: mapped criteria, stain in referenceWSI (empty = all), J status extracted; OR over target-DxPair queries",
    })
    provenance = build_provenance(
        repo=REPO_ROOT,
        source_paths={"gt_bracs": gt_bracs},
        artifact_paths=[path for root in run_roots.values() for path in artifact_paths(root)],
    )
    return write_evaluation(output_dir, result, config=config, provenance=provenance)


def run_exp8(
    *,
    replicates: Mapping[str, str | Path],
    mpp_variants: Mapping[str, str | Path],
    baseline_variant: str | None,
    golden_reference: str | Path,
    bracs_reference: str | Path,
    bracs_run_root: str | Path,
    label_map: str | Path | None = None,
    output_dir: str | Path,
) -> Path:
    from .metric_robustness import evaluate_robustness

    result = evaluate_robustness(
        replicates=replicates,
        mpp_variants=mpp_variants,
        baseline_variant=baseline_variant,
        golden_reference=golden_reference,
        bracs_reference=bracs_reference,
        bracs_run_root=bracs_run_root,
        label_map=label_map,
        bootstrap_repetitions=BOOTSTRAP_REPETITIONS,
    )
    config = {
        "experiment_id": "Exp-8",
        "metric_version": METRIC_VERSION,
        "seed": SEED,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "replicates": {name: str(Path(root).resolve()) for name, root in replicates.items()},
        "mpp_variants": {name: str(Path(root).resolve()) for name, root in mpp_variants.items()},
        "baseline_variant": baseline_variant,
        "bracs_run_root_for_shared_loader": str(Path(bracs_run_root).resolve()),
        "replicate_agreement": "per ROI x attribute: sorted final label set equality, top-1 option equality, max |score diff| over options",
        "mpp_robustness": "Exp-6 D metrics per golden variant; paired image-macro bootstrap vs baseline variant",
    }
    artifacts = [
        path
        for root in [*replicates.values(), *mpp_variants.values()]
        for path in Path(root).rglob("J_attributes.json")
    ]
    provenance = build_provenance(
        repo=REPO_ROOT,
        source_paths={"golden_reference": golden_reference, "bracs_reference": bracs_reference, "label_map": label_map},
        artifact_paths=artifacts,
    )
    return write_evaluation(output_dir, result, config=config, provenance=provenance)


def run_exp9(*, run_roots: Mapping[str, str | Path], output_dir: str | Path) -> Path:
    from .metric_cost import evaluate_cost_and_failures

    result = evaluate_cost_and_failures(run_roots)
    config = {
        "experiment_id": "Exp-9",
        "metric_version": METRIC_VERSION,
        "run_roots": {name: str(Path(root).resolve()) for name, root in run_roots.items()},
        "sources": "run_manifest.json (+ E_run_manifest.json when present); no artifact is recomputed",
        "timing_semantics": "per-stage elapsed_seconds as recorded by the runner (includes container start and model load)",
    }
    manifests = [
        Path(root) / name for root in run_roots.values() for name in ("run_manifest.json", "E_run_manifest.json")
        if (Path(root) / name).is_file()
    ]
    provenance = build_provenance(repo=REPO_ROOT, source_paths={}, artifact_paths=manifests)
    return write_evaluation(output_dir, result, config=config, provenance=provenance)
