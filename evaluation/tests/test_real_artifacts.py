from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from evaluation.common.artifacts import identity_set_hash, load_artifact
from evaluation.common.metric_attributes import evaluate_visual_attribute_extraction
from evaluation.common.metric_retrieval import evaluate_retrieval_and_conditions

REPO = Path(__file__).resolve().parents[2]
LAB = REPO.parent
RUN = LAB / "run/output"
ANALYSIS = LAB / "analysis"


@pytest.mark.parametrize("experiment", (1, 2, 3))
def test_hpc_manifest_has_complete_69_case_cohort(experiment: int) -> None:
    root = RUN / f"pipeline-for-hpc_exp{experiment}"
    if not (root / "E_run_manifest.json").is_file():
        pytest.skip(f"HPC CLEE not yet run for {root.name} (E_run_manifest.json missing)")
    upstream = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    hpc = json.loads((root / "E_run_manifest.json").read_text(encoding="utf-8"))
    assert len(upstream["passed_cases"]) == 69
    assert len(hpc["completed_cases"]) == 69
    assert {str(item["case_id"]) for item in upstream["passed_cases"]} == {str(item["case_id"]) for item in hpc["completed_cases"]}


def test_three_experiments_share_identical_person_c_artifacts() -> None:
    roots = [RUN / f"pipeline-for-hpc_exp{experiment}/cases" for experiment in (1, 2, 3)]
    case_ids = sorted(path.name for path in roots[0].iterdir() if path.is_dir())
    assert len(case_ids) == 69
    for case_id in case_ids:
        digests = [hashlib.sha256((root / case_id / "E_rois.json").read_bytes()).hexdigest() for root in roots]
        assert len(set(digests)) == 1, case_id


def test_bracs_reference_is_69_cases_and_571_rois() -> None:
    document = json.loads((ANALYSIS / "[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json").read_text(encoding="utf-8"))
    assert len(document["case_list"]) == 69
    rois = [roi for case in document["case_list"] for block in case["tissue_blocks"] for stain in block["stains"] for roi in stain["roi_list"]]
    assert len(rois) == 571
    assert all(roi["level0_info"].get("coords_seg") for roi in rois)


EXP4_ROOTS = {k: RUN / f"ABpipeline_chunk{k}" for k in (3, 5, 7)}


def test_exp4_manifests_complete_seven_classes() -> None:
    for root in EXP4_ROOTS.values():
        manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
        assert len(manifest["completed_cases"]) == 7
        assert manifest["skipped_cases"] == []


def _exp4(accept: bool):
    return evaluate_retrieval_and_conditions(
        run_roots=EXP4_ROOTS,
        mapping_table_path=ANALYSIS / "Histologic_Type_mappingTable.json",
        criteria_reference_path=ANALYSIS / "[typeLevel]visualAttrs_v1.2.1_2612091715.json",
        judgments_path=ANALYSIS / "retrieval_judgments_v3.json",
        accept_unverified_judgments=accept,
    )


def test_exp4_content_metrics_are_gated_unless_unverified_release_is_explicit() -> None:
    gated = _exp4(False)
    rows = {(row["diagnosis"], row["k"]): row for row in gated["per_query"]}
    assert rows[("N", 3)]["retrieval_status"] == "not_applicable"
    for k in (3, 5, 7):
        assert rows[("IC", k)]["retrieved_n"] == k
    metrics = gated["summary"]["metrics"]
    assert metrics["B.hit_at_3"]["value"] is None
    assert metrics["B.hit_at_3"]["null_reason"] == "relevance_judgments_not_human_verified"
    assert gated["summary"]["judgment_status"]["content_metric_release_mode"] == "withheld_until_verified"
    released = _exp4(True)
    assert released["summary"]["metrics"]["B.hit_at_3"]["value"] is not None
    assert released["summary"]["judgment_status"]["content_metric_release_mode"] == "accepted_unverified_judgments"
    for k in (3, 5, 7):
        assert f"C.must_recall_at_{k}" in metrics
        assert f"C.polarity_conflict_rate_at_{k}" in metrics
        assert f"C.not_mentioned_rate_at_{k}" in metrics


def test_retrieval_judgments_use_stable_hash_keys_and_are_not_human_verified() -> None:
    document = json.loads((ANALYSIS / "retrieval_judgments_v3.json").read_text(encoding="utf-8"))
    assert document["human_verified"] is False
    assert document["query_keys"] == 6
    assert len(document["judgments"]) == 6 * document["pool_scope"]["unique_reference_texts"]
    assert all(item.get("query_key") and item.get("document_sha256") and item.get("content_only_sha256") for item in document["judgments"])


def test_exp6_excludes_unverified_pseudo_references_and_reports_macro_views() -> None:
    result = evaluate_visual_attribute_extraction(
        golden_run_root=RUN / "Dpipeline_rep1/goldenDataset_cleaned_v1.0_2603271640",
        bracs_run_root=RUN / "Dpipeline_rep1/metadata_dynamicMPP_BRACStest__v2.2_2607241501",
        golden_reference_path=ANALYSIS / "goldenDataset_cleaned_v1.0_2603271640.json",
        bracs_reference_path=ANALYSIS / "[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json",
    )
    metrics = result["summary"]["metrics"]
    assert result["summary"]["status_counts"]["reference_unverified"] == 225
    # CONCH-only artifacts: consensus is unavailable, the CONCH ranking covers every determinate field.
    assert metrics["I.consensus_any_hit"]["value"] is None
    assert metrics["I.conch_hit_at_1"]["eligible_n"] == 13479
    assert metrics["I.consensus_top1_hit"]["value"] is None
    assert metrics["I.missing_prediction_fields"]["value"] == 0
    for code in ("D", "I"):
        assert f"{code}.set_f1_observed_field_macro" in metrics
        assert f"{code}.set_f1_attribute_macro" in metrics
    details = result["metric_details"]["annotation_sparsity"]
    assert details["bracs_pseudo_reference_fields_total"] == 13704
    assert details["bracs_pseudo_determinate_evaluable_fields"] == 13479
    assert details["bracs_pseudo_reference_unverified_fields"] == 225
    assert {row["stratum"] for row in result["golden_strata"]} >= {"case_class"}
    assert {row["stratum"] for row in result["bracs_pseudo_agreement"]} >= {"case_class", "roi_class"}


def test_ce_bridge_is_not_matching_producer() -> None:
    path = next((RUN / "pipeline-for-hpc_exp3/cases").glob("*/H_ce_direct.json"))
    artifact = load_artifact(path, "H.MatchedROIs")
    assert "bridge" in str(artifact.get("producer", "")).casefold()


def test_evaluation_code_does_not_write_gt_into_pipeline_artifacts() -> None:
    sources = "\n".join(path.read_text(encoding="utf-8") for path in (REPO / "evaluation/common").glob("*.py"))
    assert "write_artifact(" not in sources
    assert "I_selected_rois.json\").write" not in sources

