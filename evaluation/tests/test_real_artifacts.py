from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from evaluation.common.artifacts import identity_set_hash, load_artifact

REPO = Path(__file__).resolve().parents[2]
LAB = REPO.parent
RUN = LAB / "run/output"
ANALYSIS = LAB / "analysis"


@pytest.mark.parametrize("experiment", (1, 2, 3))
def test_hpc_manifest_has_complete_69_case_cohort(experiment: int) -> None:
    root = RUN / f"pipeline-for-hpc_exp{experiment}"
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


def test_exp4_partial_failures_remain_in_manifest() -> None:
    for k in (5, 7):
        manifest = json.loads((RUN / f"ABpipeline_chunk{k}/run_manifest.json").read_text(encoding="utf-8"))
        assert len(manifest["completed_cases"]) == 5
        assert len(manifest["skipped_cases"]) == 2
        assert {item["failed_stage"] for item in manifest["skipped_cases"]} == {"query_generation"}


def test_retrieval_judgments_use_stable_hash_keys_and_are_not_human_verified() -> None:
    document = json.loads((ANALYSIS / "retrieval_judgments.json").read_text(encoding="utf-8"))
    assert document["human_verified"] is False
    assert len(document["judgments"]) == 75
    assert all(item.get("query_key") and item.get("document_sha256") and item.get("content_only_sha256") for item in document["judgments"])


def test_ce_bridge_is_not_matching_producer() -> None:
    path = next((RUN / "pipeline-for-hpc_exp3/cases").glob("*/H_ce_direct.json"))
    artifact = load_artifact(path, "H.MatchedROIs")
    assert "bridge" in str(artifact.get("producer", "")).casefold()


def test_evaluation_code_does_not_write_gt_into_pipeline_artifacts() -> None:
    sources = "\n".join(path.read_text(encoding="utf-8") for path in (REPO / "evaluation/common").glob("*.py"))
    assert "write_artifact(" not in sources
    assert "I_selected_rois.json\").write" not in sources

