from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from components.person_e.adapter import (
    _canonical_external_prediction,
    load_checkpoint_support,
    run_fixture_backend,
)
from components.person_e.clee import (
    _merge_pseudo_dx_pair,
    _prediction_event,
    _reject_legacy_condition_provenance,
    _selected_upstream_query_ids,
)
from components.person_e.selection import ALGORITHM, SELECTION_SOURCE
from contracts.metadata import iter_rois
from contracts.paths import RUN_ROOT
from contracts.runtime import validate_artifact
from pipeline.run_CEpipeline import build_ce_bridge_artifact


ROOT = Path(__file__).resolve().parents[1]


class CLEEAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = json.loads(
            (ROOT / "components/person_e/configs/default.json").read_text(
                encoding="utf-8"
            )
        )
        self.support = load_checkpoint_support(self.config)

    def test_effective_support_is_wlw_policy_intersect_checkpoint(self) -> None:
        self.assertEqual(
            ("Histologic_Type", "Microcalcification"),
            self.support.active_DxItem_list,
        )
        self.assertEqual(
            ("Histologic_Type", "Microcalcification"),
            self.support.effective_DxItem_list,
        )
        self.assertTrue(
            self.support.supports("Histologic_Type", "Invasive Carcinoma(IC)")
        )
        self.assertTrue(self.support.supports("Microcalcification", "Present"))

    def test_checkpoint_support_does_not_load_threshold_artifacts(self) -> None:
        self.assertFalse(hasattr(self.support, "threshold_bundle_path"))
        self.assertFalse(hasattr(self.support, "threshold_policy"))
        self.assertFalse(hasattr(self.support, "roi_classification_thresholds"))
        self.assertIsNone(self.support.checkpoint_epoch)

    def test_obsolete_threshold_cap_and_fallback_options_fail_closed(self) -> None:
        for key, value in (
            ("threshold_bundle_path", "threshold.json"),
            ("threshold_policy", "by_DxResult"),
            ("selection_max_k", 1),
            ("fallback_enable", True),
            ("fallback_top_k", 1),
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "does not accept"):
                    load_checkpoint_support({**self.config, key: value})

    def test_deployment_policy_can_narrow_but_not_expand_support(self) -> None:
        narrowed = {
            **self.config,
            "wlw_supported_dx_items": ["Microcalcification"],
        }
        support = load_checkpoint_support(narrowed)
        self.assertEqual(("Microcalcification",), support.effective_DxItem_list)

        expanded = {
            **self.config,
            "wlw_supported_dx_items": ["Unknown"],
        }
        with self.assertRaisesRegex(ValueError, "cannot expand"):
            load_checkpoint_support(expanded)

    def test_legacy_condition_provenance_is_rejected(self) -> None:
        accepted = {
            "reference_versions": {
                "visual_attribute_template": {"condition_free": True}
            }
        }
        _reject_legacy_condition_provenance(accepted)

        legacy_variants = (
            {"type_level_visual_attrs": {"legacy": True}},
            {"learnable_query_generation": {"attribute_reference": {"legacy": True}}},
        )
        for legacy in legacy_variants:
            with self.subTest(legacy=legacy):
                with self.assertRaisesRegex(ValueError, "predates the condition-free"):
                    _reject_legacy_condition_provenance(
                        {"reference_versions": legacy}
                    )

        with self.assertRaisesRegex(ValueError, "does not establish"):
            _reject_legacy_condition_provenance(
                {"reference_versions": {"unknown_source": {}}}
            )

    def test_upstream_selection_is_independent_of_query_provenance(self) -> None:
        roi = {
            "selection_history": [
                {
                    "stage": "visual_attributes_matching_filter",
                    "dx_pair_id": "dx-queryless",
                    "status": "selected",
                    "selected": True,
                },
                {
                    "stage": "visual_attributes_matching_filter",
                    "dx_pair_id": "dx-with-query",
                    "query_id": "query-2",
                    "status": "selected",
                    "selected": True,
                },
                {
                    "stage": "visual_attributes_matching_filter",
                    "dx_pair_id": "dx-with-query",
                    "query_id": "query-1",
                    "status": "selected",
                    "selected": True,
                },
                {
                    "stage": "visual_attributes_matching_filter",
                    "dx_pair_id": "dx-rejected",
                    "query_id": "query-3",
                    "status": "rejected",
                    "selected": False,
                },
            ]
        }

        self.assertEqual(
            [], _selected_upstream_query_ids(roi, "dx-queryless")
        )
        self.assertEqual(
            ["query-2", "query-1"],
            _selected_upstream_query_ids(roi, "dx-with-query"),
        )
        self.assertIsNone(
            _selected_upstream_query_ids(roi, "dx-rejected")
        )

    def test_ce_direct_queryless_selection_runs_clee_end_to_end(self) -> None:
        h_fixture = json.loads(
            (ROOT / "components/person_d/examples/H_matches.expected.json").read_text(
                encoding="utf-8"
            )
        )
        d_artifact = deepcopy(h_fixture)
        d_artifact["contract"] = "D.DxPairs"
        d_artifact["artifact_id"] = "D-case-001"
        d_artifact["producer"] = "test/person-a"

        e_artifact = json.loads(
            (ROOT / "components/person_d/examples/E_rois.valid.json").read_text(
                encoding="utf-8"
            )
        )
        e_artifact["payload"]["DxItem_list"] = list(
            d_artifact["payload"]["DxItem_list"]
        )
        h_artifact = build_ce_bridge_artifact(d_artifact, e_artifact)

        RUN_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=RUN_ROOT) as temp_dir:
            work = Path(temp_dir)
            d_path = work / "D_dx_pairs.json"
            h_path = work / "H_ce_direct.json"
            i_path = work / "I_selected_rois.json"
            d_path.write_text(json.dumps(d_artifact) + "\n", encoding="utf-8")
            h_path.write_text(json.dumps(h_artifact) + "\n", encoding="utf-8")

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "components.person_e.clee",
                    "--input",
                    str(d_path),
                    "--input",
                    str(h_path),
                    "--output",
                    str(i_path),
                    "--config",
                    str(ROOT / "components/person_e/configs/default.json"),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            result = json.loads(i_path.read_text(encoding="utf-8"))

        validate_artifact(result, "I.CLEESelectedROIs")
        evaluated_queryless_events = []
        for _, roi in iter_rois(result["payload"]):
            visual_selected = {
                event.get("dx_pair_id")
                for event in roi["selection_history"]
                if event["stage"] == "visual_attributes_matching_filter"
                and event["status"] == "selected"
            }
            for event in roi["selection_history"]:
                if (
                    event["stage"] == "clee"
                    and event.get("dx_pair_id") in visual_selected
                ):
                    evaluated_queryless_events.append(event)
                    self.assertEqual("evidence_evaluated", event["action"])
                    self.assertNotIn("upstream_query_ids", event)

        self.assertEqual(4, len(evaluated_queryless_events))

    def test_dx_pair_without_query_reports_no_query_not_upstream_rejection(self) -> None:
        from components.person_e.clee import NO_QUERY_REASON
        from contracts.metadata import dx_items

        h_artifact = json.loads(
            (ROOT / "components/person_d/examples/H_matches.expected.json").read_text(
                encoding="utf-8"
            )
        )
        records = dx_items(h_artifact["payload"])
        target_item, target_record = next(iter(records.items()))
        target_id = target_record["dx_pair_id"]
        target_record["visualAttrQueries"] = []
        for _, roi in iter_rois(h_artifact["payload"]):
            roi["selection_history"] = [
                event
                for event in roi["selection_history"]
                if not (
                    event["stage"] == "visual_attributes_matching_filter"
                    and event.get("dx_pair_id") == target_id
                )
            ]
        d_artifact = deepcopy(h_artifact)
        d_artifact["contract"] = "D.DxPairs"
        d_artifact["artifact_id"] = "D-case-001"
        d_artifact["producer"] = "test/person-a"

        RUN_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=RUN_ROOT) as temp_dir:
            work = Path(temp_dir)
            d_path = work / "D_dx_pairs.json"
            h_path = work / "H_matches.json"
            i_path = work / "I_selected_rois.json"
            d_path.write_text(json.dumps(d_artifact) + "\n", encoding="utf-8")
            h_path.write_text(json.dumps(h_artifact) + "\n", encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable, "-m", "components.person_e.clee",
                    "--input", str(d_path), "--input", str(h_path),
                    "--output", str(i_path),
                    "--config", str(ROOT / "components/person_e/configs/default.json"),
                ],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(0, completed.returncode, completed.stderr)
            result = json.loads(i_path.read_text(encoding="utf-8"))

        validate_artifact(result, "I.CLEESelectedROIs")
        reasons = {
            event["reason"]
            for _, roi in iter_rois(result["payload"])
            for event in roi["selection_history"]
            if event["stage"] == "clee" and event.get("dx_pair_id") == target_id
        }
        self.assertEqual({NO_QUERY_REASON}, reasons, target_item)

    def test_multiple_dxitem_traces_merge_on_one_roi(self) -> None:
        roi = {"roi_id": "roi-1"}
        _merge_pseudo_dx_pair(
            roi,
            "Histologic_Type",
            {
                "0": {"Histologic_Type": {"importance": 0.8}},
                "finalResult": {"Histologic_Type": {"importance": 0.8}},
            },
        )
        _merge_pseudo_dx_pair(
            roi,
            "Microcalcification",
            {
                "0": {"Microcalcification": {"importance": 0.7}},
                "finalResult": {"Microcalcification": {"importance": 0.7}},
            },
        )
        self.assertEqual(
            {"Histologic_Type", "Microcalcification"},
            set(roi["pseudo_DxPair"]["finalResult"]),
        )

    def test_fixture_backend_applies_km2_across_all_chunks_in_a_layer(self) -> None:
        payload = {
            "case_list": [
                {
                    "tissue_blocks": [
                        {
                            "stains": [
                                {
                                    "roi_list": [
                                        {"roi_id": f"roi-{idx}", "global_idx": idx}
                                        for idx in range(5)
                                    ]
                                }
                            ]
                        }
                    ]
                }
            ]
        }
        result = run_fixture_backend(
            input_payload=payload,
            DxItem="Histologic_Type",
            case_label="Invasive Carcinoma(IC)",
            support=self.support,
            max_inputs_per_forward=2,
            score_cycle=[0.82, 0.55],
        )

        self.assertEqual(
            {f"roi-{idx}" for idx in range(5)},
            set(result.predictions_by_roi_id),
        )
        first_layer = result.selection_summary["layers"][0]
        self.assertEqual(5, first_layer["candidate_count"])
        self.assertEqual(3, first_layer["forward_count"])
        self.assertEqual(3, first_layer["selected_count"])

        for idx in range(5):
            trace = result.predictions_by_roi_id[f"roi-{idx}"]
            prediction = trace["finalResult"]["Histologic_Type"]
            self.assertEqual(idx % 2 == 0, prediction["assigned_as_ref"])
            self.assertEqual(SELECTION_SOURCE, prediction["selection_source"])
            self.assertEqual(ALGORITHM, prediction["km2"]["algorithm"])
            self.assertNotIn("assigned", prediction)
            self.assertNotIn("candidate@ALL", prediction)
            if idx % 2 == 0:
                self.assertIn("1", trace)
                self.assertEqual("undifferentiated", prediction["cluster"])
            else:
                self.assertNotIn("1", trace)
                self.assertEqual("low", prediction["cluster"])

        self.assertEqual("no_reduction", result.selection_summary["termination_reason"])

    def test_km2_selection_controls_i_event_without_threshold_fields(self) -> None:
        result = run_fixture_backend(
            input_payload={
                "case_list": [
                    {
                        "tissue_blocks": [
                            {
                                "stains": [
                                    {
                                        "roi_list": [
                                            {"roi_id": "roi-1", "global_idx": 1},
                                            {"roi_id": "roi-2", "global_idx": 2},
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                ]
            },
            DxItem="Histologic_Type",
            case_label="Invasive Carcinoma(IC)",
            support=self.support,
            max_inputs_per_forward=10,
            score_cycle=[0.8, 0.4, 0.8],
        )
        trace = result.predictions_by_roi_id["roi-2"]
        event = _prediction_event(
            config=self.config,
            support=self.support,
            dx_pair_id="dx-1",
            DxItem="Histologic_Type",
            trace=trace,
            selection_detail=result.selection_by_roi_id["roi-2"],
            query_ids=["query-1"],
        )
        self.assertEqual("selected", event["status"])
        self.assertEqual("km2_high_cluster_selected", event["reason"])
        self.assertEqual(0.8, event["score"])
        self.assertTrue(event["assigned_as_ref"])
        self.assertEqual("high", event["cluster"])
        self.assertNotIn("threshold", event)
        self.assertNotIn("comparison", event)
        self.assertNotIn("assigned", event)

    def test_external_caes_payload_is_normalized_without_classification(self) -> None:
        normalized = _canonical_external_prediction(
            {
                "chunk_idx": 2,
                "importance": True,
                "evidence_score": 0.73,
                "assigned_as_ref": True,
                "cluster_high": True,
                "cluster_selected": True,
                "selection_source": "KM2",
                "km2": {
                    "algorithm": ALGORITHM,
                    "algorithm_version": "km2_v1",
                    "status": "ok",
                    "scope": "case_x_DxItem_x_layer",
                    "candidate_count": 4,
                    "cluster": "high",
                    "cluster_high": True,
                },
            },
            layer_idx=1,
        )
        self.assertEqual(0.73, normalized["importance"])
        self.assertEqual("high", normalized["cluster"])
        self.assertEqual(1, normalized["km2"]["layer_idx"])
        self.assertNotIn("evidence_score", normalized)


if __name__ == "__main__":
    unittest.main()
