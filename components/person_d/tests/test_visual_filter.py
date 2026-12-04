from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from components.person_d.matching_filter import build_artifact as build_matching_artifact
from components.person_d.visual_attribute_extraction import (
    build_example_artifact as build_example_attributes,
    build_native_artifact as build_native_attributes,
)
from contracts.metadata import iter_rois
from contracts.paths import PROJECT_ROOT, REFERENCE_ROOT, RUN_ROOT
from contracts.runtime import ContractError, validate_artifact


COMPONENT = Path(__file__).resolve().parents[1]
EXAMPLES = COMPONENT / "examples"
STAGE = "visual_attributes_matching_filter"
LABEL_MAP = {
    "version": "test",
    "criteria_version": "1.2.1",
    "global_aliases": {"N/A": ["Unable to confirm"]},
    "attribute_aliases": {},
}
POSITIVE = {
    "Cellular_and_Nuclear": {
        "Cytological_Atypia": ["High-grade/Severe"],
        "Chromatin": ["Hyperchromatic"],
        "Cell_Pleomorphism": ["Moderate"],
    }
}
NEGATIVE = {"Cellular_and_Nuclear": {"Chromatin": ["Regular"], "Cell_Pleomorphism": ["Moderate"]}}


def _load(name: str) -> dict:
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def _full_vocabulary(g: dict) -> dict:
    """One vocabulary label per criteria option of the example G, so every option is reachable."""

    record = g["payload"]["case_list"][0]["structured_report"]["DxItems"]["Histologic_Type"]
    criteria = record["visualAttrQueries"][0]["diagnosticCriteria"]
    return {
        category: {attribute: list(spec["options"]) for attribute, spec in attributes.items()}
        for category, attributes in criteria["visualAttrs"].items()
    }


def _with_evaluation_mode(g: dict) -> dict:
    g = copy.deepcopy(g)
    g["payload"]["data_mode"] = "evaluation"
    return g


def _with_criteria_version(g: dict, version: str) -> dict:
    g = copy.deepcopy(g)
    record = g["payload"]["case_list"][0]["structured_report"]["DxItems"]["Histologic_Type"]
    record["visualAttrQueries"][0]["diagnosticCriteria"]["version"] = version
    return g


def _with_negative_width(e: dict) -> dict:
    e = copy.deepcopy(e)
    next(roi for _, roi in iter_rois(e["payload"]))["level0_info"]["xywh"][2] = -1
    return e


class _FakeExtractor:
    def __init__(self, labels_by_roi: dict[str, dict]):
        self.labels_by_roi = labels_by_roi
        self.calls: list[str] = []
        self.vocabulary: dict[str, dict[str, list[str]]] = {}

    def extract(self, image: Image.Image) -> dict:
        roi_id = image.info["roi_id"]
        self.calls.append(roi_id)
        consistent = self.labels_by_roi.get(roi_id, {})

        def prediction_for(
            category: str, attribute: str, options: list[str]
        ) -> str:
            labels = consistent.get(category, {}).get(attribute, [])
            if labels:
                return labels[0]
            if "Unable to confirm" in options:
                return "Unable to confirm"
            return options[0]

        models = {
            name: {
                category: {
                    attribute: {
                        "prediction": prediction_for(
                            category, attribute, options
                        ),
                        "decision": {
                            "best_scored_option": prediction_for(
                                category, attribute, options
                            ),
                            "best_scored_similarity": 0.1,
                            "threshold": 0.0,
                            "comparison": ">=",
                            "fallback_used": False,
                            "fallback_label": None,
                        },
                        "scores": {option: 0.1 for option in options},
                    }
                    for attribute, options in attributes.items()
                }
                for category, attributes in self.vocabulary.items()
            }
            for name in ("PLIP", "CONCH")
        }
        return {"consistent": consistent, "models": models}

    def example_metadata(self) -> dict:
        return {"PLIP": {"enabled": False}, "CONCH": {"enabled": False}}


class _FakeReader:
    def __init__(self) -> None:
        self.reads: list[tuple[str, str]] = []

    def read(self, stain: dict, roi: dict) -> Image.Image:
        self.reads.append((stain["stain_id"], roi["roi_id"]))
        image = Image.new("RGB", (8, 8))
        image.info["roi_id"] = roi["roi_id"]
        return image


class NativeVisualFilterTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = REFERENCE_ROOT / "person_d" / "template_ref"
        directory.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=directory)
        self.addCleanup(temp.cleanup)
        label_map = Path(temp.name) / "criteria_label_map.json"
        label_map.write_text(json.dumps(LABEL_MAP), encoding="utf-8")
        self.config = json.loads(
            (COMPONENT / "configs/native.example.json").read_text(encoding="utf-8")
        )
        self.example_config = json.loads(
            (COMPONENT / "configs/example.json").read_text(encoding="utf-8")
        )
        # Most tests below exercise the matching rules themselves.  Keep those
        # tests independent from the deploy-time switch in native.example.json.
        self.config["matching"]["enable"] = True
        self.config["matching"]["label_map_path"] = str(label_map)
        self.config["matching"]["label_map_sha256"] = hashlib.sha256(label_map.read_bytes()).hexdigest()
        self.e = _load("E_rois.valid.json")
        self.g = _load("G_queries.valid.json")

    def _build(self, extractor: _FakeExtractor, e=None, g=None, reader=None, vocabulary=None):
        loads: list[int] = []
        active_vocabulary = vocabulary or _full_vocabulary(self.g)
        extractor.vocabulary = active_vocabulary

        def factory() -> _FakeExtractor:
            loads.append(1)
            return extractor

        j_artifact = build_native_attributes(
            e or self.e,
            self.config,
            extractor_factory=factory,
            image_reader=reader or _FakeReader(),
            extraction_info={"backend": "plip+conch"},
            vocabulary=active_vocabulary,
        )
        validate_artifact(j_artifact, "J.VisualAttributes")
        self.latest_j = j_artifact
        artifact = build_matching_artifact(
            j_artifact,
            g or self.g,
            self.config,
        )
        return artifact, loads

    def _build_example(self, *, e=None, g=None):
        j_artifact = build_example_attributes(e or self.e, self.example_config)
        return build_matching_artifact(
            j_artifact,
            g or self.g,
            self.example_config,
        )

    def test_all_rois_are_kept_and_reference_rois_are_matched(self) -> None:
        extractor = _FakeExtractor(
            {
                "case-001-case-001-he-roi-001": POSITIVE,
                "case-001-case-001-he-roi-002": NEGATIVE,
            }
        )
        reader = _FakeReader()
        artifact, loads = self._build(extractor, reader=reader)
        validate_artifact(artifact, "H.MatchedROIs")

        self.assertEqual(
            [roi["roi_id"] for _, roi in iter_rois(self.e["payload"])],
            [roi["roi_id"] for _, roi in iter_rois(artifact["payload"])],
        )
        for _, roi in iter_rois(self.latest_j["payload"]):
            self.assertFalse(
                any(
                    event["stage"] == STAGE
                    for event in roi["selection_history"]
                )
            )
            self.assertNotIn("matching", roi["visualAttrs_info"])
            self.assertEqual(
                {"PLIP", "CONCH"},
                set(roi["visualAttrs_info"]["models"]),
            )
        self.assertEqual(1, len(loads))
        self.assertEqual(
            [
                (stain["stain_id"], roi["roi_id"])
                for stain, roi in iter_rois(self.e["payload"])
            ],
            reader.reads,
        )

        decisions = {}
        for stain, roi in iter_rois(artifact["payload"]):
            self.assertEqual("interest_pattern_extraction", roi["selection_history"][0]["stage"])
            for event in roi["selection_history"][1:]:
                self.assertEqual(STAGE, event["stage"])
                key = (roi["roi_id"], event["dx_pair_id"], event.get("query_id"))
                self.assertNotIn(key, decisions)
                decisions[key] = event
        def outcome(roi: str, dx: str, query: str) -> tuple[str, str]:
            event = decisions[(f"case-001-case-001-{roi}", f"case-001-dx-{dx}", f"case-001-query-{query}")]
            return event["status"], event["reason"]

        self.assertEqual(
            ("selected", "informative_visual_attributes_forwarded"),
            outcome("he-roi-001", "001", "001"),
        )
        self.assertTrue(
            decisions[("case-001-case-001-he-roi-001", "case-001-dx-001", "case-001-query-001")]["selected"]
        )
        self.assertEqual(("skipped", "query_unmapped"), outcome("he-roi-002", "002", "003"))
        for roi in ("he-roi-001", "he-roi-002"):
            self.assertEqual(
                ("selected", "informative_visual_attributes_forwarded"),
                outcome(roi, "001", "004"),
            )
            self.assertEqual(
                ("selected", "informative_visual_attributes_forwarded"),
                outcome(roi, "001", "005"),
            )
        self.assertEqual(("skipped", "stain_not_in_reference_wsi"), outcome("er-roi-001", "001", "001"))
        # Every pair in the example has queries, so every event is query-level.
        self.assertTrue(
            all(event.get("query_id") and event.get("criteria_status") for event in decisions.values())
        )

        payload = artifact["payload"]
        self.assertTrue(payload["reference_versions"]["visual_attribute_extraction"]["models_loaded"])
        self.assertEqual(
            "1.2.1",
            payload["reference_versions"]["visual_matching_filter"]["label_map"]["criteria_version"],
        )
        matching_reference = payload["reference_versions"]["visual_matching_filter"]
        self.assertEqual(
            ["Must_True", "High_Possibly_True", "Low_Possibly_True"],
            matching_reference["forwarded_conditions"],
        )
        self.assertEqual(
            ["Must_False", "Negligible", "Not_Mentioned"],
            matching_reference["non_forwarded_conditions"],
        )
        he_roi = next(
            roi
            for stain, roi in iter_rois(payload)
            if stain["stain_id"] == "case-001-he"
        )
        self.assertEqual(
            {
                "best_scored_option": "High-grade/Severe",
                "best_scored_similarity": 0.1,
                "threshold": 0.0,
                "comparison": ">=",
                "fallback_used": False,
                "fallback_label": None,
            },
            he_roi["visualAttrs_info"]["models"]["PLIP"]
            ["Cellular_and_Nuclear"]["Cytological_Atypia"]["decision"],
        )

    def test_pair_without_queries_gets_one_pair_level_event(self) -> None:
        g = copy.deepcopy(self.g)
        records = g["payload"]["case_list"][0]["structured_report"]["DxItems"]
        records["Microcalcification"]["visualAttrQueries"] = []
        extractor = _FakeExtractor(
            {
                "case-001-case-001-he-roi-001": POSITIVE,
                "case-001-case-001-he-roi-002": NEGATIVE,
            }
        )
        artifact, _ = self._build(extractor, g=g)
        validate_artifact(artifact, "H.MatchedROIs")
        for stain, roi in iter_rois(artifact["payload"]):
            pair_events = [
                event
                for event in roi["selection_history"][1:]
                if event["dx_pair_id"] == "case-001-dx-002"
            ]
            self.assertEqual(1, len(pair_events))
            self.assertNotIn("query_id", pair_events[0])
            expected = "no_visual_attr_query" if stain["stain_id"] == "case-001-he" else "stain_not_in_reference_wsi"
            self.assertEqual(("skipped", expected), (pair_events[0]["status"], pair_events[0]["reason"]))
            query_events = [
                event
                for event in roi["selection_history"][1:]
                if event["dx_pair_id"] == "case-001-dx-001"
            ]
            self.assertEqual(3, len(query_events))
            self.assertTrue(all("query_id" in event for event in query_events))

    def test_unmapped_query_does_not_suppress_independent_extraction(self) -> None:
        g = copy.deepcopy(self.g)
        for record in g["payload"]["case_list"][0]["structured_report"]["DxItems"].values():
            for query in record["visualAttrQueries"]:
                query["criteria_status"] = "unmapped"
                query["diagnosticCriteria"] = None
        extractor = _FakeExtractor({})
        artifact, loads = self._build(extractor, g=g)
        validate_artifact(artifact, "H.MatchedROIs")
        self.assertEqual([1], loads)
        self.assertEqual(
            {roi["roi_id"] for _, roi in iter_rois(self.e["payload"])},
            set(extractor.calls),
        )
        reasons = {
            event["reason"]
            for _, roi in iter_rois(artifact["payload"])
            for event in roi["selection_history"][1:]
        }
        self.assertEqual({"query_unmapped", "stain_not_in_reference_wsi"}, reasons)
        self.assertTrue(
            artifact["payload"]["reference_versions"]["visual_attribute_extraction"]["models_loaded"]
        )

    def test_empty_roi_case_succeeds_without_models(self) -> None:
        e = copy.deepcopy(self.e)
        for block in e["payload"]["case_list"][0]["tissue_blocks"]:
            for stain in block["stains"]:
                stain["roi_list"], stain["roi_num"] = [], 0
        artifact, loads = self._build(_FakeExtractor({}), e=e)
        validate_artifact(artifact, "H.MatchedROIs")
        self.assertEqual([], loads)
        self.assertEqual([], list(iter_rois(artifact["payload"])))

    def test_j_rejects_incomplete_model_scores(self) -> None:
        extractor = _FakeExtractor(
            {
                "case-001-case-001-he-roi-001": POSITIVE,
                "case-001-case-001-he-roi-002": NEGATIVE,
            }
        )
        self._build(extractor)
        broken = copy.deepcopy(self.latest_j)
        roi = next(roi for _, roi in iter_rois(broken["payload"]))
        model = roi["visualAttrs_info"]["models"]["PLIP"]
        category = next(iter(model.values()))
        scores = next(iter(category.values()))["scores"]
        del scores[next(iter(scores))]
        with self.assertRaisesRegex(ContractError, "scores are incomplete"):
            validate_artifact(broken, "J.VisualAttributes")

    def test_model_disagreement_is_skipped(self) -> None:
        empty = {"Cellular_and_Nuclear": {"Chromatin": []}}
        extractor = _FakeExtractor(
            {"case-001-case-001-he-roi-001": empty, "case-001-case-001-he-roi-002": empty}
        )
        artifact, _ = self._build(extractor)
        validate_artifact(artifact, "H.MatchedROIs")
        he_events = [
            event
            for stain, roi in iter_rois(artifact["payload"])
            if stain["stain_id"] == "case-001-he"
            for event in roi["selection_history"][1:]
        ]
        self.assertEqual(
            {"insufficient_visual_evidence", "query_unmapped"},
            {event["reason"] for event in he_events},
        )
        self.assertTrue(all("query_id" in event for event in he_events))

    def test_must_false_and_not_mentioned_do_not_forward(self) -> None:
        class _DisagreeingExtractor(_FakeExtractor):
            def extract(self, image):
                result = super().extract(image)
                for model, prediction in (("PLIP", "Regular"), ("CONCH", "Vesicular")):
                    cellular = result["models"][model].get(
                        "Cellular_and_Nuclear"
                    )
                    if cellular is not None:
                        cellular["Chromatin"]["prediction"] = prediction
                return result

        empty = {"Cellular_and_Nuclear": {"Chromatin": []}}
        extractor = _DisagreeingExtractor(
            {
                "case-001-case-001-he-roi-001": empty,
                "case-001-case-001-he-roi-002": empty,
            }
        )
        artifact, _ = self._build(extractor)
        validate_artifact(artifact, "H.MatchedROIs")

        for stain, roi in iter_rois(artifact["payload"]):
            if stain["stain_id"] != "case-001-he":
                continue
            event = next(
                event
                for event in roi["selection_history"]
                if event.get("query_id") == "case-001-query-001"
            )
            self.assertEqual(
                ("skipped", "insufficient_visual_evidence"),
                (event["status"], event["reason"]),
            )
            matching = roi["visualAttrs_info"]["matching"]["case-001-query-001"]
            self.assertEqual("condition_allowlist", matching["selection_policy"])
            self.assertEqual([], matching["forwarded_attributes"])
            self.assertEqual(
                "PLIP",
                matching["condition_hits"]["Must_False"][0]["model"],
            )

    def test_matching_can_be_disabled_while_extraction_still_runs(self) -> None:
        self.config["matching"]["enable"] = False
        self.config["matching"]["label_map_path"] = "missing-while-disabled.json"
        extractor = _FakeExtractor(
            {
                "case-001-case-001-he-roi-001": POSITIVE,
                "case-001-case-001-he-roi-002": NEGATIVE,
            }
        )
        artifact, loads = self._build(extractor)
        validate_artifact(artifact, "H.MatchedROIs")

        self.assertEqual([1], loads)
        self.assertEqual(
            {roi["roi_id"] for _, roi in iter_rois(self.e["payload"])},
            set(extractor.calls),
        )
        reference = artifact["payload"]["reference_versions"]
        self.assertEqual(
            {"enabled": False, "behavior": "passthrough"},
            reference["visual_matching_filter"],
        )
        for stain, roi in iter_rois(artifact["payload"]):
            events = roi["selection_history"][1:]
            if stain["stain_id"] == "case-001-he":
                disabled = [
                    event
                    for event in events
                    if event["reason"] == "matching_disabled_passthrough"
                ]
                self.assertEqual(4, len(disabled))
                self.assertTrue(all(event["status"] == "selected" for event in disabled))
                self.assertTrue(all(event["selected"] is True for event in disabled))
                self.assertFalse(roi["visualAttrs_info"]["matching_enabled"])
                self.assertEqual({}, roi["visualAttrs_info"]["matching"])

    def test_native_example_temporarily_disables_matching(self) -> None:
        config = json.loads(
            (COMPONENT / "configs/native.example.json").read_text(encoding="utf-8")
        )
        self.assertIs(config["matching"]["enable"], False)

    def test_matching_enable_must_be_boolean(self) -> None:
        self.config["matching"]["enable"] = "false"
        with self.assertRaisesRegex(ValueError, "matching.enable must be a boolean"):
            self._build(_FakeExtractor({}))

    def test_identity_and_linkage_errors_fail(self) -> None:
        extractor = _FakeExtractor({})
        e = copy.deepcopy(self.e)
        e["case_id"] = e["payload"]["case_list"][0]["case_id"] = "case-other"
        with self.assertRaisesRegex(ValueError, "same case"):
            self._build(extractor, e=e)

        g = copy.deepcopy(self.g)
        g["payload"]["case_list"][0]["tissue_blocks"][0]["stains"].pop()
        with self.assertRaisesRegex(ValueError, "stain_id sets differ"):
            self._build(extractor, g=g)

        g = copy.deepcopy(self.g)
        record = g["payload"]["case_list"][0]["structured_report"]["DxItems"]["Histologic_Type"]
        record["visualAttrQueries"][0]["dx_pair_id"] = "case-001-dx-999"
        with self.assertRaisesRegex(ValueError, "dx_pair_id"):
            self._build(extractor, g=g)

    def test_data_mode_and_geometry_are_checked_in_both_modes(self) -> None:
        cases = (
            (self.e, _with_evaluation_mode(self.g), "data_mode values differ"),
            (_with_negative_width(self.e), self.g, "invalid level0_info.xywh"),
        )
        for e, g, message in cases:
            with self.assertRaisesRegex(ValueError, message):
                self._build_example(e=e, g=g)
            with self.assertRaisesRegex(ValueError, message):
                self._build(_FakeExtractor({}), e=e, g=g)

    def test_legacy_condition_provenance_is_rejected_in_both_modes(self) -> None:
        legacy_variants = (
            {"type_level_visual_attrs": {"legacy": True}},
            {"learnable_query_generation": {"attribute_reference": {"legacy": True}}},
        )
        for legacy in legacy_variants:
            with self.subTest(legacy=legacy):
                g = copy.deepcopy(self.g)
                g["payload"]["reference_versions"].update(legacy)
                with self.assertRaisesRegex(ValueError, "predates the condition-free"):
                    self._build_example(g=g)
                with self.assertRaisesRegex(ValueError, "predates the condition-free"):
                    self._build(_FakeExtractor({}), g=g)

        g = copy.deepcopy(self.g)
        g["payload"]["reference_versions"] = {"unknown_source": {}}
        with self.assertRaisesRegex(ValueError, "does not establish"):
            self._build_example(g=g)
        with self.assertRaisesRegex(ValueError, "does not establish"):
            self._build(_FakeExtractor({}), g=g)

    def test_unreachable_condition_is_audit_only(self) -> None:
        vocabulary = _full_vocabulary(self.g)
        vocabulary["Architecture"]["Pattern"].remove("Simple Tubular/Branching Structures")
        extractor = _FakeExtractor(
            {
                "case-001-case-001-he-roi-001": POSITIVE,
                "case-001-case-001-he-roi-002": POSITIVE,
            }
        )
        artifact, _ = self._build(extractor, vocabulary=vocabulary)
        validate_artifact(artifact, "H.MatchedROIs")
        for stain, roi in iter_rois(artifact["payload"]):
            if stain["stain_id"] != "case-001-he":
                continue
            events = {event["query_id"]: event for event in roi["selection_history"][1:]}
            matching = roi["visualAttrs_info"]["matching"]
            # The synthetic fixture marks this unreachable option Must_False.
            self.assertEqual("selected", events["case-001-query-001"]["status"])
            self.assertIn("Architecture.Pattern", matching["case-001-query-001"]["must_unverifiable"])
            # The three passing conditions still select independently of reachability and score.
            self.assertEqual("selected", events["case-001-query-004"]["status"])
            self.assertEqual("selected", events["case-001-query-005"]["status"])

    def test_malformed_criteria_fail_at_the_input_boundary(self) -> None:
        g = copy.deepcopy(self.g)
        record = g["payload"]["case_list"][0]["structured_report"]["DxItems"]["Histologic_Type"]
        del record["visualAttrQueries"][0]["diagnosticCriteria"]["version"]
        with self.assertRaisesRegex(ValueError, "case-001-query-001 diagnosticCriteria is missing 'version'"):
            self._build(_FakeExtractor({}), g=g)
        with self.assertRaisesRegex(ValueError, "diagnosticCriteria is missing 'version'"):
            self._build_example(g=g)

    def test_unsupported_criteria_version_fails_in_both_modes(self) -> None:
        g = _with_criteria_version(self.g, "0.0.0")
        message = "case-001-query-001 diagnosticCriteria version '0.0.0' is not supported; Person D supports '1.2.1'"
        with self.assertRaisesRegex(ValueError, message):
            self._build(_FakeExtractor({}), g=g)
        with self.assertRaisesRegex(ValueError, message):
            self._build_example(g=g)

    def test_label_map_digest_is_enforced(self) -> None:
        self.config["matching"]["label_map_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "label map SHA-256 mismatch"):
            self._build(_FakeExtractor({}))

    def test_extraction_errors_propagate(self) -> None:
        class _Broken(_FakeExtractor):
            def extract(self, image):
                raise RuntimeError("CUDA out of memory")

        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            self._build(_Broken({}))


class ExampleModeTests(unittest.TestCase):
    def test_example_mode_matches_canonical_expected_output(self) -> None:
        config = json.loads((COMPONENT / "configs/example.json").read_text(encoding="utf-8"))
        j_artifact = build_example_attributes(
            _load("E_rois.valid.json"), config
        )
        validate_artifact(j_artifact, "J.VisualAttributes")
        artifact = build_matching_artifact(
            j_artifact, _load("G_queries.valid.json"), config
        )
        validate_artifact(artifact, "H.MatchedROIs")
        self.assertEqual(_load("J_attributes.expected.json"), j_artifact)
        self.assertEqual(_load("H_matches.expected.json"), artifact)

    def test_cli_rejects_invalid_inputs_without_writing_h(self) -> None:
        RUN_ROOT.mkdir(parents=True, exist_ok=True)
        e, g = _load("E_rois.valid.json"), _load("G_queries.valid.json")
        with tempfile.TemporaryDirectory(dir=RUN_ROOT) as directory:
            for name, (e_doc, g_doc) in {
                "data_mode": (e, _with_evaluation_mode(g)),
                "geometry": (_with_negative_width(e), g),
                "criteria_version": (e, _with_criteria_version(g, "0.0.0")),
            }.items():
                e_path, g_path = Path(directory) / f"{name}_E.json", Path(directory) / f"{name}_G.json"
                e_path.write_text(json.dumps(e_doc), encoding="utf-8")
                g_path.write_text(json.dumps(g_doc), encoding="utf-8")
                j_path = Path(directory) / f"{name}_J.json"
                output = Path(directory) / f"{name}_H.json"
                extraction = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "components.person_d.visual_attribute_extraction",
                        "--input",
                        str(e_path),
                        "--output",
                        str(j_path),
                        "--config", "components/person_d/configs/example.json",
                    ],
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                )
                if name == "geometry":
                    self.assertNotEqual(0, extraction.returncode)
                    self.assertFalse(j_path.exists(), name)
                    self.assertFalse(output.exists(), name)
                    continue
                self.assertEqual(0, extraction.returncode, extraction.stderr)
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "components.person_d.matching_filter",
                        "--input",
                        str(j_path),
                        "--input",
                        str(g_path),
                        "--output",
                        str(output),
                        "--config",
                        "components/person_d/configs/example.json",
                    ],
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                )
                self.assertNotEqual(0, result.returncode, f"{name}: {result.stdout}")
                self.assertFalse(output.exists(), name)


if __name__ == "__main__":
    unittest.main()
