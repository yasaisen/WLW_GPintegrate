from __future__ import annotations

import json
import unittest
from pathlib import Path

from components.person_d import matching_filter
from components.person_d.matching_filter import LabelMap, MatchingSettings, evaluate_attribute


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LABEL_MAP = {
    "criteria_version": "1.2.1",
    "global_aliases": {"N/A": ["Unable to confirm"]},
    "attribute_aliases": {
        "Architecture.Pattern": {"Single file": ["Single-file/Linear cords"]},
        "Cellular_and_Nuclear.Epithelial_Cell_Shape": {
            "Cuboidal/Columnar": ["Cuboidal", "Columnar"]
        },
    },
}
SETTINGS = {
    "condition_weights": {
        "Must_True": 1.0,
        "High_Possibly_True": 1.0,
        "Low_Possibly_True": -1.0,
        "Must_False": -1.0,
    },
    "min_evaluated_attributes": 1,
}
SUPPORTING = {
    "Cellular_and_Nuclear": {
        "Cytological_Atypia": ["High-grade/Severe"],
        "Chromatin": ["Hyperchromatic"],
        "Cell_Pleomorphism": ["Moderate"],
    }
}


def histologic_criteria() -> dict:
    g = json.loads((EXAMPLES / "G_queries.valid.json").read_text(encoding="utf-8"))
    record = g["payload"]["case_list"][0]["structured_report"]["DxItems"]["Histologic_Type"]
    return record["visualAttrQueries"][0]["diagnosticCriteria"]


def full_vocabulary(criteria: dict) -> dict:
    """A vocabulary that has one label for every criteria option, so every option is reachable."""

    return {
        category: {attribute: list(spec["options"]) for attribute, spec in attributes.items()}
        for category, attributes in criteria["visualAttrs"].items()
    }


def match_query(
    extracted,
    criteria,
    label_map,
    settings,
    vocabulary=None,
    model_predictions=None,
):
    if vocabulary is None:
        vocabulary = full_vocabulary(criteria)
    return matching_filter.match_query(
        extracted,
        criteria,
        label_map,
        settings,
        vocabulary,
        model_predictions=model_predictions,
    )


def condition_criteria(**conditions: str) -> dict:
    return {
        "version": "1.2.1",
        "visualAttrs": {
            "Test": {
                attribute: {
                    "options": [f"{attribute}_value"],
                    "conditions": {f"{attribute}_value": condition},
                }
                for attribute, condition in conditions.items()
            }
        },
    }


class MatchingFilterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.criteria = histologic_criteria()
        self.label_map = LabelMap.from_document(LABEL_MAP)
        self.settings = MatchingSettings.from_config(SETTINGS)

    def test_label_resolution_uses_alias_then_exact_then_case_insensitive(self) -> None:
        pattern = self.criteria["visualAttrs"]["Architecture"]["Pattern"]["options"]
        resolve = self.label_map.resolve
        self.assertEqual(["Unable to confirm"], resolve("Architecture.Pattern", "N/A", pattern))
        self.assertEqual(
            ["Single-file/Linear cords"], resolve("Architecture.Pattern", "Single file", pattern)
        )
        self.assertEqual(["Solid"], resolve("Architecture.Pattern", "Solid", pattern))
        self.assertEqual(
            ["Micropapillary"], resolve("Architecture.Pattern", "micropapillary", pattern)
        )
        self.assertEqual([], resolve("Architecture.Pattern", "one to several layers", pattern))

    def test_alias_to_options_with_different_conditions_is_ambiguous(self) -> None:
        spec = self.criteria["visualAttrs"]["Cellular_and_Nuclear"]["Epithelial_Cell_Shape"]
        result = evaluate_attribute(
            ["Cuboidal/Columnar"],
            spec,
            "Cellular_and_Nuclear.Epithelial_Cell_Shape",
            self.label_map,
        )
        self.assertEqual("ambiguous_label", result["status"])

    def test_six_condition_allowlist(self) -> None:
        expected = {
            "Must_True": True,
            "Must_False": False,
            "High_Possibly_True": True,
            "Low_Possibly_True": True,
            "Negligible": False,
            "Not_Mentioned": False,
        }
        for condition, should_select in expected.items():
            with self.subTest(condition=condition):
                criteria = condition_criteria(Feature=condition)
                result = match_query(
                    {"Test": {"Feature": []}},
                    criteria,
                    self.label_map,
                    self.settings,
                    model_predictions={
                        "PLIP": {"Test": {"Feature": {"prediction": "Feature_value"}}},
                        "CONCH": {"Test": {"Feature": {"prediction": None}}},
                    },
                )
                expected_outcome = (
                    ("selected", "informative_visual_attributes_forwarded")
                    if should_select
                    else ("skipped", "insufficient_visual_evidence")
                )
                self.assertEqual(expected_outcome, (result["status"], result["reason"]))
                self.assertEqual(1 if should_select else 0, result["forwarded_count"])
                self.assertEqual(
                    ["Test.Feature"] if should_select else [],
                    result["forwarded_attributes"],
                )
                self.assertEqual("PLIP", result["condition_hits"][condition][0]["model"])

    def test_non_passing_hit_does_not_veto_passing_hit(self) -> None:
        criteria = condition_criteria(
            Positive="Low_Possibly_True",
            Negative="Must_False",
        )
        result = match_query(
            {"Test": {"Positive": [], "Negative": []}},
            criteria,
            self.label_map,
            self.settings,
            model_predictions={
                "PLIP": {
                    "Test": {
                        "Positive": {"prediction": "Positive_value"},
                        "Negative": {"prediction": "Negative_value"},
                    }
                }
            },
        )
        self.assertEqual("selected", result["status"])
        self.assertEqual(["Test.Positive"], result["forwarded_attributes"])
        self.assertTrue(result["condition_hits"]["Must_False"])

    def test_unverified_must_and_signed_score_are_audit_only(self) -> None:
        result = match_query(SUPPORTING, self.criteria, self.label_map, self.settings)
        self.assertEqual(
            ("selected", "informative_visual_attributes_forwarded"),
            (result["status"], result["reason"]),
        )
        self.assertEqual(3, result["forwarded_count"])
        self.assertFalse(result["must_true_passed"])
        self.assertTrue(result["must_true_unverified"])

    def test_model_disagreement_is_insufficient_evidence(self) -> None:
        result = match_query(
            {"Cellular_and_Nuclear": {"Chromatin": [], "Cell_Pleomorphism": []}},
            self.criteria,
            self.label_map,
            self.settings,
        )
        self.assertEqual(("skipped", "insufficient_visual_evidence"), (result["status"], result["reason"]))
        self.assertEqual(
            "models_disagree",
            result["attributes"]["Cellular_and_Nuclear.Chromatin"]["status"],
        )

    def test_one_model_can_forward_when_models_disagree(self) -> None:
        criteria = {
            "version": "1.2.1",
            "visualAttrs": {
                "Test": {
                    "Feature": {
                        "options": ["positive", "negative"],
                        "conditions": {
                            "positive": "High_Possibly_True",
                            "negative": "Must_False",
                        },
                    }
                }
            },
        }
        result = match_query(
            {"Test": {"Feature": []}},
            criteria,
            self.label_map,
            self.settings,
            model_predictions={
                "PLIP": {"Test": {"Feature": {"prediction": "positive"}}},
                "CONCH": {"Test": {"Feature": {"prediction": "negative"}}},
            },
        )
        self.assertEqual("selected", result["status"])
        self.assertEqual(["Test.Feature"], result["forwarded_attributes"])
        self.assertTrue(result["condition_hits"]["Must_False"])

    def test_criteria_version_must_match_label_map(self) -> None:
        criteria = {**self.criteria, "version": "9.9.9"}
        with self.assertRaisesRegex(ValueError, "criteria_version"):
            match_query({}, criteria, self.label_map, self.settings)

    def test_invalid_settings_fail(self) -> None:
        for broken in (
            {**SETTINGS, "min_evaluated_attributes": 0},
            {**SETTINGS, "condition_weights": {"Must_True": 2.0}},
            {**SETTINGS, "selection_policy": "unknown"},
            {**SETTINGS, "score_threshold": 0.0},
            {**SETTINGS, "unverified_must_true": "skip"},
        ):
            with self.assertRaises(ValueError):
                MatchingSettings.from_config(broken)


if __name__ == "__main__":
    unittest.main()
