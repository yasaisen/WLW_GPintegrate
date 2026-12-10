from __future__ import annotations

import unittest

from components.person_d.matching_filter import POLICY, evaluate_condition_hits


class MatchingFilterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.criteria = {
            "visualAttrs": {
                "Category": {
                    "FeatureA": {
                        "conditions": {
                            "Required": "Must_True",
                            "Other": "High_Possibly_True",
                            "Ignored": "Negligible",
                        }
                    },
                    "FeatureB": {
                        "conditions": {
                            "Forbidden": "Must_False",
                            "Allowed": "Low_Possibly_True",
                            "Silent": "Not_Mentioned",
                        }
                    },
                }
            }
        }

    def test_policy_name(self) -> None:
        self.assertEqual(POLICY, "positive_non_null_condition_hit")

    def test_any_positive_hit_selects_and_must_false_does_not_veto(self) -> None:
        for positive in ("Required", "Other"):
            hits = evaluate_condition_hits(
                {"Category": {"FeatureA": [positive], "FeatureB": ["Forbidden"]}},
                self.criteria,
            )
            self.assertTrue(hits["selected"])
            self.assertEqual(hits["reason"], "positive_non_null_hit")
            self.assertEqual(hits["n_positive_hits"], 1)
            self.assertEqual(hits["n_must_false_hits"], 1)
            self.assertEqual(hits["score"], 0.5)

    def test_low_possibly_true_alone_selects(self) -> None:
        hits = evaluate_condition_hits(
            {"Category": {"FeatureB": ["Allowed"]}}, self.criteria
        )
        self.assertTrue(hits["selected"])
        self.assertEqual(hits["matched_attributes"], ["Category.FeatureB=Allowed:Low_Possibly_True"])

    def test_must_false_without_positive_rejects(self) -> None:
        hits = evaluate_condition_hits(
            {"Category": {"FeatureA": ["Ignored"], "FeatureB": ["Forbidden"]}},
            self.criteria,
        )
        self.assertFalse(hits["selected"])
        self.assertEqual(hits["reason"], "no_positive_hit_must_false_present")
        self.assertEqual(hits["failed_attributes"], ["Category.FeatureB=Forbidden:Must_False"])
        self.assertEqual(hits["score"], 0.0)

    def test_neutral_only_rejects(self) -> None:
        hits = evaluate_condition_hits(
            {
                "Category": {
                    "FeatureA": ["Ignored", "Unable to confirm"],
                    "FeatureB": ["Silent"],
                }
            },
            self.criteria,
        )
        self.assertFalse(hits["selected"])
        self.assertEqual(hits["reason"], "no_positive_or_must_false_hit")
        self.assertEqual(hits["n_observed_labels"], 3)

    def test_criteria_without_informative_conditions_rejects_everything(self) -> None:
        criteria = {
            "visualAttrs": {
                "Category": {"FeatureA": {"conditions": {"Required": "Not_Mentioned"}}}
            }
        }
        hits = evaluate_condition_hits({"Category": {"FeatureA": ["Required"]}}, criteria)
        self.assertFalse(hits["selected"])

    def test_multilabel_counts_each_label_once_and_score_is_share(self) -> None:
        hits = evaluate_condition_hits(
            {
                "Category": {
                    "FeatureA": ["Required", "Other", "Required"],
                    "FeatureB": ["Forbidden", "Silent"],
                }
            },
            self.criteria,
        )
        self.assertTrue(hits["selected"])
        self.assertEqual(hits["n_positive_hits"], 2)
        self.assertEqual(hits["n_must_false_hits"], 1)
        self.assertEqual(hits["n_observed_labels"], 4)
        self.assertEqual(hits["score"], 0.5)

    def test_no_predictions_rejects_with_zero_score(self) -> None:
        hits = evaluate_condition_hits({}, self.criteria)
        self.assertFalse(hits["selected"])
        self.assertEqual(hits["score"], 0.0)



class NullOptionRuleTest(unittest.TestCase):
    """person_d 2.4.0: positive hits on null (exclusion-type) options do not select."""

    def setUp(self) -> None:
        self.null_options = {"Cat": {"Necrosis": ["Absent"], "Atypia": ["Absent"]}}

    def criteria(self, dx_result: str) -> dict:
        return {
            "DxResult": dx_result,
            "visualAttrs": {
                "Cat": {
                    "Necrosis": {"conditions": {"Absent": "Must_True", "Comedo": "Must_False"}},
                    "Atypia": {"conditions": {"Absent": "High_Possibly_True", "Severe": "Low_Possibly_True"}},
                }
            },
        }

    def test_only_null_positive_hits_reject(self) -> None:
        hits = evaluate_condition_hits(
            {"Cat": {"Necrosis": ["Absent"], "Atypia": ["Absent"]}},
            self.criteria("Invasive Carcinoma(IC)"),
            self.null_options,
        )
        self.assertFalse(hits["selected"])
        self.assertEqual(hits["reason"], "only_null_option_positive_hits")
        self.assertEqual(hits["n_positive_null_hits"], 2)
        self.assertEqual(hits["n_positive_non_null_hits"], 0)
        self.assertEqual(hits["n_positive_hits"], 2)
        self.assertEqual(hits["score"], 0.0)

    def test_non_null_positive_hit_selects_even_with_null_hits(self) -> None:
        hits = evaluate_condition_hits(
            {"Cat": {"Necrosis": ["Absent"], "Atypia": ["Severe"]}},
            self.criteria("Invasive Carcinoma(IC)"),
            self.null_options,
        )
        self.assertTrue(hits["selected"])
        self.assertEqual(hits["reason"], "positive_non_null_hit")
        self.assertEqual(hits["score"], 0.5)
        self.assertFalse(hits["null_exempt"])

    def test_normal_criteria_are_exempt(self) -> None:
        for dx_result in ("Normal(N)", "Normal Tissue(N)"):
            hits = evaluate_condition_hits(
                {"Cat": {"Necrosis": ["Absent"], "Atypia": ["Absent"]}},
                self.criteria(dx_result),
                self.null_options,
            )
            self.assertTrue(hits["selected"], dx_result)
            self.assertTrue(hits["null_exempt"])
            self.assertEqual(hits["reason"], "normal_exempt_positive_hit")
            self.assertEqual(hits["score"], 1.0)

    def test_must_false_still_never_vetoes(self) -> None:
        hits = evaluate_condition_hits(
            {"Cat": {"Necrosis": ["Comedo"], "Atypia": ["Severe"]}},
            self.criteria("Ductal Carcinoma in Situ(DCIS)"),
            self.null_options,
        )
        self.assertTrue(hits["selected"])
        self.assertEqual(hits["n_must_false_hits"], 1)

    def test_without_null_options_reproduces_any_positive_rule(self) -> None:
        hits = evaluate_condition_hits(
            {"Cat": {"Necrosis": ["Absent"]}}, self.criteria("Invasive Carcinoma(IC)")
        )
        self.assertTrue(hits["selected"])

    def test_production_reference_loads_and_matches_hash(self) -> None:
        import json
        from pathlib import Path

        from components.person_d.matching_filter import load_null_options

        config = json.loads(
            (Path(__file__).resolve().parents[1] / "configs" / "native.json").read_text(encoding="utf-8")
        )
        null_options, provenance = load_null_options(config["matching"])
        self.assertEqual(null_options["Special_Features"]["Necrosis"], ["Absent"])
        self.assertEqual(null_options["Cellular_and_Nuclear"]["Cell_Pleomorphism"], [])
        self.assertEqual(sum(len(v) for f in null_options.values() for v in f.values()), 14)
        self.assertEqual(len(provenance["sha256"]), 64)

if __name__ == "__main__":
    unittest.main()
