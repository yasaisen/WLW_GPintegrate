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
        self.assertEqual(POLICY, "any_positive_condition_hit")

    def test_any_positive_hit_selects_and_must_false_does_not_veto(self) -> None:
        for positive in ("Required", "Other"):
            hits = evaluate_condition_hits(
                {"Category": {"FeatureA": [positive], "FeatureB": ["Forbidden"]}},
                self.criteria,
            )
            self.assertTrue(hits["selected"])
            self.assertEqual(hits["reason"], "positive_condition_hit")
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


if __name__ == "__main__":
    unittest.main()
