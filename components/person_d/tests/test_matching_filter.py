from __future__ import annotations

import unittest

from components.person_d.matching_filter import evaluate_must_conditions


class MatchingFilterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.criteria = {
            "visualAttrs": {
                "Category": {
                    "FeatureA": {
                        "conditions": {
                            "Required": "Must_True",
                            "Other": "High_Possibly_True",
                        }
                    },
                    "FeatureB": {
                        "conditions": {
                            "Forbidden": "Must_False",
                            "Allowed": "Low_Possibly_True",
                        }
                    },
                }
            }
        }

    def test_strict_must_conditions_are_roi_level(self) -> None:
        passed = {
            "Category": {"FeatureA": ["Required"], "FeatureB": ["Allowed"]}
        }
        failed = {
            "Category": {"FeatureA": ["Other"], "FeatureB": ["Forbidden"]}
        }
        self.assertEqual(evaluate_must_conditions(passed, self.criteria)[:2], (True, True))
        self.assertEqual(evaluate_must_conditions(failed, self.criteria)[:2], (False, False))

    def test_soft_conditions_do_not_select_or_reject(self) -> None:
        observed = {
            "Category": {"FeatureA": ["Other"], "FeatureB": ["Allowed"]}
        }
        true_passed, false_passed, _, failed = evaluate_must_conditions(
            observed, self.criteria
        )
        self.assertFalse(true_passed)
        self.assertTrue(false_passed)
        self.assertEqual(failed, ["missing:Category.FeatureA=Required"])


if __name__ == "__main__":
    unittest.main()
