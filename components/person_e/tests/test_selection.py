from __future__ import annotations

import math
import random
import unittest

from components.person_e.selection import exact_two_medoids_1d, select_layer


def _brute_medoid_objective(scores: list[float]) -> float:
    values = sorted(set(float(score) for score in scores))
    return min(
        math.fsum(min(abs(score - left), abs(score - right)) for score in scores)
        for left in values
        for right in values
        if left < right
    )


class ExactTwoMedoidsTests(unittest.TestCase):
    def test_clear_two_groups_and_dual_cutoffs(self) -> None:
        partition = exact_two_medoids_1d(
            [0.1, 0.2, 0.6, 0.7], ["a", "b", "c", "d"]
        )
        self.assertEqual("ok", partition.status)
        self.assertEqual((False, False, True, True), partition.selected_high)
        self.assertEqual(0.1, partition.medoid_low)
        self.assertEqual(0.6, partition.medoid_high)
        self.assertAlmostEqual(0.2, partition.objective_total_l1)
        self.assertAlmostEqual(0.4, partition.cutoff_boundary)
        self.assertAlmostEqual(0.35, partition.cutoff_medoid_midpoint)

    def test_empty_single_and_all_equal_special_cases(self) -> None:
        empty = exact_two_medoids_1d([], [])
        self.assertEqual("no_input", empty.status)
        self.assertEqual((), empty.selected_high)

        single = exact_two_medoids_1d([0.73], ["only"])
        self.assertEqual("single_candidate", single.status)
        self.assertEqual((True,), single.selected_high)

        equal = exact_two_medoids_1d([0.5] * 4, list(range(4)))
        self.assertEqual("all_equal", equal.status)
        self.assertEqual((True, True, True, True), equal.selected_high)
        self.assertTrue(
            all(cluster == "undifferentiated" for cluster in equal.clusters)
        )

    def test_duplicate_scores_never_cross_clusters(self) -> None:
        scores = [0.40, 0.40, 0.40, 0.70, 0.70, 0.71]
        partition = exact_two_medoids_1d(scores, list(range(len(scores))))
        for value in set(scores):
            clusters = {
                partition.clusters[index]
                for index, score in enumerate(scores)
                if score == value
            }
            self.assertEqual(1, len(clusters))

    def test_even_groups_use_observed_lower_medians(self) -> None:
        partition = exact_two_medoids_1d(
            [0.1, 0.2, 0.6, 0.7], list(range(4))
        )
        self.assertEqual(0.1, partition.medoid_low)
        self.assertEqual(0.6, partition.medoid_high)

    def test_ties_follow_gap_then_minimum_high_cluster_size(self) -> None:
        size_tie = exact_two_medoids_1d([0.0, 0.5, 1.0], ["a", "b", "c"])
        self.assertEqual(2, size_tie.optimal_split_count)
        self.assertEqual("minimum_high_cluster_size", size_tie.tie_break_reason)
        self.assertEqual((False, False, True), size_tie.selected_high)

        gap_tie = exact_two_medoids_1d(
            [0.0, 0.0, 0.25, 0.25, 0.75], list(range(5))
        )
        self.assertEqual("maximum_boundary_gap", gap_tie.tie_break_reason)
        self.assertEqual((False, False, False, False, True), gap_tie.selected_high)

    def test_very_near_scores_remain_distinct(self) -> None:
        near = math.nextafter(0.5, 1.0)
        partition = exact_two_medoids_1d([0.5, near, 0.9], ["a", "b", "c"])
        self.assertEqual(3, partition.distinct_score_count)

    def test_random_small_inputs_match_independent_oracle(self) -> None:
        generator = random.Random(20261110)
        support = [-0.7, -0.2, -0.01, 0.0, 0.11, 0.4, 0.8, 0.91]
        for count in range(3, 13):
            for trial in range(80):
                scores = [generator.choice(support) for _ in range(count)]
                if len(set(scores)) < 2:
                    continue
                partition = exact_two_medoids_1d(
                    scores, [f"{trial}-{index}" for index in range(count)]
                )
                self.assertAlmostEqual(
                    _brute_medoid_objective(scores),
                    partition.objective_total_l1,
                    places=14,
                )

    def test_permutation_and_positive_affine_invariance(self) -> None:
        pairs = [
            ("a", -0.4),
            ("b", -0.2),
            ("c", 0.1),
            ("d", 0.3),
            ("e", 0.31),
        ]
        baseline = exact_two_medoids_1d(
            [score for _, score in pairs], [key for key, _ in pairs]
        )
        expected = {
            key
            for (key, _), selected in zip(pairs, baseline.selected_high)
            if selected
        }
        shuffled = [pairs[index] for index in (3, 0, 4, 1, 2)]
        permuted = exact_two_medoids_1d(
            [score for _, score in shuffled], [key for key, _ in shuffled]
        )
        actual = {
            key
            for (key, _), selected in zip(shuffled, permuted.selected_high)
            if selected
        }
        self.assertEqual(expected, actual)

        transformed = exact_two_medoids_1d(
            [0.5 * score + 0.1 for _, score in pairs],
            [key for key, _ in pairs],
        )
        affine = {
            key
            for (key, _), selected in zip(pairs, transformed.selected_high)
            if selected
        }
        self.assertEqual(expected, affine)

    def test_invalid_scores_and_duplicate_keys_fail_closed(self) -> None:
        for invalid in (float("nan"), float("inf"), float("-inf"), 1.0000001):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    exact_two_medoids_1d([0.1, invalid], ["a", "b"])
        with self.assertRaises(ValueError):
            exact_two_medoids_1d([0.1, 0.9], ["same", "same"])

    def test_selector_exposes_high_cluster_without_cap_or_fallback(self) -> None:
        result = select_layer(
            [
                {"score": score, "stable_key": f"roi-{index}"}
                for index, score in enumerate([0.1, 0.2, 0.8, 0.9])
            ]
        )
        self.assertEqual((2, 3), result.promoted_indices)
        self.assertEqual(2, result.summary["selected_count"])
        self.assertTrue(result.annotations[2]["assigned_as_ref"])
        self.assertEqual("KM2", result.annotations[2]["selection_source"])


if __name__ == "__main__":
    unittest.main()
