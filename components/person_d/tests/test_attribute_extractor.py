from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from components.person_d.attribute_extractor import (
    FeatureSpec,
    assign_from_option_matrices,
    load_prompt_specs,
    rescale_to_target_mpp,
    sliding_window_boxes,
)


class AttributeExtractorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.document = {
            "version": "1.2.1",
            "visualAttrs": {
                "Cellular_and_Nuclear": {
                    "Prominent_Nucleoli": {
                        "options": ["Absent", "Present", "Unable to confirm"],
                        "hasAbsent": True,
                        "visualRetrieval": {
                            "Absent": ["absent 0", "absent 1", "absent 2"],
                            "Present": ["present 0", "present 1", "present 2"],
                            "Unable to confirm": ["unable 0", "unable 1", "unable 2"],
                        },
                    }
                }
            },
        }

    def test_all_query_mode_uses_every_query_including_absent(self) -> None:
        specs, prompts = load_prompt_specs(
            self.document, query_text_mode="all", query_text_idx=2
        )
        self.assertEqual(
            prompts,
            [
                "absent 0", "absent 1", "absent 2",
                "present 0", "present 1", "present 2",
                "unable 0", "unable 1", "unable 2",
            ],
        )
        self.assertEqual(
            specs[0].prompts_by_option[0],
            ("Absent", ("absent 0", "absent 1", "absent 2")),
        )

    def test_index_mode_uses_selected_query_for_every_option(self) -> None:
        _, prompts = load_prompt_specs(
            self.document, query_text_mode="index", query_text_idx=2
        )
        self.assertEqual(prompts, ["absent 2", "present 2", "unable 2"])

    def test_v0_rule_assignment_preserves_raw_scores_and_audit(self) -> None:
        spec = FeatureSpec(
            "Cellular_and_Nuclear",
            "Prominent_Nucleoli",
            True,
            ("Absent", "Present", "Unable to confirm"),
            (
                ("Absent", ("absent",)),
                ("Present", ("present",)),
                ("Unable to confirm", ("unable",)),
            ),
        )
        absent = np.asarray([[0, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=np.float32)
        present = np.asarray([[0, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=np.float32)
        unable = np.zeros((3, 3), dtype=np.float32)
        matrices = {
            (spec.category, spec.feature, "Absent"): absent,
            (spec.category, spec.feature, "Present"): present,
            (spec.category, spec.feature, "Unable to confirm"): unable,
        }
        maxima = {
            key: [float(np.max(value))] for key, value in matrices.items()
        }
        values, predictions = assign_from_option_matrices(
            [spec], matrices, maxima, query_text_mode="index", query_text_idx=2
        )
        self.assertEqual(
            values[spec.category][spec.feature], ["Present"]
        )
        node = predictions[spec.category][spec.feature]
        self.assertEqual("legacy_v0_rule_based", node["decision"]["algorithm"])
        self.assertEqual(1.0, node["scores"]["Present"])
        self.assertIn(
            "option_metrics", node["decision"]["parameters"]
        )

    def test_reference_window_order_and_mpp_rescale(self) -> None:
        self.assertEqual(
            sliding_window_boxes(560, 504, 448, 56),
            [
                (0, 0, 448, 448),
                (56, 0, 504, 448),
                (112, 0, 560, 448),
                (0, 56, 448, 504),
                (56, 56, 504, 504),
                (112, 56, 560, 504),
            ],
        )
        image = Image.new("RGB", (100, 80))
        resized = rescale_to_target_mpp(image, [1.0, 0.5], 0.5)
        self.assertEqual(resized.size, (200, 80))


if __name__ == "__main__":
    unittest.main()
