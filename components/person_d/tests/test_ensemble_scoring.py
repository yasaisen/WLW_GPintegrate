from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from components.person_d.ensemble_scoring import (
    NEUTRAL_OPTION,
    EnsembleFeature,
    MultiLabelSpec,
    absence_top_fraction,
    build_text_matrices,
    decide,
    feature_probabilities,
    load_ensemble_specs,
    multi_label_selection,
    multi_label_spec,
    not_assessable_evidence,
    option_probabilities,
    score_views,
)

ROOT = Path(__file__).resolve().parents[3]


def _document() -> dict:
    return {
        "version": "1.2.2",
        "conchScoring": {
            "promptTemplates": ["{}", "an image of {}."],
            "assessability": {
                "topFraction": 0.5,
                "nonAssessable": ["fat", "blur"],
                "groups": {
                    "cells": {"relevant": ["cells"], "attributes": ["Prominent_Nucleoli"]},
                },
            },
        },
        "visualAttrs": {
            "Cellular_and_Nuclear": {
                "Prominent_Nucleoli": {
                    "options": ["Absent", "Present", NEUTRAL_OPTION],
                    "visualRetrieval": {
                        "Absent": ["absent"],
                        "Present": ["present"],
                        NEUTRAL_OPTION: ["unable"],
                    },
                }
            }
        },
    }


def _unit(*values: float) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


class EnsembleScoringTest(unittest.TestCase):
    def test_specs_expand_templates_and_exclude_neutral(self) -> None:
        features, groups, top = load_ensemble_specs(_document())
        self.assertEqual(top, 0.5)
        self.assertEqual(features[0].options, ("Absent", "Present"))
        self.assertEqual(features[0].prompts[1], ("present", "an image of present."))
        self.assertEqual(groups["cells"].non_assessable, ("fat", "blur"))

    def test_unassigned_attribute_is_rejected(self) -> None:
        document = _document()
        document["conchScoring"]["assessability"]["groups"]["cells"]["attributes"] = ["Other"]
        with self.assertRaises(ValueError):
            load_ensemble_specs(document)

    def test_fallback_is_top_score_exactly_when_selected(self) -> None:
        selected, scores, decision = decide(["Absent", "Present"], np.asarray([0.3, 0.7]), 0.1)
        self.assertEqual(selected, ["Present"])
        self.assertAlmostEqual(scores["Present"], 0.63)
        self.assertAlmostEqual(scores[NEUTRAL_OPTION], 0.1)
        self.assertFalse(decision["fallback_used"])
        selected, scores, decision = decide(["Absent", "Present"], np.asarray([0.5, 0.5]), 0.6)
        self.assertEqual(selected, [NEUTRAL_OPTION])
        self.assertEqual(max(scores, key=scores.get), NEUTRAL_OPTION)
        self.assertTrue(decision["fallback_used"])

    def test_scoring_prefers_matching_prototype_and_relevant_tissue(self) -> None:
        features, groups, top = load_ensemble_specs(_document())
        embeddings = {
            "absent": _unit(1, 0, 0, 0), "an image of absent.": _unit(1, 0.1, 0, 0),
            "present": _unit(0, 1, 0, 0), "an image of present.": _unit(0.1, 1, 0, 0),
            "cells": _unit(0, 1, 0, 0), "fat": _unit(0, 0, 1, 0), "blur": _unit(0, 0, 0, 1),
        }
        option_mats, assess_mats = build_text_matrices(features, groups, embeddings)
        windows = np.stack([_unit(0.1, 1, 0, 0), _unit(0, 1, 0.2, 0)])
        views = {"global_pad": windows[:1], "native_s224": windows}
        probabilities = option_probabilities(views, option_mats["Prominent_Nucleoli"], 50.0)
        self.assertGreater(probabilities[1], probabilities[0])
        u = not_assessable_evidence(views, assess_mats["cells"], 50.0, top)
        self.assertLess(u, 0.05)
        values, predictions = score_views(
            features, option_mats, assess_mats, views, logit_scale=50.0, top_fraction=top
        )
        self.assertEqual(values["Cellular_and_Nuclear"]["Prominent_Nucleoli"], ["Present"])
        node = predictions["Cellular_and_Nuclear"]["Prominent_Nucleoli"]
        self.assertEqual(set(node["scores"]), {"Absent", "Present", NEUTRAL_OPTION})

    def test_absence_fallback_splits_presence_mass(self) -> None:
        document = _document()
        features, groups, top = load_ensemble_specs(document)
        self.assertEqual(features[0].absence_index, 0)
        prototypes = np.stack([_unit(1, 0, 0, 0), _unit(0, 1, 0, 0)]).astype(np.float32)
        views = {"global_pad": np.stack([_unit(0, 1, 0, 0)]), "native_s224": np.stack([_unit(0, 1, 0, 0), _unit(1, 0, 0, 0)])}
        p = feature_probabilities(features[0], views, prototypes, 50.0, 0.5)
        self.assertAlmostEqual(float(p.sum()), 1.0)
        self.assertGreater(p[1], 0.99)  # strongest unpadded window shows the finding
        q = feature_probabilities(features[0], views, prototypes, 50.0, None)
        self.assertLess(q[1], p[1])
        document["conchScoring"]["absence"] = {"topFraction": 0.25}
        self.assertEqual(absence_top_fraction(document), 0.25)
        document["conchScoring"]["absence"] = {"topFraction": 0}
        with self.assertRaises(ValueError):
            absence_top_fraction(document)

    def test_multi_label_selection_rules(self) -> None:
        morph = EnsembleFeature("c", "f", ("Absent", "A", "B", "C"), ((),) * 4, "g", 0, "morphology", 2)
        spec = MultiLabelSpec(0.5, True)
        scores = {"Absent": 0.4, "A": 0.3, "B": 0.2, "C": 0.1}
        self.assertEqual(multi_label_selection(morph, scores, "Absent", 0.05, spec), ["Absent"])
        scores = {"Absent": 0.29, "A": 0.3, "B": 0.2, "C": 0.1}
        self.assertEqual(multi_label_selection(morph, scores, "A", 0.05, spec), ["A", "B"])
        self.assertEqual(multi_label_selection(morph, scores, "A", 0.25, spec), ["A"])
        ordinal = EnsembleFeature("c", "g", ("Absent", "Mild", "Moderate", "Severe"), ((),) * 4, "g", 0, "ordinal", 1)
        scores = {"Absent": 0.0, "Mild": 0.4, "Moderate": 0.1, "Severe": 0.39}
        self.assertEqual(multi_label_selection(ordinal, scores, "Mild", 0.05, spec), ["Mild"])
        scores["Moderate"] = 0.3
        self.assertEqual(multi_label_selection(ordinal, scores, "Mild", 0.05, spec), ["Mild", "Moderate"])
        self.assertEqual(multi_label_selection(ordinal, scores, "Mild", 0.05, MultiLabelSpec(0.5, False)), ["Mild"])
        document = _document()
        document["conchScoring"]["multiLabel"] = {"ratio": 0.5, "ordinalAdjacent": True}
        self.assertEqual(multi_label_spec(document), spec)
        document["conchScoring"]["multiLabel"]["ratio"] = 2
        with self.assertRaises(ValueError):
            multi_label_spec(document)

    def test_production_prompt_metadata_is_valid(self) -> None:
        path = ROOT.parent / "reference/person_d/template_ref/visual_attribute_prompts.json"
        features, groups, _ = load_ensemble_specs(json.loads(path.read_text()))
        self.assertEqual(len(features), 24)
        self.assertTrue(all(NEUTRAL_OPTION not in f.options for f in features))


if __name__ == "__main__":
    unittest.main()
