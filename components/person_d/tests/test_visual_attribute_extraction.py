from __future__ import annotations

import json
import unittest
from copy import deepcopy
from pathlib import Path

from PIL import Image

from components.person_d.attribute_extractor import ExtractionResult
from components.person_d.visual_attribute_extraction import (
    build_native_artifact,
    extraction_provenance,
    load_prompt_document,
)
from contracts.runtime import validate_artifact


ROOT = Path(__file__).resolve().parents[3]


class _Reader:
    def read(self, stain, roi):
        del stain, roi
        return Image.new("RGB", (448, 448))


class _Extractor:
    def __init__(self, vocabulary):
        self.vocabulary = vocabulary

    def extract(self, image, *, current_mpp):
        del current_mpp
        values = {}
        predictions = {}
        for category, features in self.vocabulary.items():
            values[category] = {}
            predictions[category] = {}
            for feature, options in features.items():
                selected = next(value for value in options if value != "Absent")
                values[category][feature] = [selected]
                predictions[category][feature] = {
                    "prediction": [selected],
                    "decision": {
                        "algorithm": "legacy_v0_rule_based",
                        "selected_options": [selected],
                        "triggering_conditions": ["triggered_single_best_option"],
                        "parameters": {"test_fixture": True},
                    },
                    "scores": {
                        option: None if option == "Absent" else 0.8
                        for option in options
                    },
                    "query_scores": {
                        option: [] if option == "Absent" else [0.8, 0.8, 0.8]
                        for option in options
                    },
                }
        return ExtractionResult(
            values,
            predictions,
            image.size,
            image.size,
            image.size,
            1,
        )


class VisualAttributeArtifactTest(unittest.TestCase):
    def test_conch_only_j_is_contract_valid(self) -> None:
        config = json.loads(
            (ROOT / "components/person_d/configs/native.json").read_text()
        )
        _, prompt_document = load_prompt_document(config["extraction"])
        vocabulary = prompt_document["attributes"]
        e_artifact = json.loads(
            (ROOT / "components/person_c/examples/E_rois.expected.json").read_text()
        )
        # This test supplies pixels directly, so the fixture WSI path is irrelevant.
        artifact = build_native_artifact(
            deepcopy(e_artifact),
            config,
            extractor_factory=lambda: _Extractor(vocabulary),
            image_reader=_Reader(),
            extraction_info=extraction_provenance(
                config["extraction"], config["device"]
            ),
            vocabulary=vocabulary,
        )
        validate_artifact(artifact, "J.VisualAttributes")
        roi = artifact["payload"]["case_list"][0]["tissue_blocks"][0]["stains"][0]["roi_list"][0]
        self.assertEqual(set(roi["visualAttrs_info"]["models"]), {"CONCH"})
        self.assertGreater(roi["visualAttrs_info"]["inference"]["window_count"], 0)


if __name__ == "__main__":
    unittest.main()
