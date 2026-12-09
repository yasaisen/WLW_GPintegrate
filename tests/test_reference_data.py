from __future__ import annotations

import unittest

from components.person_a.reference_data import load_visual_template
from contracts.paths import REFERENCE_ROOT


PERSON_A_REFERENCE = REFERENCE_ROOT / "person_a/template_ref"


class ReferenceDataTests(unittest.TestCase):
    def test_inference_template_is_condition_free_and_integrity_verified(self) -> None:
        path = PERSON_A_REFERENCE / "visual_attribute_template_v1.2.1.json"
        template, provenance = load_visual_template(path)
        self.assertTrue(provenance["integrity_verified"])
        self.assertEqual("1.2.1", template["version"])
        self.assertEqual("visualAttributeTemplate", template["type"])
        self.assertEqual(
            "ordinal",
            template["visualAttrs"]["Cellular_and_Nuclear"]["Polarity"]["type"],
        )
        for features in template["visualAttrs"].values():
            for definition in features.values():
                self.assertNotIn("conditions", definition)


if __name__ == "__main__":
    unittest.main()
