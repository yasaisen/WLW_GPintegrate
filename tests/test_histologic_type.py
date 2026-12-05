from __future__ import annotations

import json
from pathlib import Path
import unittest

from contracts.histologic_type import (
    ATYPICAL_DUCTAL_HYPERPLASIA,
    DUCTAL_CARCINOMA_IN_SITU,
    FLAT_EPITHELIAL_ATYPIA,
    INVASIVE_CARCINOMA,
    NORMAL,
    OTHERS,
    PATHOLOGICAL_BENIGN,
    USUAL_DUCTAL_HYPERPLASIA,
    canonicalize_histologic_type,
    canonicalize_label_text,
)
from contracts.runtime import ContractError, validate_artifact
from contracts.paths import RUN_ROOT
from pipeline.run_pipeline import (
    _build_structured_report_artifact,
    _canonicalize_input_dx_result,
)


ROOT = Path(__file__).resolve().parents[1]


class HistologicTypeVocabularyTests(unittest.TestCase):
    def test_legacy_input_labels_are_canonicalized_at_ingress(self) -> None:
        aliases = {
            "N": NORMAL,
            "PB": PATHOLOGICAL_BENIGN,
            "UDH": USUAL_DUCTAL_HYPERPLASIA,
            "FEA": FLAT_EPITHELIAL_ATYPIA,
            "ADH": ATYPICAL_DUCTAL_HYPERPLASIA,
            "DCIS": DUCTAL_CARCINOMA_IN_SITU,
            "IC": INVASIVE_CARCINOMA,
            "OTHER": OTHERS,
            "AMBIGUOUS": OTHERS,
            "Normal Tissue(N)": NORMAL,
        }
        for legacy, expected in aliases.items():
            with self.subTest(legacy=legacy):
                self.assertEqual(
                    expected,
                    canonicalize_histologic_type(legacy, context="test input"),
                )
                self.assertEqual(
                    expected,
                    _canonicalize_input_dx_result(
                        "Histologic_Type", legacy, context="test input"
                    ),
                )

    def test_unknown_histologic_type_is_others(self) -> None:
        self.assertEqual(
            OTHERS,
            canonicalize_histologic_type(
                "unrecognized diagnosis", context="test input"
            ),
        )

    def test_narrative_text_is_not_rewritten(self) -> None:
        narrative = "Focal DCIS is present in the submitted specimen."
        self.assertEqual(narrative, canonicalize_label_text(narrative))

    def test_internal_artifact_rejects_legacy_class(self) -> None:
        path = (
            ROOT
            / "components/person_b/examples/knowledge_retrieval/D_dx_pairs.valid.json"
        )
        artifact = json.loads(path.read_text(encoding="utf-8"))
        validate_artifact(artifact, "D.DxPairs")
        artifact["payload"]["case_list"][0]["structured_report"]["DxItems"][
            "Histologic_Type"
        ]["DxResultCls"] = "IC"
        with self.assertRaisesRegex(ContractError, "canonical|must be one of"):
            validate_artifact(artifact, "D.DxPairs")

    def test_internal_artifact_rejects_legacy_label_text(self) -> None:
        path = (
            ROOT
            / "components/person_b/examples/knowledge_retrieval/D_dx_pairs.valid.json"
        )
        artifact = json.loads(path.read_text(encoding="utf-8"))
        artifact["payload"]["case_list"][0]["structured_report"]["DxItems"][
            "Histologic_Type"
        ]["DxResultTxt"] = "IC"
        with self.assertRaisesRegex(ContractError, "legacy Histologic Type"):
            validate_artifact(artifact, "D.DxPairs")

    def test_structured_report_adapter_never_persists_legacy_label(self) -> None:
        source_path = (
            ROOT
            / "components/person_a/examples/report_decompose/case_list.valid.json"
        )
        source = json.loads(source_path.read_text(encoding="utf-8"))
        source["DxItem_list"] = ["Histologic_Type"]
        source_report = {
            "reportType": "Biopsy",
            "reportSubTypes": [],
            "DxItems": {
                "Histologic_Type": {
                    "DxResultCls": "IC",
                    "DxResultTxt": "IC",
                    "DxResultRawTxt": "IC",
                }
            },
        }
        artifact = _build_structured_report_artifact(
            source,
            source_report,
            RUN_ROOT / "input/pipeline/legacy-structured.json",
        )
        validate_artifact(artifact, "D.DxPairs")
        record = artifact["payload"]["case_list"][0]["structured_report"][
            "DxItems"
        ]["Histologic_Type"]
        self.assertEqual(INVASIVE_CARCINOMA, record["DxResultCls"])
        self.assertEqual(INVASIVE_CARCINOMA, record["DxResultTxt"])
        self.assertEqual(INVASIVE_CARCINOMA, record["DxResultRawTxt"])
        self.assertNotIn("raw_DxResultCls", record)


if __name__ == "__main__":
    unittest.main()
