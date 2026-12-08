from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from components.person_a.histologic_type_classifier import classify_histologic_type
from components.person_a.prepare_case_list import build_case_list
from components.person_a.reference_data import load_dx_candidates
from components.person_a.report_decompose import build_artifact
from contracts.histologic_type import (
    ATYPICAL_DUCTAL_HYPERPLASIA,
    DUCTAL_CARCINOMA_IN_SITU,
    FLAT_EPITHELIAL_ATYPIA,
    HISTOLOGIC_TYPE_CLASSES,
    INVASIVE_CARCINOMA,
    NORMAL,
    OTHERS,
    PATHOLOGICAL_BENIGN,
    USUAL_DUCTAL_HYPERPLASIA,
)
from contracts.paths import REFERENCE_ROOT
from contracts.runtime import validate_artifact, validate_case_list_input


class ReportExtractionTests(unittest.TestCase):
    def test_histologic_type_uses_the_canonical_classes(self) -> None:
        examples = {
            "negative for malignancy": NORMAL,
            "sclerosing adenosis": PATHOLOGICAL_BENIGN,
            "usual ductal hyperplasia": USUAL_DUCTAL_HYPERPLASIA,
            "flat epithelial atypia": FLAT_EPITHELIAL_ATYPIA,
            "atypical ductal hyperplasia": ATYPICAL_DUCTAL_HYPERPLASIA,
            "ductal carcinoma in situ": DUCTAL_CARCINOMA_IN_SITU,
            "invasive ductal carcinoma": INVASIVE_CARCINOMA,
            "fibroadenoma": OTHERS,
            "carcinoma": OTHERS,
        }
        self.assertEqual(8, len(HISTOLOGIC_TYPE_CLASSES))
        for raw_text, expected in examples.items():
            with self.subTest(raw_text=raw_text):
                self.assertEqual(expected, classify_histologic_type(raw_text))

    def test_packaged_candidates_restrict_only_histologic_type(self) -> None:
        candidate_path = (
            REFERENCE_ROOT
            / "person_a/template_ref/DxStructuredCandidates_integrated.json"
        )
        structured_report, _ = load_dx_candidates(candidate_path)
        catalog = structured_report["DxItems"]
        self.assertEqual(
            list(HISTOLOGIC_TYPE_CLASSES),
            catalog["Histologic_Type"]["DxResultCls"],
        )
        self.assertEqual(25, len(catalog))
        for name, definition in catalog.items():
            if name == "Histologic_Type":
                self.assertEqual("categorical", definition["optionTypes"])
            else:
                self.assertEqual([], definition["DxResultCls"])
                self.assertEqual("free_text", definition["optionTypes"])

    def test_b_is_normalized_to_case_list_before_single_case_d(self) -> None:
        histologic = "Invasive carcinoma of no special type (ductal)."
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            table_path = directory / "reports.csv"
            with table_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "case_id",
                        "report_id",
                        "report_text",
                        "wsi_id",
                        "stain_type",
                        "wsi_path",
                        "block_id",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "case_id": "case-raw-001",
                        "report_id": "report-raw-001",
                        "report_text": (
                            "Pathologic diagnosis:\n"
                            "1. Breast, left, core needle biopsy -- Invasive "
                            "ductal carcinoma.\n"
                            "Prognostic and predictive factor:\n"
                            f"1. Histologic Type: {histologic}\n"
                            "Gross description:\nSynthetic fixture."
                        ),
                        "wsi_id": "case-raw-001-he",
                        "stain_type": "HE",
                        "wsi_path": "/data/case-raw-001-he.svs",
                        "block_id": "A",
                    }
                )

            manifest = {
                "contract": "B.ReportTables",
                "schema_version": "1.0",
                "artifact_id": "raw-table-test",
                "payload": {
                    "tables": [
                        {
                            "table_idx": 0,
                            "table_type": "VGHTC2024",
                            "table_path": table_path.name,
                        }
                    ]
                },
            }
            case_list, skipped = build_case_list(
                manifest,
                directory,
                {"dx_item_list": ["Histologic_Type"]},
            )
            validate_case_list_input(case_list, single_case=True)
            self.assertEqual([], skipped)

            config = {
                "component_version": "person-a/report-decompose:0.10.0-test",
                "dx_candidates_path": str(
                    REFERENCE_ROOT
                    / "person_a/template_ref/DxStructuredCandidates_integrated.json"
                ),
                "histologic_report_mapping_path": str(
                    REFERENCE_ROOT
                    / "person_a/template_ref/Histologic_Type_mappingTable.json"
                ),
            }
            artifact = build_artifact(case_list, config)
            validate_artifact(artifact, "D.DxPairs")
            case_payload = artifact["payload"]["case_list"][0]
            item = case_payload["structured_report"]["DxItems"]["Histologic_Type"]
            self.assertEqual(INVASIVE_CARCINOMA, item["DxResultCls"])
            self.assertEqual(histologic.rstrip("."), item["DxResultTxt"])
            self.assertEqual(["A"], item["referenceBlock"])
            self.assertEqual(["case-raw-001-he"], item["referenceWSI"])


if __name__ == "__main__":
    unittest.main()
