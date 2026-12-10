from __future__ import annotations

import unittest

from components.person_a.reference_data import load_report_histologic_mapping
from components.person_a.report_decompose import _wlw_histologic_class, build_artifact
from contracts.histologic_type import (
    ATYPICAL_DUCTAL_HYPERPLASIA,
    DUCTAL_CARCINOMA_IN_SITU,
    FLAT_EPITHELIAL_ATYPIA,
    INVASIVE_CARCINOMA,
    NORMAL,
    OTHERS,
    PATHOLOGICAL_BENIGN,
    USUAL_DUCTAL_HYPERPLASIA,
)
from contracts.paths import REFERENCE_ROOT
from contracts.runtime import validate_artifact, validate_case_list_input


def _source(hospital: str, report: str, items: list[str]) -> dict:
    return {
        "DxItem_list": items,
        "case_list": [
            {
                "sample_idx": 0,
                "case_id": f"synthetic-{hospital.lower()}",
                "hospital": hospital,
                "patient_info": {},
                "date": "",
                "source": {"fixture": "synthetic-rule-test"},
                "organ": "Breast",
                "report_raw_content": report,
                "tissue_blocks": [
                    {
                        "block_id": "A",
                        "stains": [
                            {
                                "stain_id": "synthetic-he",
                                "stain_type": "HE",
                                "filename": "synthetic-he.svs",
                                "filepath": "/synthetic/synthetic-he.svs",
                                "memo": "",
                            },
                            {
                                "stain_id": "synthetic-er",
                                "stain_type": "ER",
                                "filename": "synthetic-er.svs",
                                "filepath": "/synthetic/synthetic-er.svs",
                                "memo": "",
                            },
                            {
                                "stain_id": "synthetic-pr",
                                "stain_type": "PR",
                                "filename": "synthetic-pr.svs",
                                "filepath": "/synthetic/synthetic-pr.svs",
                                "memo": "",
                            },
                        ],
                        "memo": "",
                    }
                ],
                "memo": "",
            }
        ],
    }


def _config() -> dict:
    return {
        "component_version": "person-a/report-decompose:rule-test",
        "asset_integrity": "enforce",
        "dx_candidates_path": str(
            REFERENCE_ROOT
            / "person_a/template_ref/DxStructuredCandidates_integrated.json"
        ),
        "histologic_report_mapping_path": str(
            REFERENCE_ROOT
            / "person_a/template_ref/Histologic_Type_mappingTable.json"
        ),
    }


class RuleReportDecomposerTests(unittest.TestCase):
    def test_lab19_histologic_results_map_to_wlw_output_classes(self) -> None:
        expected = {
            "Usual ductal hyperplasia": USUAL_DUCTAL_HYPERPLASIA,
            "Columnar cell lesions, including flat epithelial atypia": FLAT_EPITHELIAL_ATYPIA,
            "Atypical ductal hyperplasia": ATYPICAL_DUCTAL_HYPERPLASIA,
            "Ductal carcinoma in situ": DUCTAL_CARCINOMA_IN_SITU,
            "Invasive breast carcinoma of no special type": INVASIVE_CARCINOMA,
            "Sclerosing adenosis": PATHOLOGICAL_BENIGN,
            "Negative for malignancy": NORMAL,
            "Fibroadenoma": OTHERS,
            "Carcinoma, NOS": OTHERS,
        }
        report_mapping, _ = load_report_histologic_mapping(
            _config()["histologic_report_mapping_path"]
        )
        for lab19_result, output_class in expected.items():
            with self.subTest(lab19_result=lab19_result):
                self.assertEqual(
                    output_class,
                    _wlw_histologic_class(lab19_result, report_mapping),
                )

    def _build(self, source: dict) -> dict:
        validate_case_list_input(source, single_case=True)
        artifact = build_artifact(source, _config())
        validate_artifact(artifact, "D.DxPairs")
        self.assertFalse(
            artifact["payload"]["reference_versions"]["report_decomposer"][
                "model_used"
            ]
        )
        return artifact

    def test_vghtc_uses_lab19_sections_and_value_rules(self) -> None:
        report = (
            "Pathologic diagnosis:\n"
            "1. Breast, left, core needle biopsy -- Invasive ductal carcinoma, "
            "Nottingham grade 2.\n"
            "Prognostic and predictive factor:\n"
            "1. Histologic Type: Invasive carcinoma of no special type (ductal).\n"
            "2. Histologic Grade: Nottingham grade 2.\n"
            "15. ER status: Positive, 95%.\n"
            "Gross description:\nNo additional finding."
        )
        artifact = self._build(
            _source(
                "VGHTC",
                report,
                ["Histologic_Type", "Histologic_Grade", "ER_status"],
            )
        )
        case = artifact["payload"]["case_list"][0]
        records = case["structured_report"]["DxItems"]
        self.assertEqual("Biopsy", case["structured_report"]["reportType"])
        self.assertEqual(
            ["core needle biopsy"], case["structured_report"]["reportSubTypes"]
        )
        self.assertEqual(
            INVASIVE_CARCINOMA,
            records["Histologic_Type"]["DxResultCls"],
        )
        self.assertEqual("Grade II", records["Histologic_Grade"]["DxResultCls"])
        self.assertEqual("Positive", records["ER_status"]["DxResultCls"])
        self.assertEqual(["A"], records["Histologic_Type"]["referenceBlock"])
        self.assertEqual(
            ["synthetic-he"], records["Histologic_Type"]["referenceWSI"]
        )
        self.assertEqual(["synthetic-er"], records["ER_status"]["referenceWSI"])
        self.assertEqual("matched", records["Histologic_Type"]["referenceWSI_status"])

    def test_empty_reference_wsi_records_its_all_wsi_fallback(self) -> None:
        from components.person_a.report_decompose import _reference_wsi_status

        case = {"tissue_blocks": [{"block_id": "A", "stains": [{"stain_id": "he", "stain_type": "HE"}]}]}
        he = {"referenceType": ["HE"]}
        self.assertEqual("matched", _reference_wsi_status({"referenceBlock": "A"}, case, he, ["he"]))
        self.assertEqual(
            "no_stated_block_match_all_wsi",
            _reference_wsi_status({"referenceBlock": "Z"}, case, he, []),
        )
        self.assertEqual(
            "no_reference_type_match_all_wsi",
            _reference_wsi_status({"referenceBlock": None}, case, {"referenceType": ["ER"]}, []),
        )

    def test_cgmh_uses_lab19_dx_micro_and_addendum_rules(self) -> None:
        report = (
            "DX:. Breast, left, mastectomy----Invasive ductal carcinoma, "
            "Nottingham grade 2. "
            "..MICRO D:. - Invasive carcinoma . Histologic Type: Invasive "
            "ductal carcinoma . Histologic Grade (Nottingham): Grade 2 . "
            "- Lymphovascular Invasion: Present. - Margins: Free. "
            "..ADDENDUM:. ER(6F11/Novacastra): Positive, 95%. "
            "PR(1A6/Novacastra): Negative, <1%."
        )
        items = [
            "Histologic_Type",
            "Histologic_Grade",
            "Angiolymphatic_permeation",
            "Margins",
            "ER_status",
            "PR_status",
        ]
        artifact = self._build(_source("CGMH", report, items))
        case = artifact["payload"]["case_list"][0]
        records = case["structured_report"]["DxItems"]
        self.assertEqual("Surgical", case["structured_report"]["reportType"])
        self.assertEqual(["mastectomy"], case["structured_report"]["reportSubTypes"])
        self.assertEqual(
            INVASIVE_CARCINOMA,
            records["Histologic_Type"]["DxResultCls"],
        )
        self.assertEqual("Grade II", records["Histologic_Grade"]["DxResultCls"])
        self.assertEqual(
            "Present", records["Angiolymphatic_permeation"]["DxResultCls"]
        )
        self.assertEqual("Free", records["Margins"]["DxResultCls"])
        self.assertEqual("Positive", records["ER_status"]["DxResultCls"])
        self.assertEqual("Negative", records["PR_status"]["DxResultCls"])

    def test_wlw_adapter_emits_primary_lab19_finding(self) -> None:
        report = (
            "DX:. Breast, left, mastectomy----Invasive ductal carcinoma. "
            "Breast, right, mastectomy----Ductal carcinoma in situ."
        )
        artifact = self._build(_source("CGMH", report, ["Histologic_Type"]))
        record = artifact["payload"]["case_list"][0]["structured_report"][
            "DxItems"
        ]["Histologic_Type"]
        self.assertEqual(INVASIVE_CARCINOMA, record["DxResultCls"])
        self.assertIn("Invasive ductal carcinoma", record["DxResultTxt"])


if __name__ == "__main__":
    unittest.main()
