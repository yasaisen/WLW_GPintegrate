from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from contracts.histologic_type import is_recognized_histologic_type_input
from contracts.paths import RUN_ROOT
from contracts.runtime import validate_artifact
from pipeline import run_pipeline

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "integration/fixtures/input/cases.example.json"
WORK = RUN_ROOT / "output" / "work"


class StructuredReportLabelTest(unittest.TestCase):
    def test_alias_recognition(self) -> None:
        self.assertTrue(is_recognized_histologic_type_input("IC"))
        self.assertTrue(is_recognized_histologic_type_input("Invasive Carcinoma(IC)"))
        self.assertFalse(is_recognized_histologic_type_input("Invasive carcinoma"))

    def _build(self, label: str) -> tuple[dict, str]:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        source["DxItem_list"] = ["Histologic_Type"]
        case = source["case_list"][0]
        case["structured_report"] = {
            "reportType": "Biopsy",
            "reportSubTypes": [],
            "DxItems": {"Histologic_Type": {"DxResultCls": label, "DxResultTxt": label}},
        }
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            path = Path(temp_dir) / "cases.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                loaded = run_pipeline._load_structured_case_list_input(path)
            loaded_case = loaded["case_list"][0]
            report = loaded_case["structured_report"]
            materialized = {
                "DxItem_list": loaded["DxItem_list"],
                "case_list": [{k: deepcopy(v) for k, v in loaded_case.items() if k != "structured_report"}],
            }
            artifact = run_pipeline._build_structured_report_artifact(materialized, report, path)
        validate_artifact(artifact, "D.DxPairs")
        return artifact, stderr.getvalue()

    def test_unrecognized_label_warns_and_is_recorded_in_d(self) -> None:
        artifact, stderr = self._build("Invasive carcinoma")
        record = artifact["payload"]["case_list"][0]["structured_report"]["DxItems"]["Histologic_Type"]
        self.assertEqual("Others(O)", record["DxResultCls"])
        self.assertNotIn(run_pipeline.UNRECOGNIZED_LABEL_KEY, record)
        self.assertIn("WARNING", stderr)
        warnings = artifact["payload"]["reference_versions"]["structured_report_input"]["label_normalization_warnings"]
        self.assertEqual(1, len(warnings))
        self.assertEqual("Invasive carcinoma", warnings[0]["input_DxResultCls"])
        self.assertEqual("Others(O)", warnings[0]["normalized_DxResultCls"])

    def test_known_alias_has_no_warning(self) -> None:
        artifact, stderr = self._build("IC")
        self.assertEqual("", stderr)
        self.assertEqual([], artifact["payload"]["reference_versions"]["structured_report_input"]["label_normalization_warnings"])


if __name__ == "__main__":
    unittest.main()
