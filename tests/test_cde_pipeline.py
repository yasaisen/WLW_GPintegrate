from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pipeline import run_CDEpipeline


ROOT = Path(__file__).resolve().parents[1]
CONDITION_FILE = (
    ROOT.parent
    / "reference/other/[typeLevel]visualAttrs_v1.2.1_2603241656.json"
)


class CDEPipelineConditionPathTest(unittest.TestCase):
    def test_load_static_criteria_accepts_an_external_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            external_path = Path(temp_dir) / CONDITION_FILE.name
            external_path.write_bytes(CONDITION_FILE.read_bytes())

            criteria, provenance = run_CDEpipeline.load_static_criteria(
                external_path
            )

        self.assertEqual(7, len(criteria))
        self.assertEqual(str(external_path.resolve()), provenance["source_path"])
        self.assertEqual(CONDITION_FILE.name, provenance["source_name"])
        self.assertEqual(7, provenance["criteria_count"])

    def test_load_static_criteria_rejects_a_missing_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_path = Path(temp_dir) / "missing.json"
            with self.assertRaisesRegex(
                FileNotFoundError,
                "Static type-level criteria do not exist",
            ):
                run_CDEpipeline.load_static_criteria(missing_path)

    def test_cli_requires_visualattr_condition_path(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "pipeline/run_CDEpipeline.py"),
                "--data-prefix-path",
                str(ROOT),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

        self.assertEqual(2, result.returncode)
        self.assertIn(
            "the following arguments are required: --visualattr-condition-path",
            result.stderr,
        )

    def test_help_exposes_visualattr_condition_path(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "pipeline/run_CDEpipeline.py"),
                "--help",
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertIn("--visualattr-condition-path", result.stdout)


if __name__ == "__main__":
    unittest.main()
