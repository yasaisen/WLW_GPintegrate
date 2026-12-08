from __future__ import annotations

import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from contracts.paths import RUN_ROOT
from contracts.runtime import validate_artifact
from pipeline import run_Dpipeline


VOCABULARY = {"Architecture": {"Pattern": ["Tubular", "N/A"]}}


def _prediction(label: str) -> dict:
    return {
        "prediction": label,
        "decision": {
            "best_scored_option": label,
            "best_scored_similarity": 0.75,
            "threshold": 0.2,
            "comparison": ">=",
            "fallback_used": False,
            "fallback_label": None,
        },
        "scores": {"Tubular": 0.75, "N/A": 0.1},
    }


class FakeExtractor:
    example_tree = None

    def __init__(self) -> None:
        self.seen_sizes: list[tuple[int, int]] = []

    def extract(self, image: Image.Image) -> dict:
        self.seen_sizes.append(image.size)
        self.assert_rgb(image)
        return {
            "consistent": {"Architecture": {"Pattern": ["Tubular"]}},
            "models": {
                "PLIP": {"Architecture": {"Pattern": _prediction("Tubular")}},
                "CONCH": {"Architecture": {"Pattern": _prediction("Tubular")}},
            },
        }

    @staticmethod
    def assert_rgb(image: Image.Image) -> None:
        if image.mode != "RGB":
            raise AssertionError(f"Expected RGB input, got {image.mode}")

    @staticmethod
    def example_metadata() -> dict:
        return {"PLIP": {"enabled": False}, "CONCH": {"enabled": False}}


class DOnlyPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _image(self, name: str, size: tuple[int, int]) -> Path:
        path = self.root / name
        Image.new("RGBA", size, (100, 80, 60, 255)).save(path)
        return path

    def _dynamic_input(self) -> Path:
        image = self._image("dynamic.png", (17, 13))
        document = {
            "DxItem_list": ["Histologic_Type"],
            "case_list": [
                {
                    "sample_idx": 0,
                    "case_id": "case-7",
                    "hospital": "BRACS",
                    "patient_info": {},
                    "date": "",
                    "source": {},
                    "organ": "Breast",
                    "report_raw_content": "",
                    "structured_report": {},
                    "tissue_blocks": [
                        {
                            "block_id": "",
                            "memo": "",
                            "stains": [
                                {
                                    "stain_id": "",
                                    "stain_type": "HE",
                                    "filename": "slide.svs",
                                    "filepath": "/not/read/slide.svs",
                                    "memo": "",
                                    "roi_num": 1,
                                    "roi_list": [
                                        {
                                            "global_idx": 23,
                                            "local_idx": 0,
                                            "level0_info": {
                                                "roi_path": "/not/read/original.png",
                                                "mpp": [0.25, 0.25],
                                                "area": 1,
                                                "roi_wh": [1, 1],
                                                "cxcywh": [0, 0, 1, 1],
                                                "xywh": [10, 10, 1, 1],
                                                "coords_seg": None,
                                            },
                                            "main_info": {
                                                "roi_path": str(image),
                                                "mpp": 0.5,
                                                "area": 221,
                                                "roi_wh": [17, 13],
                                                "cxcywh": [10, 10, 17, 13],
                                                "xywh": [4, 5, 17, 13],
                                                "coords_seg": None,
                                            },
                                            "DxPair": {
                                                "Histologic_Type": "Normal(N)"
                                            },
                                            "visualAttrs": {
                                                "old": {"must_not_survive": ["old"]}
                                            },
                                            "visualAttrs_info": {"old": True},
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                    "memo": "",
                }
            ],
        }
        path = self.root / "dynamic.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def _golden_input(self) -> Path:
        first = self._image("golden0.png", (11, 9))
        second = self._image("golden1.png", (15, 7))
        document = [
            {
                "idx": 0,
                "img_idx": 100,
                "img_path": str(first),
                "img_src": "https://example.invalid/100",
                "MPP": None,
                "type": "Invasive Carcinoma(IC)",
                "diagnosis": "must not be supplied to the extractor",
                "attr_list": {"Pattern": ["Solid"]},
            },
            {
                "idx": 3,
                "img_idx": 103,
                "img_path": str(second),
                "img_src": "https://example.invalid/103",
                "MPP": 0.625,
                "type": "Pathological Benign(PB)",
                "diagnosis": "must not be supplied to the extractor",
                "attr_list": {"Pattern": ["Tubular"]},
            },
        ]
        path = self.root / "golden.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def test_adapters_create_contract_valid_crop_local_e_artifacts(self) -> None:
        dynamic = run_Dpipeline.prepare_input(self._dynamic_input())
        self.assertEqual(run_Dpipeline.INPUT_FORMAT_DYNAMIC, dynamic.input_format)
        self.assertEqual(1, len(dynamic.cases))
        dynamic_artifact = dynamic.cases[0].e_artifact
        validate_artifact(dynamic_artifact, "E.ROIs")
        stain = dynamic_artifact["payload"]["case_list"][0]["tissue_blocks"][0][
            "stains"
        ][0]
        roi = stain["roi_list"][0]
        self.assertEqual("stain-000001", stain["stain_id"])
        self.assertEqual("dynamic-case-7-roi-000023", roi["roi_id"])
        self.assertEqual([0, 0, 17, 13], roi["level0_info"]["xywh"])
        self.assertEqual([17, 13], roi["main_info"]["roi_wh"])
        self.assertIsNone(roi["visualAttrs"])
        self.assertIsNone(roi["visualAttrs_info"])
        self.assertEqual(0.5, roi["main_info"]["mpp"])

        golden = run_Dpipeline.prepare_input(self._golden_input())
        self.assertEqual(run_Dpipeline.INPUT_FORMAT_GOLDEN, golden.input_format)
        self.assertEqual(["golden-000000", "golden-000003"], [
            case.case_id for case in golden.cases
        ])
        first = golden.cases[0]
        validate_artifact(first.e_artifact, "E.ROIs")
        golden_case = first.e_artifact["payload"]["case_list"][0]
        golden_roi = golden_case["tissue_blocks"][0]["stains"][0]["roi_list"][0]
        self.assertEqual(1.0, golden_roi["main_info"]["mpp"])
        self.assertEqual(1, first.imputed_mpp_count)
        adapter_source = golden_case["source"]["person_d_input_adapter"]
        serialized_source = json.dumps(adapter_source)
        self.assertNotIn("Invasive Carcinoma", serialized_source)
        self.assertFalse(
            {"attr_list", "type", "diagnosis"} & set(adapter_source)
        )

    def test_dynamic_adapter_ignores_empty_blocks_and_numbers_duplicate_stains(
        self,
    ) -> None:
        path = self._dynamic_input()
        document = json.loads(path.read_text(encoding="utf-8"))
        case = document["case_list"][0]
        block = case["tissue_blocks"][0]
        block["stains"][0]["stain_id"] = "repeated-source-id"
        duplicate = deepcopy(block["stains"][0])
        duplicate["roi_list"][0]["global_idx"] = 24
        block["stains"].append(duplicate)
        case["tissue_blocks"].insert(
            0, {"block_id": "empty", "stains": [], "memo": "filtered HE"}
        )
        path.write_text(json.dumps(document), encoding="utf-8")

        prepared = run_Dpipeline.prepare_input(path)
        output_case = prepared.cases[0].e_artifact["payload"]["case_list"][0]
        self.assertEqual(1, len(output_case["tissue_blocks"]))
        stains = output_case["tissue_blocks"][0]["stains"]
        self.assertEqual(
            ["stain-000001", "stain-000002"],
            [stain["stain_id"] for stain in stains],
        )
        self.assertEqual(
            ["repeated-source-id", "repeated-source-id"],
            [stain["original_stain_id"] for stain in stains],
        )
        validate_artifact(prepared.cases[0].e_artifact, "E.ROIs")

    def test_missing_mpp_is_imputed_but_explicit_invalid_mpp_is_rejected(self) -> None:
        path = self._dynamic_input()
        document = json.loads(path.read_text(encoding="utf-8"))
        main_info = document["case_list"][0]["tissue_blocks"][0]["stains"][0][
            "roi_list"
        ][0]["main_info"]
        main_info["mpp"] = None
        path.write_text(json.dumps(document), encoding="utf-8")

        prepared = run_Dpipeline.prepare_input(path)
        case = prepared.cases[0]
        roi = case.e_artifact["payload"]["case_list"][0]["tissue_blocks"][0][
            "stains"
        ][0]["roi_list"][0]
        self.assertEqual(1.0, roi["main_info"]["mpp"])
        self.assertEqual(1, case.imputed_mpp_count)
        adapter = case.e_artifact["payload"]["case_list"][0]["source"][
            "person_d_input_adapter"
        ]
        self.assertEqual([23], adapter["imputed_mpp_global_indices"])

        main_info["mpp"] = 0
        path.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "positive finite MPP"):
            run_Dpipeline.prepare_input(path)

    def test_execution_writes_one_j_per_case_and_loads_extractor_once(self) -> None:
        prepared = (
            run_Dpipeline.prepare_input(self._dynamic_input()),
            run_Dpipeline.prepare_input(self._golden_input()),
        )
        calls = 0
        extractor = FakeExtractor()

        def factory() -> FakeExtractor:
            nonlocal calls
            calls += 1
            return extractor

        output = self.root / "artifacts"
        manifest = run_Dpipeline.execute_prepared_inputs(
            prepared,
            artifacts=output,
            config={
                "mode": "native",
                "component_version": "person-d/test:1.0.0",
            },
            extraction_info={"backend": "fake", "device": "cpu"},
            vocabulary=VOCABULARY,
            extractor_factory=factory,
        )

        self.assertEqual(1, calls)
        self.assertEqual(3, manifest["completed_case_count"])
        self.assertEqual(3, manifest["completed_roi_count"])
        self.assertFalse(manifest["matching_filter_executed"])
        expected = [
            output / "dynamic/cases/case-7/J_attributes.json",
            output / "golden/cases/golden-000000/J_attributes.json",
            output / "golden/cases/golden-000003/J_attributes.json",
        ]
        self.assertEqual(3, len(extractor.seen_sizes))
        for path in expected:
            artifact = json.loads(path.read_text(encoding="utf-8"))
            validate_artifact(artifact, "J.VisualAttributes")
            roi = artifact["payload"]["case_list"][0]["tissue_blocks"][0][
                "stains"
            ][0]["roi_list"][0]
            self.assertEqual(["Tubular"], roi["visualAttrs"]["Architecture"]["Pattern"])
            self.assertEqual("extracted", roi["visualAttrs_info"]["status"])
        self.assertTrue((output / "run_manifest.json").is_file())

        with self.assertRaisesRegex(FileExistsError, "--force"):
            run_Dpipeline.execute_prepared_inputs(
                prepared,
                artifacts=output,
                config={
                    "mode": "native",
                    "component_version": "person-d/test:1.0.0",
                },
                extraction_info={"backend": "fake", "device": "cpu"},
                vocabulary=VOCABULARY,
                extractor_factory=factory,
            )

    def test_case_filter_rejects_unknown_id_before_model_load(self) -> None:
        prepared = (run_Dpipeline.prepare_input(self._golden_input()),)
        calls = 0

        def factory() -> FakeExtractor:
            nonlocal calls
            calls += 1
            return FakeExtractor()

        with self.assertRaisesRegex(ValueError, "Unknown --case-id"):
            run_Dpipeline.execute_prepared_inputs(
                prepared,
                artifacts=self.root / "filtered",
                config={
                    "mode": "native",
                    "component_version": "person-d/test:1.0.0",
                },
                extraction_info={"backend": "fake", "device": "cpu"},
                vocabulary=VOCABULARY,
                extractor_factory=factory,
                requested_case_ids={"golden-999999"},
            )
        self.assertEqual(0, calls)

    def test_public_cli_builds_one_pinned_docker_worker_invocation(self) -> None:
        dynamic = self._dynamic_input()
        golden = self._golden_input()
        artifacts = RUN_ROOT / "output/work/dpipeline-command-test"
        log_path = RUN_ROOT / "logs/Dpipeline-command-test.log"
        custom_image = "example.invalid/person-d:test"

        with patch.dict(
            os.environ,
            {"WLW_IMAGE_PERSON_D": custom_image},
            clear=False,
        ):
            command, image = run_Dpipeline.build_docker_command(
                input_paths=(dynamic, golden),
                artifacts=artifacts,
                config_path=run_Dpipeline.DEFAULT_CONFIG,
                case_ids=("case-7", "golden-000003"),
                force=True,
                log_path=log_path,
            )

        self.assertEqual(custom_image, image)
        self.assertEqual(["docker", "run"], command[:2])
        self.assertIn("--gpus", command)
        self.assertIn("all", command)
        self.assertIn("--network", command)
        self.assertIn("none", command)
        self.assertNotIn("--executor", command)
        self.assertIn("pipeline.run_Dpipeline", command)
        self.assertIn("--_docker-worker", command)
        self.assertEqual(2, command.count("--input"))
        self.assertEqual(2, command.count("--case-id"))
        self.assertIn("--force", command)
        self.assertIn(
            f"{run_Dpipeline.REFERENCE_ROOT.resolve()}:/reference:ro",
            command,
        )
        self.assertIn(f"{RUN_ROOT.resolve()}:/run", command)
        mounts = [
            command[index + 1]
            for index, value in enumerate(command)
            if value == "--mount"
        ]
        self.assertEqual(1, len(mounts))
        self.assertEqual(
            (
                f"type=bind,source={self.root.resolve()},"
                f"target={self.root.resolve()},readonly"
            ),
            mounts[0],
        )
        self.assertIn(
            "/run/output/work/dpipeline-command-test",
            command,
        )
        self.assertIn(
            "/app/components/person_d/configs/native.extraction_eval.json",
            command,
        )

    def test_public_help_has_no_environment_selector_or_worker_flags(self) -> None:
        help_text = run_Dpipeline._parser().format_help()
        self.assertNotIn("--executor", help_text)
        self.assertNotIn("--_docker-worker", help_text)
        self.assertIn("--input", help_text)
        self.assertIn("--artifacts", help_text)


if __name__ == "__main__":
    unittest.main()
