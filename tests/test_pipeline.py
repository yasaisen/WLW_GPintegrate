from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from components.person_c import interest_pattern
from contracts.metadata import iter_rois
from contracts.paths import RUN_ROOT
from contracts.runtime import validate_artifact, validate_case_list_input
from pipeline import run_pipeline, run_pipeline_SIF


ROOT = Path(__file__).resolve().parents[1]
WORK = RUN_ROOT / "output" / "work"
FIXTURE = ROOT / "integration/fixtures/input/cases.example.json"


class ContractExamplePipelineTest(unittest.TestCase):
    def test_sif_command_maps_gpu_binds_and_explicit_module(self) -> None:
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            sif_dir = Path(temp_dir) / "sif"
            sif_dir.mkdir()
            for _, filename in set(run_pipeline_SIF.SIF_IMAGES.values()):
                (sif_dir / filename).touch()

            external = Path(temp_dir) / "external-wsi"
            external.mkdir()
            config = run_pipeline.PROFILES["production"]["interest_pattern"]
            input_path = RUN_ROOT / "input/pipeline/case.json"
            output_path = RUN_ROOT / "output/work/E_rois.json"
            with patch.dict(
                os.environ,
                {"WLW_SIF_DIR": str(sif_dir)},
                clear=False,
            ):
                command = run_pipeline_SIF.build_sif_command(
                    "interest_pattern",
                    [input_path],
                    output_path,
                    config,
                    [(external, "/external_wsi/example")],
                    runtime="true",
                )

            self.assertEqual("/usr/bin/true", command[0])
            self.assertIn("--nv", command)
            self.assertIn("--cleanenv", command)
            self.assertIn(
                f"{RUN_ROOT.resolve()}:/run:rw",
                command,
            )
            self.assertIn(
                f"{external.resolve()}:/external_wsi/example:ro",
                command,
            )
            self.assertEqual(
                ["python", "-m", "components.person_c.interest_pattern"],
                command[
                    command.index(str(sif_dir / "wlw-person-c_0.5.0.sif")) + 1 :
                    command.index(str(sif_dir / "wlw-person-c_0.5.0.sif")) + 4
                ],
            )

    def test_sif_materialization_uses_container_wsi_paths(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        raw_case = source["case_list"][0]
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            wsi = Path(temp_dir) / "example.svs"
            wsi.touch()
            raw_case["tissue_blocks"][0]["stains"][0]["filepath"] = str(wsi)
            materialized = run_pipeline._materialize_case(
                source,
                raw_case,
                FIXTURE,
                executor="sif",
            )
        filepath = materialized["case_list"][0]["tissue_blocks"][0]["stains"][0][
            "filepath"
        ]
        self.assertTrue(filepath.startswith("/run/") or filepath.startswith("/external_wsi/"))

    def test_default_pipeline_discards_structured_report_without_reading_it(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        raw_case = source["case_list"][0]
        raw_case["structured_report"] = "intentionally-not-a-report"
        validate_case_list_input(source)

        materialized = run_pipeline._materialize_case(
            source,
            raw_case,
            FIXTURE,
            executor="local",
        )

        materialized_case = materialized["case_list"][0]
        self.assertNotIn("structured_report", materialized_case)
        self.assertEqual(
            raw_case["report_raw_content"],
            materialized_case["report_raw_content"],
        )

    def test_interest_pattern_cache_reuses_only_matching_valid_e(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        raw_case = source["case_list"][0]
        materialized = run_pipeline._materialize_case(
            source,
            raw_case,
            FIXTURE,
            executor="local",
        )
        settings = run_pipeline._load_interest_pattern_settings(
            run_pipeline.PROFILES["example"]["interest_pattern"]
        )
        artifact = interest_pattern.run(materialized, settings)
        WORK.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            output = Path(temp_dir) / "E_rois.json"
            output.write_text(
                json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            cached, reason = run_pipeline._validated_interest_pattern_cache(
                output,
                materialized,
                raw_case,
                FIXTURE,
                settings,
            )
            self.assertEqual("validated", reason)
            self.assertIsNotNone(cached)

            log = io.StringIO()
            with redirect_stdout(io.StringIO()):
                record = run_pipeline.reuse_interest_pattern_artifact(
                    output,
                    materialized,
                    raw_case,
                    FIXTURE,
                    run_pipeline.PROFILES["example"]["interest_pattern"],
                    settings,
                    log=log,
                )
            self.assertEqual(
                "reused_existing_artifact", record["execution_status"]
            )
            self.assertEqual(artifact["producer"], record["producer"])
            self.assertIn("reused validated E.ROIs", log.getvalue())

            changed_input = deepcopy(materialized)
            changed_input["case_list"][0]["report_raw_content"] += " changed"
            cached, reason = run_pipeline._validated_interest_pattern_cache(
                output,
                changed_input,
                raw_case,
                FIXTURE,
                settings,
            )
            self.assertIsNone(cached)
            self.assertEqual("materialized CaseList input differs", reason)

            changed_settings = {**settings, "component_version": "changed"}
            cached, reason = run_pipeline._validated_interest_pattern_cache(
                output,
                materialized,
                raw_case,
                FIXTURE,
                changed_settings,
            )
            self.assertIsNone(cached)
            self.assertEqual("Person C component_version differs", reason)

            output.write_text("{}\n", encoding="utf-8")
            cached, reason = run_pipeline._validated_interest_pattern_cache(
                output,
                materialized,
                raw_case,
                FIXTURE,
                settings,
            )
            self.assertIsNone(cached)
            self.assertIn("unreadable or invalid", reason)

    def test_interest_pattern_cache_rejects_newer_wsi(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        raw_case = source["case_list"][0]
        WORK.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            temp_path = Path(temp_dir)
            wsi = temp_path / "slide.svs"
            wsi.touch()
            stain = raw_case["tissue_blocks"][0]["stains"][0]
            stain["stain_type"] = "HE"
            stain["filepath"] = str(wsi)
            materialized = run_pipeline._materialize_case(
                source,
                raw_case,
                temp_path / "cases.json",
                executor="local",
            )
            example_settings = run_pipeline._load_interest_pattern_settings(
                run_pipeline.PROFILES["example"]["interest_pattern"]
            )
            production_settings = run_pipeline._load_interest_pattern_settings(
                run_pipeline.PROFILES["production"]["interest_pattern"]
            )
            artifact = interest_pattern.run(materialized, example_settings)
            artifact["producer"] = production_settings["component_version"]
            artifact["payload"]["reference_versions"] = (
                run_pipeline._expected_interest_pattern_provenance(
                    production_settings
                )
            )
            output = temp_path / "E_rois.json"
            output.write_text(
                json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            cached, reason = run_pipeline._validated_interest_pattern_cache(
                output,
                materialized,
                raw_case,
                temp_path / "cases.json",
                production_settings,
            )
            self.assertEqual("validated", reason)
            self.assertIsNotNone(cached)

            newer = output.stat().st_mtime_ns + 1_000_000_000
            os.utime(wsi, ns=(newer, newer))
            cached, reason = run_pipeline._validated_interest_pattern_cache(
                output,
                materialized,
                raw_case,
                temp_path / "cases.json",
                production_settings,
            )
            self.assertIsNone(cached)
            self.assertIn("source WSI is newer", reason)

    def test_interest_pattern_cache_rejects_downstream_mutation(self) -> None:
        artifact = json.loads(
            (ROOT / "components/person_c/examples/E_rois.expected.json").read_text(
                encoding="utf-8"
            )
        )
        pristine, reason = run_pipeline._interest_pattern_output_is_pristine(
            artifact
        )
        self.assertTrue(pristine, reason)

        roi = next(iter_rois(artifact["payload"]))[1]
        roi["DxPair"] = {"Example_Diagnostic_Item": {}}
        pristine, reason = run_pipeline._interest_pattern_output_is_pristine(
            artifact
        )
        self.assertFalse(pristine)
        self.assertIn("downstream annotations", reason)

    def test_only_explicit_case_errors_are_skippable(self) -> None:
        error = subprocess.CalledProcessError(
            1,
            ["python", "-m", "components.person_a.query_generation"],
            output=(
                "Traceback\n"
                "components.person_a.learnable_query_generator."
                "LearnableQueryGenerationError: schema drift\n"
            ),
        )

        self.assertEqual(
            ("LearnableQueryGenerationError", "schema drift"),
            run_pipeline._skippable_case_error("query_generation", error),
        )
        self.assertIsNone(
            run_pipeline._skippable_case_error("knowledge_retrieval", error)
        )

        error.output = (
            "torch.OutOfMemoryError: CUDA out of memory. "
            "Tried to allocate 9.70 GiB.\n"
        )
        self.assertEqual(
            (
                "torch.OutOfMemoryError",
                "CUDA out of memory. Tried to allocate 9.70 GiB.",
            ),
            run_pipeline._skippable_case_error("interest_pattern", error),
        )
        self.assertIsNone(
            run_pipeline._skippable_case_error("visual_filter", error)
        )

        error.output = "RuntimeError: CUDA out of memory\n"
        self.assertIsNone(
            run_pipeline._skippable_case_error("interest_pattern", error)
        )

    def test_pipeline_skips_learnable_error_and_continues_next_case(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        second_case = json.loads(json.dumps(source["case_list"][0]))
        second_case["sample_idx"] = 1
        second_case["case_id"] = "example-case-2"
        source["case_list"].append(second_case)
        validate_case_list_input(source)
        WORK.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            run_dir = Path(temp_dir)
            case_list = run_dir / "cases.json"
            artifacts = run_dir / "artifacts"
            case_list.write_text(
                json.dumps(source, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            def fake_run_component(stage, inputs, output, config, **kwargs):
                if (
                    stage == "query_generation"
                    and output.parent.name == "example-case"
                ):
                    raise subprocess.CalledProcessError(
                        1,
                        ["python", "-m", "components.person_a.query_generation"],
                        output=(
                            "components.person_a.learnable_query_generator."
                            "LearnableQueryGenerationError: schema drift\n"
                        ),
                    )
                return {"stage": stage, "elapsed_seconds": 0.01}

            argv = [
                str(ROOT / "pipeline/run_pipeline.py"),
                "--profile",
                "example",
                "--case-list",
                str(case_list),
                "--literature",
                str(run_dir / "unused-literature.json"),
                "--artifacts",
                str(artifacts),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(
                    run_pipeline,
                    "run_component",
                    side_effect=fake_run_component,
                ),
                redirect_stdout(io.StringIO()),
            ):
                run_pipeline.main()

            manifest = json.loads(
                (artifacts / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                ["example-case-2"],
                [item["case_id"] for item in manifest["completed_cases"]],
            )
            self.assertEqual(1, len(manifest["skipped_cases"]))
            self.assertEqual(
                "example-case", manifest["skipped_cases"][0]["case_id"]
            )
            self.assertEqual(
                "query_generation",
                manifest["skipped_cases"][0]["failed_stage"],
            )

    def test_production_profile_uses_real_backends_without_matching_bypass(self) -> None:
        documents = {
            stage: json.loads(path.read_text(encoding="utf-8"))
            for stage, path in run_pipeline.PROFILES["production"].items()
        }

        self.assertEqual("dense", documents["knowledge_retrieval"]["mode"])
        self.assertEqual(
            "learnable_soft_prompt",
            documents["query_generation"]["backend"]["mode"],
        )
        self.assertEqual(
            "single_device",
            documents["query_generation"]["backend"]["device_map_strategy"],
        )
        self.assertIs(
            True,
            documents["query_generation"]["backend"][
                "retry_with_canonical_dx"
            ],
        )
        self.assertEqual(
            5,
            run_pipeline._validate_production_chunk_counts(documents),
        )
        self.assertEqual("region_proposal", documents["interest_pattern"]["mode"])
        self.assertEqual("native", documents["visual_filter"]["mode"])
        self.assertIs(True, documents["visual_filter"]["matching"]["enable"])
        self.assertEqual("native", documents["clee"]["backend"]["mode"])

    def test_production_profile_rejects_retrieval_query_chunk_count_drift(self) -> None:
        documents = {
            stage: json.loads(path.read_text(encoding="utf-8"))
            for stage, path in run_pipeline.PROFILES["production"].items()
        }
        documents["query_generation"]["backend"]["required_chunk_count"] = 3

        with self.assertRaisesRegex(ValueError, "chunk counts must match"):
            run_pipeline._validate_production_chunk_counts(documents)

    def test_complete_example_pipeline(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        validate_case_list_input(source)
        WORK.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            run_dir = Path(temp_dir)
            case_list = run_dir / "cases.json"
            literature = run_dir / "A_literature.json"
            artifacts = run_dir / "artifacts"
            case_list.write_text(
                json.dumps(source, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "pipeline/run_prepare_literature.py"),
                    "--profile",
                    "example",
                    "--output",
                    str(literature),
                ],
                cwd=ROOT,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )
            pipeline_command = [
                sys.executable,
                str(ROOT / "pipeline/run_pipeline.py"),
                "--profile",
                "example",
                "--case-list",
                str(case_list),
                "--literature",
                str(literature),
                "--artifacts",
                str(artifacts),
            ]
            subprocess.run(
                pipeline_command,
                cwd=ROOT,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )
            e_path = artifacts / "cases/example-case/E_rois.json"
            first_e_mtime = e_path.stat().st_mtime_ns
            subprocess.run(
                pipeline_command,
                cwd=ROOT,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(first_e_mtime, e_path.stat().st_mtime_ns)

            validate_artifact(
                json.loads(literature.read_text(encoding="utf-8")), "A.Literature"
            )
            case_dir = artifacts / "cases/example-case"
            filenames = {
                "D.DxPairs": "D_dx_pairs.json",
                "E.ROIs": "E_rois.json",
                "F.Chunks": "F_chunks.json",
                "G.VisualAttributeQueries": "G_queries.json",
                "H.MatchedROIs": "H_matches.json",
                "I.CLEESelectedROIs": "I_selected_rois.json",
            }
            results = {}
            for contract, filename in filenames.items():
                artifact = json.loads((case_dir / filename).read_text(encoding="utf-8"))
                validate_artifact(artifact, contract)
                self.assertEqual("example-case", artifact["case_id"])
                results[contract] = artifact

            self.assertEqual([], list(iter_rois(results["E.ROIs"]["payload"])))
            self.assertEqual([], results["F.Chunks"]["payload"]["chunks"])
            records = results["G.VisualAttributeQueries"]["payload"]["case_list"][0][
                "structured_report"
            ]["DxItems"]
            self.assertEqual(["Example_Diagnostic_Item"], list(records))
            self.assertEqual([], records["Example_Diagnostic_Item"]["visualAttrQueries"])
            self.assertEqual([], list(iter_rois(results["H.MatchedROIs"]["payload"])))
            self.assertEqual([], list(iter_rois(results["I.CLEESelectedROIs"]["payload"])))

            manifest = json.loads(
                (artifacts / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(1, len(manifest["completed_cases"]))
            self.assertEqual([], manifest["skipped_cases"])
            self.assertEqual("example-case", manifest["completed_cases"][0]["case_id"])
            self.assertEqual(
                "cases/example-case/case_input.json",
                manifest["completed_cases"][0]["case_input_path"],
            )
            self.assertEqual(
                "cases/example-case/I_selected_rois.json",
                manifest["completed_cases"][0]["selected_rois_path"],
            )
            interest_record = next(
                item
                for item in manifest["executions"]
                if item["stage"] == "interest_pattern"
            )
            self.assertEqual(
                "reused_existing_artifact",
                interest_record["execution_status"],
            )
            self.assertIn("artifact_sha256", interest_record)

            subprocess.run(
                [*pipeline_command, "--force-interest-pattern"],
                cwd=ROOT,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )
            forced_manifest = json.loads(
                (artifacts / "run_manifest.json").read_text(encoding="utf-8")
            )
            forced_interest_record = next(
                item
                for item in forced_manifest["executions"]
                if item["stage"] == "interest_pattern"
            )
            self.assertTrue(forced_manifest["force_interest_pattern"])
            self.assertEqual("executed", forced_interest_record["execution_status"])

    def test_reduced_runners_reuse_interest_pattern_output(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        WORK.mkdir(parents=True, exist_ok=True)
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

        for script_name in ("run_CDEpipeline.py", "run_CEpipeline.py"):
            with self.subTest(script=script_name), tempfile.TemporaryDirectory(
                dir=WORK
            ) as temp_dir:
                run_dir = Path(temp_dir)
                case_list = run_dir / "cases.json"
                artifacts = run_dir / "artifacts"
                case_list.write_text(
                    json.dumps(source, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                command = [
                    sys.executable,
                    str(ROOT / "pipeline" / script_name),
                    "--profile",
                    "example",
                    "--case-list",
                    str(case_list),
                    "--artifacts",
                    str(artifacts),
                ]
                for _ in range(2):
                    subprocess.run(
                        command,
                        cwd=ROOT,
                        env=environment,
                        check=True,
                        capture_output=True,
                        text=True,
                    )

                manifest = json.loads(
                    (artifacts / "run_manifest.json").read_text(encoding="utf-8")
                )
                interest_record = next(
                    item
                    for item in manifest["component_executions"]
                    if item["stage"] == "interest_pattern"
                )
                self.assertEqual(
                    "reused_existing_artifact",
                    interest_record["execution_status"],
                )

                subprocess.run(
                    [*command, "--force-interest-pattern"],
                    cwd=ROOT,
                    env=environment,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                forced_manifest = json.loads(
                    (artifacts / "run_manifest.json").read_text(encoding="utf-8")
                )
                forced_interest_record = next(
                    item
                    for item in forced_manifest["component_executions"]
                    if item["stage"] == "interest_pattern"
                )
                self.assertTrue(forced_manifest["force_interest_pattern"])
                self.assertEqual(
                    "executed", forced_interest_record["execution_status"]
                )


if __name__ == "__main__":
    unittest.main()
