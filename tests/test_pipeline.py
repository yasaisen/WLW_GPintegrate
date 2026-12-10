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
from components.person_d import visual_attribute_extraction
from contracts.metadata import iter_rois
from contracts.paths import RUN_ROOT
from contracts.runtime import validate_artifact, validate_case_list_input
from pipeline import (
    run_ABpipeline,
    run_Epipeline_SIF,
    run_pipeline,
    run_pipeline_SIF,
)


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
            runtime_config = Path(temp_dir) / "runtime-config.json"
            runtime_config.write_text("{}\n", encoding="utf-8")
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
                    runtime_config=runtime_config,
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
            self.assertIn(
                (
                    f"{runtime_config.resolve()}:"
                    "/app/components/person_c/configs/region_proposal.json:ro"
                ),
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
            raw_case["tissue_blocks"][0]["stains"][0]["filepath"] = "example.svs"
            materialized = run_pipeline._materialize_case(
                source,
                raw_case,
                Path(temp_dir),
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
            ROOT,
            executor="local",
        )

        materialized_case = materialized["case_list"][0]
        self.assertNotIn("structured_report", materialized_case)
        self.assertEqual(
            raw_case["report_raw_content"],
            materialized_case["report_raw_content"],
        )

    def test_interest_pattern_loader_accepts_only_matching_valid_e(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        raw_case = source["case_list"][0]
        materialized = run_pipeline._materialize_case(
            source,
            raw_case,
            ROOT,
            executor="local",
        )
        settings = run_pipeline._load_interest_pattern_settings(
            run_pipeline.PROFILES["example"]["interest_pattern"]
        )
        artifact = interest_pattern.run(materialized, settings)
        WORK.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            artifact_path = Path(temp_dir) / "source" / "E_rois.json"
            artifact_path.parent.mkdir()
            artifact_path.write_text(
                json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            output = Path(temp_dir) / "destination" / "E_rois.json"

            validated, reason = run_pipeline._validated_interest_pattern_artifact(
                artifact_path,
                materialized,
                raw_case,
                ROOT,
                settings,
            )
            self.assertEqual("validated", reason)
            self.assertIsNotNone(validated)

            log = io.StringIO()
            with redirect_stdout(io.StringIO()):
                record = run_pipeline.load_interest_pattern_artifact(
                    artifact_path,
                    output,
                    materialized,
                    raw_case,
                    ROOT,
                    run_pipeline.PROFILES["example"]["interest_pattern"],
                    settings,
                    log=log,
                )
            self.assertEqual(
                "loaded_existing_artifact", record["execution_status"]
            )
            self.assertEqual(artifact["producer"], record["producer"])
            self.assertEqual(artifact_path.read_bytes(), output.read_bytes())
            self.assertIn("loaded validated E.ROIs", log.getvalue())

            changed_input = deepcopy(materialized)
            changed_input["case_list"][0]["report_raw_content"] += " changed"
            validated, reason = run_pipeline._validated_interest_pattern_artifact(
                artifact_path,
                changed_input,
                raw_case,
                ROOT,
                settings,
            )
            self.assertIsNone(validated)
            self.assertEqual("materialized CaseList input differs", reason)

            changed_settings = {**settings, "component_version": "changed"}
            validated, reason = run_pipeline._validated_interest_pattern_artifact(
                artifact_path,
                materialized,
                raw_case,
                ROOT,
                changed_settings,
            )
            self.assertIsNone(validated)
            self.assertEqual("Person C component_version differs", reason)

            artifact_path.write_text("{}\n", encoding="utf-8")
            validated, reason = run_pipeline._validated_interest_pattern_artifact(
                artifact_path,
                materialized,
                raw_case,
                ROOT,
                settings,
            )
            self.assertIsNone(validated)
            self.assertIn("unreadable or invalid", reason)
            with self.assertRaisesRegex(ValueError, "cannot load Person C artifact"):
                run_pipeline.load_interest_pattern_artifact(
                    artifact_path,
                    output,
                    materialized,
                    raw_case,
                    ROOT,
                    run_pipeline.PROFILES["example"]["interest_pattern"],
                    settings,
                    log=io.StringIO(),
                )

    def test_interest_pattern_loader_supports_all_result_layouts(self) -> None:
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            temp_path = Path(temp_dir)
            layouts = (
                temp_path / "pipeline-root" / "cases" / "example-case",
                temp_path / "person-c-root" / "example-case",
                temp_path / "single-case-root",
            )
            for case_directory in layouts:
                case_directory.mkdir(parents=True)
                (case_directory / "E_rois.json").touch()

            self.assertEqual(
                layouts[0] / "E_rois.json",
                run_pipeline._resolve_loaded_interest_pattern_path(
                    temp_path / "pipeline-root",
                    "example-case",
                    allow_direct_artifact=False,
                ),
            )
            self.assertEqual(
                layouts[1] / "E_rois.json",
                run_pipeline._resolve_loaded_interest_pattern_path(
                    temp_path / "person-c-root",
                    "example-case",
                    allow_direct_artifact=False,
                ),
            )
            self.assertEqual(
                layouts[2] / "E_rois.json",
                run_pipeline._resolve_loaded_interest_pattern_path(
                    temp_path / "single-case-root",
                    "example-case",
                    allow_direct_artifact=True,
                ),
            )
            with self.assertRaisesRegex(ValueError, "No Person C E_rois.json"):
                run_pipeline._resolve_loaded_interest_pattern_path(
                    temp_path / "single-case-root",
                    "example-case",
                    allow_direct_artifact=False,
                )

            ambiguous_root = temp_path / "ambiguous-root"
            for case_directory in (
                ambiguous_root / "cases" / "example-case",
                ambiguous_root / "example-case",
            ):
                case_directory.mkdir(parents=True)
                (case_directory / "E_rois.json").touch()
            with self.assertRaisesRegex(ValueError, "Ambiguous Person C result"):
                run_pipeline._resolve_loaded_interest_pattern_path(
                    ambiguous_root,
                    "example-case",
                    allow_direct_artifact=False,
                )

    def test_visual_attribute_loader_accepts_only_matching_valid_j(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        raw_case = source["case_list"][0]
        materialized = run_pipeline._materialize_case(
            source,
            raw_case,
            ROOT,
            executor="local",
        )
        c_settings = run_pipeline._load_interest_pattern_settings(
            run_pipeline.PROFILES["example"]["interest_pattern"]
        )
        d_config = run_pipeline.PROFILES["example"][
            "visual_attribute_extraction"
        ]
        d_settings = run_pipeline._load_visual_attribute_settings(d_config)
        e_artifact = interest_pattern.run(materialized, c_settings)
        d_document = json.loads(d_config.read_text(encoding="utf-8"))
        j_artifact = visual_attribute_extraction.build_example_artifact(
            e_artifact,
            d_document,
        )
        WORK.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            temp_path = Path(temp_dir)
            artifact_path = temp_path / "source/J_attributes.json"
            artifact_path.parent.mkdir()
            artifact_path.write_text(
                json.dumps(j_artifact, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            validated, reason = run_pipeline._validated_visual_attribute_artifact(
                artifact_path,
                materialized,
                raw_case,
                ROOT,
                c_settings,
                d_settings,
            )
            self.assertEqual("validated", reason)
            self.assertIsNotNone(validated)
            assert validated is not None

            current_e = temp_path / "current/E_rois.json"
            current_e.parent.mkdir()
            current_e.write_text(
                json.dumps(e_artifact, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            output = temp_path / "destination/J_attributes.json"
            validated["source_artifact_path"] = artifact_path
            log = io.StringIO()
            with redirect_stdout(io.StringIO()):
                record = run_pipeline.load_visual_attribute_artifact(
                    validated,
                    current_e,
                    output,
                    d_config,
                    log=log,
                )
            self.assertEqual(
                "loaded_existing_artifact", record["execution_status"]
            )
            self.assertEqual(artifact_path.read_bytes(), output.read_bytes())
            self.assertIn("loaded validated J.VisualAttributes", log.getvalue())

            changed_input = deepcopy(materialized)
            changed_input["case_list"][0]["report_raw_content"] += " changed"
            rejected, reason = run_pipeline._validated_visual_attribute_artifact(
                artifact_path,
                changed_input,
                raw_case,
                ROOT,
                c_settings,
                d_settings,
            )
            self.assertIsNone(rejected)
            self.assertEqual("materialized CaseList input differs", reason)

            changed_d = {
                **d_settings,
                "component_version": "person-d/changed:9.9.9",
            }
            rejected, reason = run_pipeline._validated_visual_attribute_artifact(
                artifact_path,
                materialized,
                raw_case,
                ROOT,
                c_settings,
                changed_d,
            )
            self.assertIsNone(rejected)
            self.assertEqual("Person D component_version differs", reason)

            different_e = deepcopy(e_artifact)
            different_e["payload"]["case_list"][0]["memo"] = "changed"
            current_e.write_text(json.dumps(different_e), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "current E.ROIs differs"):
                run_pipeline.load_visual_attribute_artifact(
                    validated,
                    current_e,
                    output,
                    d_config,
                    log=io.StringIO(),
                )

            artifact_path.write_text("{}\n", encoding="utf-8")
            rejected, reason = run_pipeline._validated_visual_attribute_artifact(
                artifact_path,
                materialized,
                raw_case,
                ROOT,
                c_settings,
                d_settings,
            )
            self.assertIsNone(rejected)
            self.assertIn("unreadable or invalid", reason)

    def test_visual_attribute_loader_supports_all_result_layouts(self) -> None:
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            temp_path = Path(temp_dir)
            layouts = (
                temp_path / "pipeline-root/cases/example-case",
                temp_path / "person-d-root/example-case",
                temp_path / "single-case-root",
            )
            for case_directory in layouts:
                case_directory.mkdir(parents=True)
                (case_directory / "J_attributes.json").touch()

            for index, root in enumerate(
                (
                    temp_path / "pipeline-root",
                    temp_path / "person-d-root",
                    temp_path / "single-case-root",
                )
            ):
                self.assertEqual(
                    layouts[index] / "J_attributes.json",
                    run_pipeline._resolve_loaded_visual_attribute_path(
                        root,
                        "example-case",
                        allow_direct_artifact=index == 2,
                    ),
                )

            with self.assertRaisesRegex(ValueError, "No Person D J_attributes.json"):
                run_pipeline._resolve_loaded_visual_attribute_path(
                    temp_path / "single-case-root",
                    "example-case",
                    allow_direct_artifact=False,
                )

            ambiguous_root = temp_path / "ambiguous-root"
            for case_directory in (
                ambiguous_root / "cases/example-case",
                ambiguous_root / "example-case",
            ):
                case_directory.mkdir(parents=True)
                (case_directory / "J_attributes.json").touch()
            with self.assertRaisesRegex(ValueError, "Ambiguous Person D result"):
                run_pipeline._resolve_loaded_visual_attribute_path(
                    ambiguous_root,
                    "example-case",
                    allow_direct_artifact=False,
                )

    def test_visual_attribute_preflight_fails_before_any_component_runs(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            temp_path = Path(temp_dir)
            case_list = temp_path / "cases.json"
            case_list.write_text(json.dumps(source), encoding="utf-8")
            prior = temp_path / "prior-person-d"
            prior.mkdir()
            (prior / "J_attributes.json").write_text("{}\n", encoding="utf-8")
            argv = [
                "run_pipeline.py",
                "--profile",
                "example",
                "--case-list",
                str(case_list),
                "--data-prefix-path",
                str(temp_path),
                "--artifacts",
                str(temp_path / "artifacts"),
                "--load-visual-attribute-path",
                str(prior),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(run_pipeline, "run_component") as run_component,
                self.assertRaisesRegex(ValueError, "cannot load Person D artifact"),
            ):
                run_pipeline.main()
            run_component.assert_not_called()

    def test_interest_pattern_loader_rejects_newer_wsi(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        raw_case = source["case_list"][0]
        WORK.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            temp_path = Path(temp_dir)
            wsi = temp_path / "slide.svs"
            wsi.touch()
            stain = raw_case["tissue_blocks"][0]["stains"][0]
            stain["stain_type"] = "HE"
            stain["filepath"] = "slide.svs"
            materialized = run_pipeline._materialize_case(
                source,
                raw_case,
                temp_path,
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

            validated, reason = run_pipeline._validated_interest_pattern_artifact(
                output,
                materialized,
                raw_case,
                temp_path,
                production_settings,
            )
            self.assertEqual("validated", reason)
            self.assertIsNotNone(validated)

            newer = output.stat().st_mtime_ns + 1_000_000_000
            os.utime(wsi, ns=(newer, newer))
            validated, reason = run_pipeline._validated_interest_pattern_artifact(
                output,
                materialized,
                raw_case,
                temp_path,
                production_settings,
            )
            self.assertIsNone(validated)
            self.assertIn("source WSI is newer", reason)

    def test_interest_pattern_loader_rejects_downstream_mutation(self) -> None:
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
                "components.person_a.chunkwise_condition_generator."
                "ChunkReadoutMarkerError: marker mismatch\n"
            ),
        )

        self.assertEqual(
            ("ChunkReadoutMarkerError", "marker mismatch"),
            run_pipeline._skippable_case_error("query_generation", error),
        )
        config_error = subprocess.CalledProcessError(
            1,
            ["python", "-m", "components.person_a.query_generation"],
            output=(
                "components.person_a.chunkwise_condition_generator."
                "ChunkwiseConditionGenerationError: Head option order differs\n"
            ),
        )
        self.assertIsNone(
            run_pipeline._skippable_case_error("query_generation", config_error)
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

    def test_pipeline_skips_generation_error_and_continues_next_case(self) -> None:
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
                            "components.person_a.chunkwise_condition_generator."
                            "ChunkReadoutMarkerError: marker mismatch\n"
                        ),
                    )
                return {"stage": stage, "elapsed_seconds": 0.01}

            argv = [
                str(ROOT / "pipeline/run_pipeline.py"),
                "--profile",
                "example",
                "--case-list",
                str(case_list),
                "--data-prefix-path",
                str(run_dir),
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
            "chunkwise_condition_classifier",
            documents["query_generation"]["backend"]["mode"],
        )
        self.assertEqual(
            "text_grounded",
            documents["query_generation"]["backend"]["condition_mode"],
        )
        self.assertNotIn(
            "required_chunk_count", documents["query_generation"]["backend"]
        )
        self.assertEqual(
            3,
            run_pipeline._validate_production_chunk_counts(documents),
        )
        self.assertEqual("region_proposal", documents["interest_pattern"]["mode"])
        self.assertEqual(
            "native", documents["visual_attribute_extraction"]["mode"]
        )
        self.assertEqual("native", documents["visual_filter"]["mode"])
        self.assertIs(True, documents["visual_filter"]["matching"]["enable"])
        self.assertEqual("native", documents["clee"]["backend"]["mode"])

    def test_production_profile_rejects_retrieval_chunk_count_drift(self) -> None:
        documents = {
            stage: json.loads(path.read_text(encoding="utf-8"))
            for stage, path in run_pipeline.PROFILES["production"].items()
        }
        documents["knowledge_retrieval"]["retrieval"]["min_chunks"] = 5

        with self.assertRaisesRegex(ValueError, "chunk counts must match"):
            run_pipeline._validate_production_chunk_counts(documents)

        for value in (0, -1):
            invalid = deepcopy(documents)
            invalid["knowledge_retrieval"]["retrieval"].update(
                top_k=value,
                candidate_k=value,
                min_chunks=value,
            )
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError,
                "must be positive",
            ):
                run_pipeline._validate_production_chunk_counts(invalid)

    def test_chunk_runtime_configs_use_default_or_cli_override(self) -> None:
        configs = run_pipeline.PROFILES["production"]
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            artifacts = Path(temp_dir) / "artifacts"

            runtime_configs, metadata = (
                run_pipeline._prepare_chunk_runtime_configs(
                    "production",
                    configs,
                    None,
                    artifacts,
                )
            )
            self.assertEqual(3, metadata["configured_chunk_num"])
            self.assertEqual(3, metadata["effective_chunk_num"])
            self.assertEqual("config", metadata["source"])

            runtime_configs, metadata = (
                run_pipeline._prepare_chunk_runtime_configs(
                    "production",
                    configs,
                    7,
                    artifacts,
                )
            )
            self.assertEqual(3, metadata["configured_chunk_num"])
            self.assertEqual(7, metadata["effective_chunk_num"])
            self.assertEqual("cli", metadata["source"])
            documents = {
                stage: json.loads(path.read_text(encoding="utf-8"))
                for stage, path in runtime_configs.items()
            }
            self.assertEqual(
                7,
                run_pipeline._validate_production_chunk_counts(documents),
            )

            command = run_pipeline._docker_command(
                "knowledge_retrieval",
                [RUN_ROOT / "input/pipeline/A_literature.json"],
                RUN_ROOT / "output/work/F_chunks.json",
                configs["knowledge_retrieval"],
                [],
                runtime_configs["knowledge_retrieval"],
            )
            mount = command[command.index("--mount") + 1]
            self.assertIn(
                f"source={runtime_configs['knowledge_retrieval'].resolve()}",
                mount,
            )
            self.assertIn(
                "target=/app/components/person_b/configs/dense.default.json",
                mount,
            )
            self.assertTrue(mount.endswith(",readonly"))

    def test_chunk_override_rejects_example_and_nonpositive_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "production profile"):
            run_pipeline._prepare_chunk_runtime_configs(
                "example",
                run_pipeline.PROFILES["example"],
                3,
                WORK,
            )
        for value in ("0", "-1", "not-an-integer"):
            with self.subTest(value=value), self.assertRaises(Exception):
                run_pipeline._positive_chunk_num(value)

    def test_person_d_docker_commands_use_independent_entrypoints(self) -> None:
        e_path = RUN_ROOT / "output/work/E_rois.json"
        j_path = RUN_ROOT / "output/work/J_attributes.json"
        g_path = RUN_ROOT / "output/work/G_queries.json"
        h_path = RUN_ROOT / "output/work/H_matches.json"
        config = run_pipeline.PROFILES["production"][
            "visual_attribute_extraction"
        ]

        extraction = run_pipeline._docker_command(
            "visual_attribute_extraction",
            [e_path],
            j_path,
            config,
            [],
        )
        matching = run_pipeline._docker_command(
            "visual_filter",
            [j_path, g_path],
            h_path,
            config,
            [],
        )

        self.assertIn(
            "components.person_d.visual_attribute_extraction", extraction
        )
        self.assertIn("--gpus", extraction)
        self.assertIn("components.person_d.matching_filter", matching)
        self.assertNotIn("--gpus", matching)
        self.assertEqual(
            1, matching.count(run_pipeline._container_run_path(j_path))
        )
        self.assertNotIn(run_pipeline._container_run_path(e_path), matching)

    def test_data_prefix_resolves_only_relative_contained_wsi_paths(self) -> None:
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            data_prefix = Path(temp_dir) / "datasets"
            slide = data_prefix / "BRACS/case/example.svs"
            slide.parent.mkdir(parents=True)
            slide.touch()

            self.assertEqual(
                slide.resolve(),
                run_pipeline._resolve_source_wsi(
                    "BRACS/case/example.svs",
                    data_prefix.resolve(),
                ),
            )
            with self.assertRaisesRegex(ValueError, "must be relative"):
                run_pipeline._resolve_source_wsi(str(slide), data_prefix.resolve())
            with self.assertRaisesRegex(ValueError, "escapes"):
                run_pipeline._resolve_source_wsi(
                    "../outside.svs",
                    data_prefix.resolve(),
                )

    def test_clee_runtime_config_defaults_to_500_and_accepts_override_8(self) -> None:
        config = run_pipeline.PROFILES["production"]["clee"]
        self.assertEqual(
            500,
            json.loads(config.read_text(encoding="utf-8"))[
                "max_roi_dxitem_inputs_per_forward"
            ],
        )
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            artifacts = Path(temp_dir) / "artifacts"
            default_path, default_metadata = (
                run_pipeline._prepare_clee_runtime_config(
                    config,
                    None,
                    artifacts,
                    materialize=True,
                )
            )
            self.assertIsNotNone(default_path)
            self.assertEqual(
                500,
                default_metadata[
                    "effective_max_roi_dxitem_inputs_per_forward"
                ],
            )
            self.assertEqual("config", default_metadata["source"])
            self.assertEqual(4, default_metadata["effective_pp_num_gpus"])
            self.assertEqual("config", default_metadata["pp_num_gpus_source"])
            self.assertEqual(
                "flash_attention_3",
                default_metadata["effective_attention_implementation"],
            )
            self.assertEqual(
                "bfloat16",
                default_metadata["effective_model_dtype"],
            )

            override_path, override_metadata = (
                run_pipeline._prepare_clee_runtime_config(
                    config,
                    8,
                    artifacts,
                    requested_pp_num_gpus=1,
                    requested_attention_implementation="sdpa",
                    materialize=True,
                )
            )
            override_document = json.loads(
                override_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                8,
                override_document["max_roi_dxitem_inputs_per_forward"],
            )
            self.assertEqual(1, override_document["backend"]["model"]["pp_num_gpus"])
            self.assertEqual(
                "sdpa",
                override_document["backend"]["model"]["attn_implementation"],
            )
            self.assertEqual("cli", override_metadata["source"])
            self.assertEqual(1, override_metadata["effective_pp_num_gpus"])
            self.assertEqual("cli", override_metadata["pp_num_gpus_source"])
            self.assertEqual(
                "cli",
                override_metadata["attention_implementation_source"],
            )

            with self.assertRaisesRegex(ValueError, "roi_context=500"):
                run_pipeline._prepare_clee_runtime_config(
                    config,
                    None,
                    artifacts,
                    requested_pp_num_gpus=1,
                    materialize=True,
                )
            with self.assertRaisesRegex(ValueError, "flash_attention_3"):
                run_pipeline._prepare_clee_runtime_config(
                    config,
                    None,
                    artifacts,
                    requested_attention_implementation="sdpa",
                    materialize=True,
                )

        for value in ("0", "-1", "not-an-integer"):
            with self.subTest(value=value), self.assertRaises(Exception):
                run_pipeline._positive_max_roi_dxitem_inputs_per_forward(value)

    def test_clee_handoff_is_explicit_checksummed_and_prefix_portable(self) -> None:
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            temp_path = Path(temp_dir)
            passing_root = temp_path / "passing"
            case_root = passing_root / "cases/case-001"
            case_root.mkdir(parents=True)

            h_artifact = json.loads(
                (
                    ROOT / "components/person_d/examples/H_matches.expected.json"
                ).read_text(encoding="utf-8")
            )
            for block in h_artifact["payload"]["case_list"][0]["tissue_blocks"]:
                for stain in block["stains"]:
                    stain["filepath"] = (
                        "/external_wsi/0123456789abcdef/example.svs"
                    )
            d_artifact = deepcopy(h_artifact)
            d_artifact["contract"] = "D.DxPairs"
            d_artifact["artifact_id"] = "D-case-001"
            d_artifact["producer"] = "test/d"
            d_path = case_root / "D_dx_pairs.json"
            h_path = case_root / "H_matches.json"
            i_path = case_root / "I_selected_rois.json"
            d_path.write_text(json.dumps(d_artifact) + "\n", encoding="utf-8")
            h_path.write_text(json.dumps(h_artifact) + "\n", encoding="utf-8")

            local_prefix = temp_path / "local-datasets"
            local_source = local_prefix / "BRACS/example"
            local_source.mkdir(parents=True)
            (local_source / "example.svs").touch()
            hpc_prefix = temp_path / "hpc-datasets"
            hpc_source = hpc_prefix / "BRACS/example"
            hpc_source.mkdir(parents=True)
            (hpc_source / "example.svs").touch()

            runtime_config, configuration = (
                run_pipeline._prepare_clee_runtime_config(
                    run_pipeline.PROFILES["production"]["clee"],
                    None,
                    passing_root,
                    materialize=True,
                )
            )
            self.assertIsNotNone(runtime_config)
            case_record = run_pipeline.build_clee_handoff_case(
                artifacts=passing_root,
                case_id="case-001",
                d_path=d_path,
                h_path=h_path,
                i_path=i_path,
                external_wsi_mounts=[
                    (local_source, "/external_wsi/0123456789abcdef")
                ],
                data_prefix_path=local_prefix,
            )
            handoff_path = run_pipeline.write_clee_handoff(
                artifacts=passing_root,
                source_pipeline="full",
                cases=[case_record],
                clee_configuration=configuration,
                clee_runtime_config=runtime_config,
            )
            (passing_root / "run_manifest.json").write_text(
                json.dumps(
                    {
                        "profile": "production",
                        "pass_to_hpc_clee": True,
                        "clee_handoff": handoff_path.name,
                        "passed_cases": [case_record],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            _, validated_config, cases = run_Epipeline_SIF._validate_handoff(
                passing_root,
                hpc_prefix,
            )
            self.assertEqual(runtime_config, validated_config)
            self.assertEqual(
                [(hpc_source.resolve(), "/external_wsi/0123456789abcdef")],
                cases[0]["external_wsi_mounts"],
            )

            (passing_root / "run_manifest.json").write_text(
                json.dumps(
                    {
                        "profile": "production",
                        "pass_to_hpc_clee": False,
                        "clee_handoff": handoff_path.name,
                        "passed_cases": [case_record],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "explicit"):
                run_Epipeline_SIF._validate_handoff(passing_root, hpc_prefix)

            (passing_root / "run_manifest.json").write_text(
                json.dumps(
                    {
                        "profile": "production",
                        "pass_to_hpc_clee": True,
                        "clee_handoff": handoff_path.name,
                        "passed_cases": [case_record],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            def fake_run_clee(stage, inputs, output, config, **kwargs):
                artifact = json.loads(
                    (
                        ROOT
                        / "components/person_d/examples/"
                        "H_matches.empty.expected.json"
                    ).read_text(encoding="utf-8")
                )
                artifact["contract"] = "I.CLEESelectedROIs"
                artifact["artifact_id"] = "I-case-001"
                artifact["producer"] = "test/person-e"
                artifact["payload"].setdefault("reference_versions", {})[
                    "clee_inference"
                ] = {
                    "max_roi_dxitem_inputs_per_forward": 500,
                    "execution_statuses": ["native_completed"],
                    "model_parallelism": {
                        "mode": "pipeline_parallel",
                        "requested_num_gpus": 4,
                        "visible_num_gpus": 4,
                        "text_layers_on_gpu": [0, 11, 11, 12],
                        "vision_device": "cuda:0",
                    },
                    "attention_backend": {
                        "implementation": "flash_attention_3",
                        "package": "flash-attn-3",
                        "package_version": "3.0.0b1",
                    },
                }
                output.write_text(
                    json.dumps(artifact) + "\n",
                    encoding="utf-8",
                )
                return {
                    "stage": stage,
                    "elapsed_seconds": 0.01,
                    "execution_status": "executed",
                    "max_roi_dxitem_inputs_per_forward": kwargs[
                        "max_roi_dxitem_inputs_per_forward"
                    ],
                }

            argv = [
                str(ROOT / "pipeline/run_Epipeline_SIF.py"),
                "--load-passing-result-path",
                str(passing_root),
                "--data-prefix-path",
                str(hpc_prefix),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(
                    run_pipeline,
                    "run_component",
                    side_effect=fake_run_clee,
                ),
                redirect_stdout(io.StringIO()),
            ):
                run_Epipeline_SIF.main()

            e_manifest = json.loads(
                (passing_root / "E_run_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(500, e_manifest["max_roi_dxitem_inputs_per_forward"])
            self.assertEqual(4, e_manifest["pp_num_gpus"])
            self.assertEqual(
                "flash_attention_3",
                e_manifest["attention_implementation"],
            )
            self.assertEqual("bfloat16", e_manifest["model_dtype"])
            self.assertEqual("case-001", e_manifest["completed_cases"][0]["case_id"])
            self.assertTrue(e_manifest["all_handoff_cases_completed"])
            self.assertEqual("finished", e_manifest["run_state"])

            # Nothing left to resume once every handed-off case is recorded.
            with (
                patch.object(sys, "argv", [*argv, "--resume"]),
                patch.object(run_pipeline, "run_component", side_effect=fake_run_clee) as resumed,
                redirect_stdout(io.StringIO()),
            ):
                run_Epipeline_SIF.main()
            resumed.assert_not_called()

            # Simulate an interrupted run: I exists on disk but is not recorded.
            (passing_root / "E_run_manifest.json").unlink()
            self.assertTrue(i_path.exists())
            with self.assertRaises(FileExistsError):
                with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                    run_Epipeline_SIF.main()
            with (
                patch.object(sys, "argv", [*argv, "--resume"]),
                patch.object(run_pipeline, "run_component", side_effect=fake_run_clee) as resumed,
                redirect_stdout(io.StringIO()),
            ):
                run_Epipeline_SIF.main()
            resumed.assert_called_once()
            self.assertEqual(1, len(list(case_root.glob("I_selected_rois.json.orphan-*"))))
            e_manifest = json.loads((passing_root / "E_run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(["case-001"], [item["case_id"] for item in e_manifest["completed_cases"]])
            self.assertTrue(e_manifest["all_handoff_cases_completed"])

    def test_full_pipeline_passes_d_and_h_without_running_person_e(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        source["case_list"][0]["tissue_blocks"][0]["stains"][0][
            "filepath"
        ] = "example/not-opened.example"
        structured_report = json.loads(
            (
                ROOT
                / "components/person_a/examples/report_decompose/"
                "D_dx_pairs.expected.json"
            ).read_text(encoding="utf-8")
        )["payload"]["case_list"][0]["structured_report"]
        WORK.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            run_dir = Path(temp_dir)
            data_prefix = run_dir / "datasets"
            slide = data_prefix / "example/not-opened.example"
            slide.parent.mkdir(parents=True)
            slide.touch()
            case_list = run_dir / "cases.json"
            literature = run_dir / "A_literature.json"
            artifacts = run_dir / "artifacts"
            case_list.write_text(json.dumps(source) + "\n", encoding="utf-8")
            literature.touch()
            called_stages: list[str] = []

            def fake_run_component(stage, inputs, output, config, **kwargs):
                called_stages.append(stage)
                if stage == "report_decompose":
                    payload = json.loads(inputs[0].read_text(encoding="utf-8"))
                    payload["data_mode"] = "inference"
                    case = payload["case_list"][0]
                    case["structured_report"] = deepcopy(structured_report)
                    for block in case["tissue_blocks"]:
                        for stain in block["stains"]:
                            stain["roi_num"] = 0
                            stain["roi_list"] = []
                    artifact = {
                        "contract": "D.DxPairs",
                        "schema_version": "2.0",
                        "artifact_id": "D-example-case",
                        "case_id": "example-case",
                        "producer": "test/report",
                        "payload": payload,
                    }
                    validate_artifact(artifact, "D.DxPairs")
                    output.write_text(
                        json.dumps(artifact) + "\n",
                        encoding="utf-8",
                    )
                elif stage == "visual_filter":
                    d_path = output.parent / "D_dx_pairs.json"
                    artifact = json.loads(d_path.read_text(encoding="utf-8"))
                    artifact["contract"] = "H.MatchedROIs"
                    artifact["artifact_id"] = "H-example-case"
                    artifact["producer"] = "test/visual-filter"
                    validate_artifact(artifact, "H.MatchedROIs")
                    output.write_text(
                        json.dumps(artifact) + "\n",
                        encoding="utf-8",
                    )
                return {
                    "stage": stage,
                    "elapsed_seconds": 0.01,
                    "execution_status": "executed",
                }

            argv = [
                str(ROOT / "pipeline/run_pipeline.py"),
                "--profile",
                "production",
                "--executor",
                "docker",
                "--case-list",
                str(case_list),
                "--data-prefix-path",
                str(data_prefix),
                "--literature",
                str(literature),
                "--artifacts",
                str(artifacts),
                "--pass-to-hpc-clee",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(run_pipeline, "_assert_production_literature"),
                patch.object(
                    run_pipeline,
                    "run_component",
                    side_effect=fake_run_component,
                ),
                redirect_stdout(io.StringIO()),
            ):
                run_pipeline.main()

            self.assertNotIn("clee", called_stages)
            self.assertFalse(
                (artifacts / "cases/example-case/I_selected_rois.json").exists()
            )
            manifest = json.loads(
                (artifacts / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["pass_to_hpc_clee"])
            self.assertEqual([], manifest["completed_cases"])
            self.assertEqual(["example-case"], [
                item["case_id"] for item in manifest["passed_cases"]
            ])
            self.assertEqual("clee_handoff.json", manifest["clee_handoff"])
            _, _, validated_cases = run_Epipeline_SIF._validate_handoff(
                artifacts,
                data_prefix,
            )
            self.assertEqual("example-case", validated_cases[0]["case_id"])

    def test_person_e_pipeline_flags_are_exposed_by_all_relevant_runners(self) -> None:
        for script_name in (
            "run_pipeline.py",
            "run_pipeline_SIF.py",
            "run_CDEpipeline.py",
            "run_CEpipeline.py",
        ):
            with self.subTest(script=script_name):
                result = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "pipeline" / script_name),
                        "--help",
                    ],
                    cwd=ROOT,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertIn("--data-prefix-path", result.stdout)
                self.assertIn("--has-structured-report", result.stdout)
                self.assertIn("--pass-to-hpc-clee", result.stdout)
                self.assertIn(
                    "--max_roi_dxitem_inputs_per_forward",
                    result.stdout,
                )
                self.assertIn("--person-e-pp-num-gpus", result.stdout)
                self.assertIn(
                    "--person-e-attention-implementation",
                    result.stdout,
                )
                if script_name in {
                    "run_pipeline.py",
                    "run_pipeline_SIF.py",
                    "run_CDEpipeline.py",
                }:
                    self.assertIn(
                        "--load-visual-attribute-path",
                        result.stdout,
                    )

        e_result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "pipeline/run_Epipeline_SIF.py"),
                "--help",
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("--load-passing-result-path", e_result.stdout)
        self.assertIn("--data-prefix-path", e_result.stdout)

        ab_result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "pipeline/run_ABpipeline.py"),
                "--help",
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("--data-prefix-path", ab_result.stdout)

    def test_reduced_cde_and_ce_runners_accept_structured_reports(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        raw_case = source["case_list"][0]
        raw_case["report_raw_content"] = ""
        raw_case["structured_report"] = {
            "reportType": "Biopsy",
            "reportSubTypes": ["example biopsy"],
            "DxItems": {
                "Example_Diagnostic_Item": {
                    "DxResultCls": "Provided diagnosis (PD)",
                    "DxResultTxt": "Provided structured diagnosis",
                }
            },
        }

        WORK.mkdir(parents=True, exist_ok=True)
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        for script_name, expected_output in (
            ("run_CDEpipeline.py", "J_attributes.json"),
            ("run_CEpipeline.py", "H_ce_direct.json"),
        ):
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
                    "--data-prefix-path",
                    str(run_dir),
                    "--artifacts",
                    str(artifacts),
                    "--has-structured-report",
                ]
                if script_name == "run_CDEpipeline.py":
                    command.extend(
                        [
                            "--visualattr-condition-path",
                            str(
                                ROOT.parent
                                / "reference/other/"
                                / "[typeLevel]visualAttrs_v1.2.1_2603241656.json"
                            ),
                        ]
                    )

                result = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=environment,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    0,
                    result.returncode,
                    f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
                )

                case_directory = artifacts / "cases/example-case"
                d_artifact = json.loads(
                    (case_directory / "D_dx_pairs.json").read_text(
                        encoding="utf-8"
                    )
                )
                validate_artifact(d_artifact, "D.DxPairs")
                self.assertEqual(
                    run_pipeline.STRUCTURED_REPORT_PRODUCER,
                    d_artifact["producer"],
                )
                dx_record = d_artifact["payload"]["case_list"][0][
                    "structured_report"
                ]["DxItems"]["Example_Diagnostic_Item"]
                self.assertEqual(
                    "Provided diagnosis (PD)", dx_record["DxResultCls"]
                )
                self.assertNotIn("raw_DxResultCls", dx_record)
                self.assertTrue((case_directory / expected_output).is_file())

                materialized_input = json.loads(
                    (case_directory / "case_input.json").read_text(
                        encoding="utf-8"
                    )
                )
                materialized_case = materialized_input["case_list"][0]
                self.assertNotIn("structured_report", materialized_case)
                self.assertEqual(
                    run_pipeline.STRUCTURED_REPORT_RAW_TEXT_PLACEHOLDER,
                    materialized_case["report_raw_content"],
                )

                manifest = json.loads(
                    (artifacts / "run_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertTrue(manifest["has_structured_report"])
                self.assertNotIn(
                    "report_decompose",
                    {
                        record["stage"]
                        for record in manifest["component_executions"]
                    },
                )

    def test_full_and_ab_runners_forward_chunk_override(self) -> None:
        source = json.loads(FIXTURE.read_text(encoding="utf-8"))
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as temp_dir:
            run_dir = Path(temp_dir)
            case_list = run_dir / "cases.json"
            literature = run_dir / "A_literature.json"
            wsi = run_dir / "example.svs"
            wsi.touch()
            source["case_list"][0]["tissue_blocks"][0]["stains"][0][
                "filepath"
            ] = "example.svs"
            case_list.write_text(
                json.dumps(source, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            for runner, name in (
                (run_pipeline, "full"),
                (run_ABpipeline, "ab"),
            ):
                calls = []

                def fake_run_component(stage, inputs, output, config, **kwargs):
                    calls.append((stage, kwargs))
                    return {"stage": stage, "elapsed_seconds": 0.01}

                artifacts = run_dir / f"{name}-artifacts"
                argv = [
                    str(ROOT / "pipeline" / f"run_{name}.py"),
                    "--profile",
                    "production",
                    "--executor",
                    "docker",
                    "--case-list",
                    str(case_list),
                    "--data-prefix-path",
                    str(run_dir),
                    "--literature",
                    str(literature),
                    "--artifacts",
                    str(artifacts),
                    "--chunk_num=4",
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(
                        run_pipeline,
                        "_assert_production_literature",
                    ),
                    patch.object(
                        run_pipeline,
                        "run_component",
                        side_effect=fake_run_component,
                    ),
                    patch.object(
                        run_ABpipeline,
                        "_generation_model_output_present",
                        return_value=False,
                    ),
                    redirect_stdout(io.StringIO()),
                ):
                    runner.main()

                by_stage = {stage: kwargs for stage, kwargs in calls}
                for stage in ("knowledge_retrieval", "query_generation"):
                    self.assertEqual(4, by_stage[stage]["chunk_num"])
                    self.assertTrue(
                        by_stage[stage]["runtime_config"].is_file()
                    )
                for stage, kwargs in calls:
                    if stage == "clee":
                        self.assertEqual(
                            500,
                            kwargs[
                                "max_roi_dxitem_inputs_per_forward"
                            ],
                        )
                        self.assertTrue(kwargs["runtime_config"].is_file())
                    elif stage not in {
                        "knowledge_retrieval",
                        "query_generation",
                    }:
                        self.assertIsNone(kwargs["runtime_config"])
                        self.assertIsNone(kwargs["chunk_num"])

                manifest = json.loads(
                    (artifacts / "run_manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(
                    4,
                    manifest["chunk_configuration"]["effective_chunk_num"],
                )
                self.assertEqual(
                    "cli",
                    manifest["chunk_configuration"]["source"],
                )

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
                "--data-prefix-path",
                str(run_dir),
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
            prior_results = run_dir / "prior-person-c"
            prior_results.mkdir()
            (prior_results / "E_rois.json").write_bytes(e_path.read_bytes())
            prior_person_d = run_dir / "prior-person-d"
            prior_person_d.mkdir()
            (prior_person_d / "J_attributes.json").write_bytes(
                (artifacts / "cases/example-case/J_attributes.json").read_bytes()
            )
            subprocess.run(
                pipeline_command,
                cwd=ROOT,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )

            validate_artifact(
                json.loads(literature.read_text(encoding="utf-8")), "A.Literature"
            )
            case_dir = artifacts / "cases/example-case"
            filenames = {
                "D.DxPairs": "D_dx_pairs.json",
                "E.ROIs": "E_rois.json",
                "F.Chunks": "F_chunks.json",
                "G.VisualAttributeQueries": "G_queries.json",
                "J.VisualAttributes": "J_attributes.json",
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
            self.assertEqual(
                [], list(iter_rois(results["J.VisualAttributes"]["payload"]))
            )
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
                "cases/example-case/J_attributes.json",
                manifest["completed_cases"][0]["visual_attributes_path"],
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
            self.assertEqual("executed", interest_record["execution_status"])
            self.assertIsNone(manifest["load_interest_pattern_path"])
            self.assertIsNone(manifest["load_visual_attribute_path"])

            subprocess.run(
                [
                    *pipeline_command,
                    "--load-interest-pattern-path",
                    str(prior_results),
                    "--load-visual-attribute-path",
                    str(prior_person_d),
                ],
                cwd=ROOT,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )
            loaded_manifest = json.loads(
                (artifacts / "run_manifest.json").read_text(encoding="utf-8")
            )
            loaded_interest_record = next(
                item
                for item in loaded_manifest["executions"]
                if item["stage"] == "interest_pattern"
            )
            self.assertEqual(
                str(prior_results),
                loaded_manifest["load_interest_pattern_path"],
            )
            self.assertEqual(
                str(prior_person_d),
                loaded_manifest["load_visual_attribute_path"],
            )
            self.assertEqual(
                "loaded_existing_artifact",
                loaded_interest_record["execution_status"],
            )
            self.assertIn("artifact_sha256", loaded_interest_record)
            self.assertEqual(
                str(prior_results / "E_rois.json"),
                loaded_interest_record["source_artifact_path"],
            )
            loaded_visual_record = next(
                item
                for item in loaded_manifest["executions"]
                if item["stage"] == "visual_attribute_extraction"
            )
            self.assertEqual(
                "loaded_existing_artifact",
                loaded_visual_record["execution_status"],
            )
            self.assertIn("artifact_sha256", loaded_visual_record)
            self.assertEqual(
                str(prior_person_d / "J_attributes.json"),
                loaded_visual_record["source_artifact_path"],
            )

    def test_reduced_runners_load_explicit_reusable_outputs(self) -> None:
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
                    "--data-prefix-path",
                    str(run_dir),
                    "--artifacts",
                    str(artifacts),
                ]
                if script_name == "run_CDEpipeline.py":
                    command.extend(
                        [
                            "--visualattr-condition-path",
                            str(
                                ROOT.parent
                                / "reference/other/"
                                "[typeLevel]visualAttrs_v1.2.1_2603241656.json"
                            ),
                        ]
                    )
                subprocess.run(
                    command,
                    cwd=ROOT,
                    env=environment,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                prior_results = run_dir / "prior-person-c"
                prior_case = prior_results / "example-case"
                prior_case.mkdir(parents=True)
                (prior_case / "E_rois.json").write_bytes(
                    (artifacts / "cases/example-case/E_rois.json").read_bytes()
                )
                if script_name == "run_CDEpipeline.py":
                    (prior_case / "J_attributes.json").write_bytes(
                        (
                            artifacts
                            / "cases/example-case/J_attributes.json"
                        ).read_bytes()
                    )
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
                self.assertEqual("executed", interest_record["execution_status"])
                self.assertIsNone(manifest["load_interest_pattern_path"])
                self.assertIsNone(manifest.get("load_visual_attribute_path"))

                load_command = [
                    *command,
                    "--load-interest-pattern-path",
                    str(prior_results),
                ]
                if script_name == "run_CDEpipeline.py":
                    load_command.extend(
                        [
                            "--load-visual-attribute-path",
                            str(prior_results),
                        ]
                    )
                subprocess.run(
                    load_command,
                    cwd=ROOT,
                    env=environment,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                loaded_manifest = json.loads(
                    (artifacts / "run_manifest.json").read_text(encoding="utf-8")
                )
                loaded_interest_record = next(
                    item
                    for item in loaded_manifest["component_executions"]
                    if item["stage"] == "interest_pattern"
                )
                self.assertEqual(
                    "loaded_existing_artifact",
                    loaded_interest_record["execution_status"],
                )
                if script_name == "run_CDEpipeline.py":
                    loaded_visual_record = next(
                        item
                        for item in loaded_manifest["component_executions"]
                        if item["stage"] == "visual_attribute_extraction"
                    )
                    self.assertEqual(
                        "loaded_existing_artifact",
                        loaded_visual_record["execution_status"],
                    )
                    self.assertEqual(
                        str(prior_results),
                        loaded_manifest["load_visual_attribute_path"],
                    )


if __name__ == "__main__":
    unittest.main()
