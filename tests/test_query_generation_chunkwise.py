"""Chunkwise condition generation: G assembly, routing and provenance (no GPU needed)."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from components.person_a.chunkwise_condition_generator import (
    CONDITIONS,
    aggregate,
    render_prompt,
    template_option_keys,
)
from components.person_a.query_generation import generate_artifact
from contracts.histologic_type import ATYPICAL_DUCTAL_HYPERPLASIA
from contracts.metadata import dx_items
from contracts.paths import REFERENCE_ROOT
from contracts.runtime import validate_artifact


PERSON_A_REFERENCE = REFERENCE_ROOT / "person_a/template_ref"
NORMAL = "Normal(N)"
PB = "Pathological Benign(PB)"
VISUAL_ATTRS = {
    "Cellular_and_Nuclear": {
        "Cell_Pleomorphism": {"type": "nominal", "options": ["Monomorphic", "Pleomorphic"],
                              "normal": ["Monomorphic"]},
        "Polarity": {"type": "ordinal", "options": ["Maintained", "Lost"], "normal": ["Maintained"]},
    }
}
OPTION_KEYS = template_option_keys(VISUAL_ATTRS)


class FakeChunkwiseGenerator:
    """Stands in for the GPU model: conditions depend only on which chunks are given."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.provenance = {"generator": "chunkwise_condition_classifier", "condition_mode": "text_grounded",
                           "mention_threshold": 0.75}

    def generate(self, chunks: list[dict]):
        self.calls.append([chunk["chunk_id"] for chunk in chunks])
        nested = {"Cellular_and_Nuclear": {
            "Cell_Pleomorphism": {"Monomorphic": "Must_True", "Pleomorphic": "Not_Mentioned"},
            "Polarity": {"Maintained": "High_Possibly_True", "Lost": "Must_False"}}}
        options = {key: {"condition": nested[key.split("|")[0]][key.split("|")[1]][key.split("|")[2]],
                         "condition_source": "chunk_text", "source_chunk_id": chunks[-1]["chunk_id"]}
                   for key in OPTION_KEYS}
        return nested, options


def _d_artifact() -> dict:
    return {
        "contract": "D.DxPairs",
        "schema_version": "2.0",
        "artifact_id": "D-case-001",
        "case_id": "case-001",
        "producer": "test",
        "payload": {
            "data_mode": "inference",
            "DxItem_list": ["Histologic_Type"],
            "reference_versions": {},
            "case_list": [
                {
                    "sample_idx": 0,
                    "case_id": "case-001",
                    "hospital": "TEST",
                    "patient_info": {},
                    "date": "",
                    "source": {},
                    "organ": "Breast",
                    "report_raw_content": "Deidentified report",
                    "structured_report": {
                        "reportType": None,
                        "reportSubTypes": None,
                        "DxItems": {
                            "Histologic_Type": {
                                "dx_pair_id": "case-001-dx-001",
                                "source_report_id": "report-001",
                                "DxResultCls": ATYPICAL_DUCTAL_HYPERPLASIA,
                                "DxResultTxt": "Atypical ductal hyperplasia",
                                "DxResultRawTxt": "Focal atypical ductal hyperplasia",
                                "referenceBlock": None,
                                "referenceType": ["HE"],
                                "referenceWSI": ["case-001-he"],
                                "appear_reportTypes": ["Pathology"],
                                "optionTypes": "single_choice",
                                "has_numericalData": False,
                            }
                        },
                    },
                    "tissue_blocks": [
                        {
                            "block_id": "A",
                            "memo": "",
                            "stains": [
                                {
                                    "stain_id": "case-001-he",
                                    "stain_type": "HE",
                                    "filename": "case-001-he.svs",
                                    "filepath": "/data/case-001-he.svs",
                                    "memo": "",
                                    "roi_num": 0,
                                    "roi_list": [],
                                }
                            ],
                        }
                    ],
                    "memo": "",
                }
            ],
        },
    }


def _f_artifact(count: int = 5) -> dict:
    chunks = []
    for index in range(count):
        chunks.append(
            {
                "chunk_id": f"case-001-chunk-{index + 1:03d}",
                "dx_pair_id": "case-001-dx-001",
                "literature_id": "literature-001",
                "section_id": f"section-{index + 1:03d}",
                "source_idx": 0,
                "section_idx": index,
                "title_list": ["Breast", "Atypical ductal hyperplasia", None, None],
                "literature_title": "Deidentified reference",
                "section_title": "Histopathology",
                "source_href": None,
                "text": f"Reference evidence {index + 1}",
                "retrieval_rank": index + 1,
                "relevance_score": 1.0,
            }
        )
    return {
        "contract": "F.Chunks",
        "schema_version": "2.0",
        "artifact_id": "F-case-001",
        "case_id": "case-001",
        "producer": "test",
        "payload": {"corpus_id": "test-corpus", "chunks": chunks},
    }


def _with_dx(result: str) -> dict:
    artifact = _d_artifact()
    record = artifact["payload"]["case_list"][0]["structured_report"]["DxItems"]["Histologic_Type"]
    record["DxResultCls"] = result
    return artifact


def _config(root: Path, **backend) -> dict:
    template = {"version": "1.2.1", "type": "visualAttributeTemplate", "conditionLabels": list(CONDITIONS),
                "visualAttrs": VISUAL_ATTRS}
    head_dir = root / "head"
    head_dir.mkdir()
    (head_dir / "head_config.json").write_text(json.dumps({
        "conditions": CONDITIONS, "option_keys": OPTION_KEYS, "mention_threshold": 0.75,
        "supported_classes": {ATYPICAL_DUCTAL_HYPERPLASIA: 2, PB: 5}}), encoding="utf-8")
    normal_conditions = {"Cellular_and_Nuclear": {
        "Cell_Pleomorphism": {"options": ["Monomorphic", "Pleomorphic"], "type": "nominal",
                              "conditions": {"Monomorphic": "Must_True", "Pleomorphic": "Must_False"}},
        "Polarity": {"options": ["Maintained", "Lost"], "type": "ordinal",
                     "conditions": {"Maintained": "Must_True", "Lost": "Must_False"}}}}
    (root / "normal.json").write_text(json.dumps({"entry": {
        "DxResult": NORMAL, "typeLevel_idx": 6, "visualAttrs": normal_conditions}}), encoding="utf-8")
    (root / "template.json").write_text(json.dumps(template), encoding="utf-8")
    return {
        "component_version": "person-a/query-generation:test",
        "asset_integrity": "record_only",
        "visual_attribute_template_path": str(root / "template.json"),
        "normal_default_path": str(root / "normal.json"),
        "backend": {"mode": "chunkwise_condition_classifier", "condition_mode": "text_grounded",
                    "head_path": str(head_dir), **backend},
    }


def _query(artifact: dict) -> dict:
    return dx_items(artifact["payload"])["Histologic_Type"]["visualAttrQueries"][0]


class ChunkwiseQueryGenerationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(dir=PERSON_A_REFERENCE)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = _config(self.root)

    def test_supported_class_uses_every_chunk_in_rank_order(self) -> None:
        generator = FakeChunkwiseGenerator()
        chunks = _f_artifact(count=7)
        chunks["payload"]["chunks"].reverse()
        artifact = generate_artifact(_d_artifact(), chunks, self.config, generator=generator)
        validate_artifact(artifact, "G.VisualAttributeQueries")
        self.assertEqual([[f"case-001-chunk-{i:03d}" for i in range(1, 8)]], generator.calls)
        query = _query(artifact)
        self.assertEqual("mapped", query["criteria_status"])
        criteria = query["diagnosticCriteria"]
        self.assertEqual(2, criteria["typeLevel_idx"])
        self.assertEqual({"Maintained": "High_Possibly_True", "Lost": "Must_False"},
                         criteria["visualAttrs"]["Cellular_and_Nuclear"]["Polarity"]["conditions"])
        provenance = artifact["payload"]["reference_versions"]["chunkwise_condition_generation"]
        self.assertEqual("text_grounded", provenance["option_provenance_by_dx_pair"]["case-001-dx-001"]["condition_source"])
        self.assertIn("visual_attribute_template", artifact["payload"]["reference_versions"])
        self.assertNotIn("type_level_visual_attrs", artifact["payload"]["reference_versions"])

    def test_any_chunk_count_is_accepted(self) -> None:
        for count in (1, 3, 5, 7):
            generator = FakeChunkwiseGenerator()
            generate_artifact(_d_artifact(), _f_artifact(count=count), self.config, generator=generator)
            self.assertEqual(count, len(generator.calls[0]))

    def test_supported_class_without_chunks_is_all_not_mentioned(self) -> None:
        generator = FakeChunkwiseGenerator()
        artifact = generate_artifact(_with_dx(PB), _f_artifact(count=0), self.config, generator=generator)
        validate_artifact(artifact, "G.VisualAttributeQueries")
        self.assertEqual([], generator.calls)
        query = _query(artifact)
        self.assertEqual("mapped", query["criteria_status"])
        values = {v for f in query["diagnosticCriteria"]["visualAttrs"]["Cellular_and_Nuclear"].values()
                  for v in f["conditions"].values()}
        self.assertEqual({"Not_Mentioned"}, values)
        provenance = artifact["payload"]["reference_versions"]["chunkwise_condition_generation"]
        self.assertEqual("no_chunks", provenance["option_provenance_by_dx_pair"]["case-001-dx-001"]["condition_source"])

    def test_normal_uses_type_level_default_without_model(self) -> None:
        artifact = generate_artifact(_with_dx(NORMAL), _f_artifact(count=0), self.config, generator=None)
        validate_artifact(artifact, "G.VisualAttributeQueries")
        criteria = _query(artifact)["diagnosticCriteria"]
        self.assertEqual(6, criteria["typeLevel_idx"])
        self.assertEqual({"Maintained": "Must_True", "Lost": "Must_False"},
                         criteria["visualAttrs"]["Cellular_and_Nuclear"]["Polarity"]["conditions"])
        provenance = artifact["payload"]["reference_versions"]["chunkwise_condition_generation"]
        self.assertFalse(provenance["model_loaded"])
        self.assertIn("normal_typeLevel_default", provenance)

    def test_unsupported_class_is_unmapped(self) -> None:
        artifact = generate_artifact(_with_dx("Others(O)"), _f_artifact(count=0), self.config, generator=None)
        validate_artifact(artifact, "G.VisualAttributeQueries")
        query = _query(artifact)
        self.assertEqual("unmapped", query["criteria_status"])
        self.assertIsNone(query["diagnosticCriteria"])

    def test_backend_and_condition_mode_are_validated(self) -> None:
        bad_mode = deepcopy(self.config)
        bad_mode["backend"]["mode"] = "learnable_soft_prompt"
        with self.assertRaisesRegex(ValueError, "no condition-reference fallback"):
            generate_artifact(_d_artifact(), _f_artifact(), bad_mode, generator=FakeChunkwiseGenerator())
        bad_condition = deepcopy(self.config)
        bad_condition["backend"]["condition_mode"] = "typeLevel"
        with self.assertRaisesRegex(ValueError, "condition_mode"):
            generate_artifact(_d_artifact(), _f_artifact(), bad_condition, generator=FakeChunkwiseGenerator())

    def test_f_rejects_duplicate_rank_chunk_id_and_foreign_dx_pair(self) -> None:
        duplicate_rank = _f_artifact()
        duplicate_rank["payload"]["chunks"][1]["retrieval_rank"] = 1
        with self.assertRaisesRegex(ValueError, "duplicate retrieval_rank"):
            generate_artifact(_d_artifact(), duplicate_rank, self.config, generator=FakeChunkwiseGenerator())
        duplicate_id = _f_artifact()
        duplicate_id["payload"]["chunks"][1]["chunk_id"] = duplicate_id["payload"]["chunks"][0]["chunk_id"]
        with self.assertRaisesRegex(ValueError, "duplicate chunk_id"):
            generate_artifact(_d_artifact(), duplicate_id, self.config, generator=FakeChunkwiseGenerator())
        foreign = _f_artifact()
        foreign["payload"]["chunks"][0]["dx_pair_id"] = "foreign-dx"
        with self.assertRaisesRegex(ValueError, "absent from D"):
            generate_artifact(_d_artifact(), foreign, self.config, generator=FakeChunkwiseGenerator())


class AggregationTest(unittest.TestCase):
    def test_max_mentioned_chunk_and_threshold(self) -> None:
        nm = CONDITIONS.index("Not_Mentioned")
        probs = np.zeros((2, 2, 6))
        # option 0: chunk 1 is confident (P(NM)=0.1) -> its argmax informative condition
        probs[0, 0, nm], probs[0, 0, 2] = 0.6, 0.4
        probs[1, 0, nm], probs[1, 0, 1] = 0.1, 0.9
        # option 1: best chunk only reaches P(mentioned)=0.3 < 0.75 -> Not_Mentioned
        probs[0, 1, nm], probs[0, 1, 0] = 0.7, 0.3
        probs[1, 1, nm] = 1.0
        conditions, sources, p_max = aggregate(probs, 0.75)
        self.assertEqual([CONDITIONS.index("Must_False"), nm], conditions)
        self.assertEqual(1, sources[0])
        self.assertAlmostEqual(0.3, p_max[1])


class PromptTest(unittest.TestCase):
    def test_one_readout_marker_per_option(self) -> None:
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return messages[1]["content"][0]["text"]

        chunk = {"literature_title": "UDH", "section_title": "Histopathology", "text": "Cohesive cells."}
        text = render_prompt(Tokenizer(), list("ABCDEF"), chunk, OPTION_KEYS)
        self.assertEqual(len(OPTION_KEYS), text.count("<|fim_suffix|>"))
        self.assertIn("Literature: UDH\nSection: Histopathology", text)
        self.assertIn("A: Must_True", text)


class ProductionAssetTest(unittest.TestCase):
    def test_production_head_matches_template_and_manifest(self) -> None:
        from components.person_a.asset_integrity import load_external_asset_manifest

        component = Path(__file__).resolve().parents[1] / "components/person_a"
        config = json.loads((component / "configs/query_generation.production.json").read_text(encoding="utf-8"))
        self.assertEqual("chunkwise_condition_classifier", config["backend"]["mode"])
        self.assertEqual("text_grounded", config["backend"]["condition_mode"])
        mounts = {a["expected_mount_path"] for a in load_external_asset_manifest()["assets"]}
        head_mount = "/" + config["backend"]["head_path"].removeprefix("../")
        self.assertIn("/" + config["backend"]["model_path"].removeprefix("../"), mounts)
        self.assertIn(head_mount + "/head_config.json", mounts)
        self.assertIn(head_mount + "/head.safetensors", mounts)
        self.assertIn("/" + config["normal_default_path"].removeprefix("../"), mounts)
        head_config = REFERENCE_ROOT.parent / head_mount.lstrip("/") / "head_config.json"
        template = REFERENCE_ROOT.parent / config["visual_attribute_template_path"].removeprefix("../")
        if not head_config.is_file() or not template.is_file():
            self.skipTest("production reference assets are not mounted")
        head = json.loads(head_config.read_text(encoding="utf-8"))
        visual = json.loads(template.read_text(encoding="utf-8"))["visualAttrs"]
        self.assertEqual(template_option_keys(visual), head["option_keys"])
        self.assertEqual(CONDITIONS, head["conditions"])
        self.assertEqual(config["backend"]["model_revision"], head["backbone"]["revision"])


if __name__ == "__main__":
    unittest.main()
