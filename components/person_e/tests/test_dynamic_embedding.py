from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch

from components.person_e.adapter import CheckpointSupport
from components.person_e.clee import _mapped_case_result, _record_support
from components.person_e.dynamic_embedding import (
    ALL_DESIGNS,
    canonical_label,
    dynamic_embedding_options,
    generate_missing_embeddings,
    inference_sentence,
)
from components.person_e.embedding_catalog import (
    embedding_filename,
    load_embedding_bank,
)

MODEL = "medgemma-1.5-4b-it"


def _vector(text: str, salt: str) -> torch.Tensor:
    digest = hashlib.sha256(f"{salt}:{text}".encode()).digest()
    return torch.tensor([digest[i] / 255.0 for i in range(4)], dtype=torch.float32)


def _fake_embedder(texts):
    return {
        text: {"eosToken": _vector(text, "eos"), "meanPooling": _vector(text, "mean")}
        for text in texts
    }


@contextmanager
def _fake_text_model(model_path, **kwargs):
    yield _fake_embedder, (lambda sentence: f"<chat>{sentence}</chat>")


def _write_base_catalog(root: Path) -> None:
    labels = ["Normal(N)", "Invasive Carcinoma(IC)"]
    entries = []
    for label in labels:
        filename = embedding_filename("pretrain", "Histologic_Type", label)
        sentence = inference_sentence("Histologic_Type", label, "is")
        torch.save(
            {
                "type": "pretrain",
                "content": {
                    "is": {
                        "sentence": sentence,
                        "embedding": {
                            MODEL: {
                                design: _vector(sentence, design)
                                for design in ALL_DESIGNS
                            }
                        },
                    }
                },
            },
            root / filename,
        )
        entries.append(
            {
                "type": "pretrain",
                "dx_item": "Histologic_Type",
                "dx_result": label,
                "filename": filename,
            }
        )
    (root / "embedding_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "clee_dxitem_embedding_catalog_v1",
                "dx_item_order": ["Histologic_Type"],
                "dx_result_order": {"Histologic_Type": labels},
                "entries": entries,
            }
        ),
        encoding="utf-8",
    )


def _support() -> CheckpointSupport:
    return CheckpointSupport(
        config_path=Path("config.json"),
        model_checkpoint_path=None,
        active_DxItem_list=("Histologic_Type",),
        active_DxResult_dict={"Histologic_Type": ("Normal(N)", "Invasive Carcinoma(IC)")},
        effective_DxItem_list=("Histologic_Type",),
        checkpoint_epoch=None,
    )


class DynamicEmbeddingTests(unittest.TestCase):
    def test_sentences_follow_pretrain_templates(self) -> None:
        self.assertEqual(canonical_label("Invasive Carcinoma(IC)"), "Invasive Carcinoma")
        self.assertEqual(
            inference_sentence("Histologic_Type", "Invasive Carcinoma(IC)", "is"),
            "histologic type is invasive carcinoma",
        )
        self.assertEqual(
            inference_sentence("Histologic_Type", "Lobular Carcinoma(LC)", "of"),
            "Lobular Carcinoma of Histologic Type",
        )
        with self.assertRaises(ValueError):
            inference_sentence("Histologic_Type", "X", "other")

    def test_generation_writes_overlay_and_never_touches_reference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base"
            overlay = Path(directory) / "overlay"
            base.mkdir()
            _write_base_catalog(base)
            before = {p.name: p.read_bytes() for p in base.iterdir()}

            written = generate_missing_embeddings(
                pairs=[("Histologic_Type", "Lobular Carcinoma(LC)")],
                base_dir=base,
                overlay_dir=overlay,
                model_name=MODEL,
                model_path=Path(directory),
                device="cpu",
                dtype=torch.float32,
                text_model_factory=_fake_text_model,
            )

            self.assertEqual(
                {p.name: p.read_bytes() for p in base.iterdir()}, before
            )
            self.assertEqual(len(written), 1)
            payload = torch.load(written[0], weights_only=True)
            self.assertEqual(payload["type"], "inference")
            slot = payload["content"]["is"]
            self.assertEqual(slot["sentence"], "histologic type is lobular carcinoma")
            designs = slot["embedding"][MODEL]
            self.assertEqual(set(designs), set(ALL_DESIGNS))
            self.assertTrue(
                torch.equal(
                    designs["eosToken"],
                    _vector("histologic type is lobular carcinoma", "eos"),
                )
            )
            centroid = torch.stack(
                [
                    _vector(inference_sentence("Histologic_Type", label, "is"), "meanPooling")
                    for label in ("Normal(N)", "Invasive Carcinoma(IC)")
                ]
            ).mean(dim=0)
            self.assertTrue(
                torch.allclose(
                    designs["classCentered"], designs["meanPooling"] - centroid
                )
            )

            bank = load_embedding_bank(base, ["is", "eosToken"], MODEL, overlay)
            self.assertEqual(
                set(bank["Histologic_Type"]),
                {"Normal(N)", "Invasive Carcinoma(IC)", "Lobular Carcinoma(LC)"},
            )
            # Without the overlay the reference catalog is unchanged.
            self.assertNotIn(
                "Lobular Carcinoma(LC)",
                load_embedding_bank(base, ["is", "eosToken"], MODEL)["Histologic_Type"],
            )

    def test_overlay_cannot_shadow_a_reference_pair(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base"
            overlay = Path(directory) / "overlay"
            base.mkdir()
            _write_base_catalog(base)
            generate_missing_embeddings(
                pairs=[("Histologic_Type", "Normal(N)")],
                base_dir=base,
                overlay_dir=overlay,
                model_name=MODEL,
                model_path=Path(directory),
                device="cpu",
                dtype=torch.float32,
                text_model_factory=_fake_text_model,
            )
            with self.assertRaisesRegex(ValueError, "both the reference catalog"):
                load_embedding_bank(base, ["is", "eosToken"], MODEL, overlay)

    def test_options_are_opt_in_and_native_only(self) -> None:
        native = {"backend": {"mode": "native", "model": {}}}
        self.assertIsNone(dynamic_embedding_options(native))
        native["backend"]["model"]["dynamic_DxResult_embeddings"] = {"enabled": False}
        self.assertIsNone(dynamic_embedding_options(native))
        native["backend"]["model"]["dynamic_DxResult_embeddings"] = {"enabled": True}
        with self.assertRaisesRegex(ValueError, "overlay_dir"):
            dynamic_embedding_options(native)
        native["backend"]["model"]["dynamic_DxResult_embeddings"] = {
            "enabled": True,
            "overlay_dir": "../run/cache/person_e/dxresult_embeddings",
        }
        options = dynamic_embedding_options(native)
        self.assertEqual(options["batch_size"], 1)
        self.assertEqual(options["max_length"], 512)
        fixture = {
            "backend": {
                "mode": "fixture",
                "model": {"dynamic_DxResult_embeddings": {"enabled": True}},
            }
        }
        self.assertIsNone(dynamic_embedding_options(fixture))

    def test_unseen_reported_result_is_resolved_only_when_enabled(self) -> None:
        record = {"dx_pair_id": "p", "DxResultCls": "Lobular Carcinoma(LC)"}
        support = _support()
        self.assertEqual(
            _record_support("Histologic_Type", record, support),
            (None, "unsupported_dx_result", "unresolved"),
        )
        self.assertEqual(
            _mapped_case_result(record, "Histologic_Type", support, True),
            ("Lobular Carcinoma(LC)", "structured_report.DxResultCls:checkpoint_unseen"),
        )
        seen = {"dx_pair_id": "p", "DxResultCls": "Normal(N)"}
        self.assertEqual(
            _mapped_case_result(seen, "Histologic_Type", support, True),
            ("Normal(N)", "structured_report.DxResultCls"),
        )
        self.assertEqual(
            _record_support("Other_Item", record, support, True),
            (None, "unsupported_dx_item", "unresolved"),
        )


if __name__ == "__main__":
    unittest.main()
