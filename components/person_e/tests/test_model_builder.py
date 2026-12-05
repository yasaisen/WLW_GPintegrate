from __future__ import annotations

from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from components.person_e.model.modelBuilder import (
    SUPPORTED_MODEL,
    _validate_attention_backend,
    modelBuilder,
)


def _fake_config() -> SimpleNamespace:
    return SimpleNamespace(
        text_config=SimpleNamespace(
            num_hidden_layers=34,
            hidden_size=2560,
            max_position_embeddings=131072,
            use_bidirectional_attention=False,
        ),
        vision_config=SimpleNamespace(num_hidden_layers=27),
        model_type="gemma3",
    )


class _FakeTokenizer:
    pad_token = None
    pad_token_id = None
    eos_token = "<eos>"
    eos_token_id = 1


class _FakeBaseModel:
    def __init__(self, config: object) -> None:
        self.config = config
        self.dtype = torch.bfloat16

    def requires_grad_(self, enabled: bool) -> _FakeBaseModel:
        return self

    def eval(self) -> _FakeBaseModel:
        return self


class _FakeWrapper:
    def __init__(self, config: object) -> None:
        self.model = _FakeBaseModel(config)

    def eval(self) -> _FakeWrapper:
        return self


class ModelBuilderPPTests(unittest.TestCase):
    def test_flash_attention_3_fails_fast_when_package_is_absent(self) -> None:
        with (
            patch("importlib.util.find_spec", return_value=None),
            self.assertRaisesRegex(RuntimeError, "flash-attn-3 package"),
        ):
            _validate_attention_backend(
                "flash_attention_3",
                pp_num_gpus=4,
            )

    def test_flash_attention_3_rejects_non_bfloat16_dtype(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "BF16 kernels"):
            _validate_attention_backend(
                "flash_attention_3",
                pp_num_gpus=4,
                torch_dtype=torch.float16,
            )

    def test_pp4_map_matches_original_clee_distribution(self) -> None:
        device_map = modelBuilder._build_manual_pp_device_map(
            config=_fake_config(),
            model_name=SUPPORTED_MODEL,
            num_gpus=4,
            project_name="CLEE",
            vision_split_index=0,
        )

        counts = [0, 0, 0, 0]
        for layer_idx in range(34):
            device = device_map[f"model.language_model.layers.{layer_idx}"]
            counts[int(device.removeprefix("cuda:"))] += 1
        self.assertEqual([0, 11, 11, 12], counts)
        self.assertEqual("cuda:0", device_map["model.vision_tower"])
        self.assertEqual("cuda:0", device_map["model.multi_modal_projector"])
        self.assertEqual("cuda:0", device_map["model.language_model.embed_tokens"])
        self.assertEqual("cuda:0", device_map["model.language_model.norm"])
        self.assertEqual("cuda:0", device_map["lm_head"])
        self.assertEqual(
            {f"cuda:{index}" for index in range(4)},
            set(device_map.values()),
        )

    def test_loader_passes_explicit_map_and_rejects_insufficient_gpus(self) -> None:
        calls: list[dict[str, object]] = []
        fake_transformers = ModuleType("transformers")
        config = _fake_config()

        class AutoConfig:
            @staticmethod
            def from_pretrained(*args: object, **kwargs: object) -> object:
                return config

        class AutoProcessor:
            @staticmethod
            def from_pretrained(*args: object, **kwargs: object) -> object:
                return SimpleNamespace(tokenizer=_FakeTokenizer())

        class Gemma3ForConditionalGeneration:
            @staticmethod
            def from_pretrained(*args: object, **kwargs: object) -> _FakeWrapper:
                calls.append(dict(kwargs))
                return _FakeWrapper(config)

        fake_transformers.AutoConfig = AutoConfig
        fake_transformers.AutoProcessor = AutoProcessor
        fake_transformers.Gemma3ForConditionalGeneration = (
            Gemma3ForConditionalGeneration
        )

        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory)
            (model_root / SUPPORTED_MODEL).mkdir()
            builder = modelBuilder(str(model_root))
            with (
                patch.dict(sys.modules, {"transformers": fake_transformers}),
                patch("torch.cuda.device_count", return_value=4),
            ):
                model, *_ = builder.create_language_model(
                    model_name=SUPPORTED_MODEL,
                    project_name="CLEE",
                    load_visual_processor=True,
                    config_dict={"pp_vision_split_index": 0},
                    pp_num_gpus=4,
                )

            self.assertEqual(1, len(calls))
            self.assertIsInstance(calls[0]["device_map"], dict)
            self.assertEqual(
                [0, 11, 11, 12],
                model._wlw_parallelism_metadata["text_layers_on_gpu"],
            )

            with (
                patch.dict(sys.modules, {"transformers": fake_transformers}),
                patch("torch.cuda.device_count", return_value=1),
                self.assertRaisesRegex(RuntimeError, "only 1 CUDA devices"),
            ):
                builder.create_language_model(
                    model_name=SUPPORTED_MODEL,
                    project_name="CLEE",
                    load_visual_processor=True,
                    config_dict={"pp_vision_split_index": 0},
                    pp_num_gpus=4,
                )


if __name__ == "__main__":
    unittest.main()
