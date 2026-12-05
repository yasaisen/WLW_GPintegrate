"""Inference-only loader for the VLM used by the CLEE checkpoint.

The original project-wide builder also constructs pathology encoders, model
adapters, and several unrelated language models. Person E only
needs the MedGemma 1.5 base model and its processor, so this module keeps that
small, explicit surface.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
from pathlib import Path
from typing import Any

import torch


SUPPORTED_MODEL = "medgemma-1.5-4b-it"
SUPPORTED_ATTENTION = {"sdpa", "flash_attention_3"}


def log_print(message: Any) -> None:
    print(message, flush=True)


def move_to_device(value: Any, device: torch.device | str) -> Any:
    """Move tensors recursively without importing the old project utilities."""

    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    return value


def _validate_attention_backend(
    attention: str,
    *,
    pp_num_gpus: int | None,
    torch_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    if attention not in SUPPORTED_ATTENTION:
        raise ValueError(
            f"Unsupported attention implementation {attention!r}; "
            f"expected one of {sorted(SUPPORTED_ATTENTION)}"
        )
    metadata: dict[str, Any] = {
        "implementation": attention,
        "package": None,
        "package_version": None,
    }
    if attention != "flash_attention_3":
        return metadata

    if torch_dtype != torch.bfloat16:
        raise RuntimeError(
            "The Person E flash_attention_3 image contains inference-only "
            "BF16 kernels; configure backend.model.dtype='bfloat16'"
        )

    if importlib.util.find_spec("flash_attn_interface") is None:
        raise RuntimeError(
            "flash_attention_3 requires the flash-attn-3 package inside "
            "the Person E image"
        )
    try:
        package_version = importlib.metadata.version("flash-attn-3")
        import flash_attn_interface  # noqa: F401
    except (importlib.metadata.PackageNotFoundError, ImportError) as exc:
        raise RuntimeError(
            "flash_attention_3 is configured but flash-attn-3 cannot be loaded"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("flash_attention_3 requires visible CUDA devices")
    requested = pp_num_gpus or torch.cuda.device_count()
    non_hopper = [
        index
        for index in range(requested)
        if torch.cuda.get_device_capability(index)[0] != 9
    ]
    if non_hopper:
        raise RuntimeError(
            "flash_attention_3 production inference requires Hopper GPUs; "
            f"non-Hopper CUDA indices: {non_hopper}"
        )
    metadata.update(
        {
            "package": "flash-attn-3",
            "package_version": package_version,
        }
    )
    return metadata


class modelBuilder:
    """Build the frozen MedGemma backbone needed for CLEE forward passes."""

    def __init__(self, weight_path: str) -> None:
        self.weight_path = Path(weight_path).expanduser().resolve()

    @staticmethod
    def _build_manual_pp_device_map(
        config: object,
        model_name: str,
        num_gpus: int,
        project_name: str | None = None,
        vision_split_index: int | None = None,
    ) -> dict[str, str]:
        """Build the original CLEE MedGemma pipeline-parallel device map.

        GPU 0 owns the vision tower, multimodal projector, token embeddings,
        final norm, and tied language-model head.  Text transformer layers are
        balanced over GPUs 1..N-1, with remainder layers placed on the later
        GPUs.  Thus the 34-layer PP4 checkpoint uses ``[0, 11, 11, 12]``.
        """

        if model_name != SUPPORTED_MODEL or project_name != "CLEE":
            raise ValueError(
                "Manual PP supports only CLEE with "
                f"{SUPPORTED_MODEL!r}; got {project_name!r}/{model_name!r}"
            )
        if isinstance(num_gpus, bool) or not isinstance(num_gpus, int):
            raise TypeError("pp_num_gpus must be an integer")
        if num_gpus < 2:
            raise ValueError("Pipeline parallelism requires pp_num_gpus >= 2")
        if num_gpus > 8:
            raise ValueError("The CLEE PP policy supports at most 8 GPUs")

        text_config = getattr(config, "text_config", None)
        num_text_layers = getattr(text_config, "num_hidden_layers", None)
        if (
            isinstance(num_text_layers, bool)
            or not isinstance(num_text_layers, int)
            or num_text_layers < 1
        ):
            raise ValueError("Cannot determine a positive text layer count")

        if vision_split_index is not None:
            vision_config = getattr(config, "vision_config", None)
            num_vision_layers = getattr(vision_config, "num_hidden_layers", None)
            if (
                isinstance(vision_split_index, bool)
                or not isinstance(vision_split_index, int)
            ):
                raise TypeError("pp_vision_split_index must be an integer or null")
            if (
                isinstance(num_vision_layers, bool)
                or not isinstance(num_vision_layers, int)
                or not 0 <= vision_split_index <= num_vision_layers
            ):
                raise ValueError(
                    "pp_vision_split_index is outside the vision-layer range: "
                    f"{vision_split_index!r}"
                )

        text_gpu_indices = list(range(1, num_gpus))
        if num_text_layers < len(text_gpu_indices):
            raise ValueError(
                f"Cannot distribute {num_text_layers} text layers over "
                f"{len(text_gpu_indices)} PP text stages"
            )

        device_map = {
            "model.vision_tower": "cuda:0",
            "model.multi_modal_projector": "cuda:0",
            "model.language_model.embed_tokens": "cuda:0",
            "model.language_model.norm": "cuda:0",
            "lm_head": "cuda:0",
        }
        base_layers, remainder = divmod(num_text_layers, len(text_gpu_indices))
        layers_on_gpu = [0 for _ in range(num_gpus)]
        layer_idx = 0
        for offset, gpu_idx in enumerate(text_gpu_indices):
            gets_remainder = (
                remainder > 0
                and offset >= len(text_gpu_indices) - remainder
            )
            count = base_layers + int(gets_remainder)
            layers_on_gpu[gpu_idx] = count
            for _ in range(count):
                device_map[f"model.language_model.layers.{layer_idx}"] = (
                    f"cuda:{gpu_idx}"
                )
                layer_idx += 1

        if layer_idx != num_text_layers:
            raise RuntimeError(
                f"PP device map assigned {layer_idx}/{num_text_layers} text layers"
            )
        used_devices = {device for device in device_map.values()}
        expected_devices = {f"cuda:{index}" for index in range(num_gpus)}
        if used_devices != expected_devices:
            raise RuntimeError(
                "PP device map does not use exactly the requested CUDA devices: "
                f"used={sorted(used_devices)}, expected={sorted(expected_devices)}"
            )

        log_print(
            "[PP] Manual CLEE device_map built: "
            f"text_layers={num_text_layers}, layers_on_gpu={layers_on_gpu}, "
            f"vision_split_index={vision_split_index}"
        )
        log_print(f"[PP] device_map = {device_map}")
        return device_map

    def create_language_model(
        self,
        model_name: str,
        project_name: str | None = None,
        freeze_weight: bool = True,
        load_visual_processor: bool = False,
        torch_dtype: torch.dtype = torch.bfloat16,
        config_dict: dict[str, Any] | None = None,
        pp_num_gpus: int | None = None,
    ) -> tuple[Any, Any, Any, int, int, list[dict[str, Any]]]:
        if model_name != SUPPORTED_MODEL:
            raise ValueError(
                f"Person E supports only {SUPPORTED_MODEL!r}; got {model_name!r}"
            )
        if project_name != "CLEE":
            raise ValueError("The inference-only builder requires project_name='CLEE'")
        if not load_visual_processor:
            raise ValueError("CLEE image inference requires the visual processor")

        model_path = self.weight_path / model_name
        if not model_path.is_dir():
            raise FileNotFoundError(f"MedGemma model directory does not exist: {model_path}")

        from transformers import (
            AutoConfig,
            AutoProcessor,
            Gemma3ForConditionalGeneration,
        )

        options = dict(config_dict or {})
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        bidirectional = options.get("use_bidirectional_attention")
        if bidirectional is not None:
            config.text_config.use_bidirectional_attention = bidirectional

        attention = str(options.get("attn_implementation") or "sdpa")
        if (
            attention == "flash_attention_3"
            and getattr(config.text_config, "attn_logit_softcapping", None)
            is not None
        ):
            raise RuntimeError(
                "The Person E flash_attention_3 image does not contain "
                "softcap kernels, but the model config enables attention softcap"
            )
        device_map: str | dict[str, Any] | None = "auto"
        if pp_num_gpus is not None:
            if isinstance(pp_num_gpus, bool) or not isinstance(pp_num_gpus, int):
                raise TypeError("pp_num_gpus must be an integer or null")
            if pp_num_gpus < 1:
                raise ValueError("pp_num_gpus must be positive when supplied")
            visible_gpus = torch.cuda.device_count()
            log_print(
                f"[PP] requested_gpus={pp_num_gpus}, visible_gpus={visible_gpus}"
            )
            if pp_num_gpus > visible_gpus:
                raise RuntimeError(
                    f"pp_num_gpus={pp_num_gpus} but only "
                    f"{visible_gpus} CUDA devices are visible"
                )
            if pp_num_gpus > 1:
                device_map = self._build_manual_pp_device_map(
                    config=config,
                    model_name=model_name,
                    num_gpus=pp_num_gpus,
                    project_name=project_name,
                    vision_split_index=options.get("pp_vision_split_index"),
                )
            else:
                log_print("[PP] Explicit single-GPU mode uses device_map='auto'")
        attention_metadata = _validate_attention_backend(
            attention,
            pp_num_gpus=pp_num_gpus,
            torch_dtype=torch_dtype,
        )
        log_print(f"[Attention] {attention_metadata}")

        processor = AutoProcessor.from_pretrained(model_path)
        tokenizer = processor.tokenizer
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        wrapper = Gemma3ForConditionalGeneration.from_pretrained(
            model_path,
            config=config,
            dtype=torch_dtype,
            device_map=device_map,
            attn_implementation=attention,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).eval()
        model = wrapper.model
        text_layer_counts: list[int] | None = None
        if isinstance(device_map, dict) and pp_num_gpus is not None:
            text_layer_counts = [0 for _ in range(pp_num_gpus)]
            for module_name, device in device_map.items():
                if not module_name.startswith("model.language_model.layers."):
                    continue
                gpu_index = int(str(device).removeprefix("cuda:"))
                text_layer_counts[gpu_index] += 1
        model._wlw_parallelism_metadata = {
            "mode": (
                "pipeline_parallel"
                if pp_num_gpus is not None and pp_num_gpus > 1
                else "single_gpu"
            ),
            "requested_num_gpus": pp_num_gpus,
            "visible_num_gpus": torch.cuda.device_count(),
            "text_layers_on_gpu": text_layer_counts,
            "vision_device": (
                device_map.get("model.vision_tower")
                if isinstance(device_map, dict)
                else None
            ),
        }
        model._wlw_attention_metadata = attention_metadata
        # The CLEE path consumes the base model only.  Discarding the wrapper
        # releases lm_head while preserving the vision and text backbones.
        del wrapper
        if freeze_weight:
            model.requires_grad_(False)
        model.eval()

        text_config = model.config.text_config
        chat_template = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": None},
                    {"type": "text", "text": None},
                ],
            }
        ]
        return (
            model,
            processor,
            getattr(model, "generate", None),
            int(text_config.hidden_size),
            int(text_config.max_position_embeddings),
            chat_template,
        )
