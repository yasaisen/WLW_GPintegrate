"""Dynamic DxResult anchor embeddings for CLEE results absent from the catalog.

Ported from the development-time CLEE extractor
(``CLEE/pipeline/dxItemEmbeddingExtractor.py``: ``extract_inference_embeddings``
and its helpers).  When a requested ``(DxItem, DxResult)`` pair has no anchor
in the frozen reference catalog, a statement is synthesised from the fixed
templates of the pretrain catalog, encoded with the frozen MedGemma text model,
and published as an ``inference`` entry.

Unlike the development code, entries are never written into the reference
catalog (which is hash-verified in ``external-assets.yaml``).  They go to a
separate, writable overlay catalog with the same manifest schema; the loader
merges both and rejects a pair present in both layers.

Embedding designs (identical to the development extractor):

* ``eosToken``    -- last-layer hidden state (``last_hidden_state`` of the
  MedGemma base model, after its final norm) at the last non-padding token of
  the plain statement; the Gemma tokenizer prepends BOS and appends no EOS
  token, so this is the final word-piece of the statement; no L2 normalisation.
* ``meanPooling`` -- mean of the same hidden states over non-padding tokens.
* ``PTeos``       -- ``eosToken`` of the statement wrapped in the chat template
  "Please repeat the following text with confidence: '<statement>'".
* ``labelMean``   -- ``meanPooling`` of the bare result label.
* ``anchorDelta`` -- ``meanPooling`` of the statement minus that of the DxItem
  name.
* ``classCentered`` -- ``meanPooling`` minus the fixed per-(DxItem, template)
  centroid of the pretrain entries, so new results share the pretrain origin.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
import copy
import fcntl
import gc
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, TypeVar
import uuid

import torch

from components.person_e.embedding_catalog import (
    EMBEDDING_CATALOG_SCHEMA_VERSION,
    EMBEDDING_MANIFEST_FILENAME,
    embedding_filename,
    load_catalog_entries,
)

DYNAMIC_EMBEDDING_VERSION = "clee_dynamic_dxresult_embedding_v1"
BASELINE_DESIGNS = ("eosToken", "meanPooling", "PTeos")
EXPERIMENTAL_DESIGNS = ("labelMean", "anchorDelta", "classCentered")
ALL_DESIGNS = BASELINE_DESIGNS + EXPERIMENTAL_DESIGNS
SUPPORTED_PROMPT_TYPES = ("is", "of")
REPEAT_PROMPT = "Please repeat the following text with confidence: '{sentence}'"

T = TypeVar("T")
# texts -> {text: {"eosToken": tensor, "meanPooling": tensor}}
TextEmbedder = Callable[[list[str]], dict[str, dict[str, torch.Tensor]]]
# sentence -> chat-template-rendered prompt
PromptRenderer = Callable[[str], str]


def _unique_in_order(values: Iterable[T]) -> list[T]:
    return list(dict.fromkeys(values))


def canonical_label(label: str) -> str:
    """Remove a trailing abbreviation such as ``(N)`` from a DxResult."""

    return re.sub(r"\s*\([^()]+\)\s*$", "", label).strip()


def dx_item_text(DxItem: str) -> str:
    return " ".join(DxItem.replace("_", " ").split())


def dx_item_anchor(DxItem: str) -> str:
    return dx_item_text(DxItem).lower()


def inference_sentence(DxItem: str, DxResult: str, prompt_type: str) -> str:
    """Deterministic statement for a dynamic DxResult (pretrain templates)."""

    item = dx_item_text(DxItem)
    result = canonical_label(DxResult)
    if prompt_type == "is":
        return f"{item.lower()} is {result.lower()}"
    if prompt_type == "of":
        return f"{result} of {item.title()}"
    raise ValueError(
        f"Cannot synthesize unsupported prompt type {prompt_type!r} for "
        f"{DxItem}/{DxResult}"
    )


def pretrain_prompt_types(
    entries: Sequence[Mapping[str, Any]], DxItem: str
) -> list[str]:
    prompt_types = _unique_in_order(
        prompt_type
        for entry in entries
        if entry["type"] == "pretrain" and entry["dx_item"] == DxItem
        for prompt_type in entry["content"]
    )
    if not prompt_types:
        raise ValueError(
            f"No pretrain prompt template is available for DxItem {DxItem!r}"
        )
    unsupported = set(prompt_types) - set(SUPPORTED_PROMPT_TYPES)
    if unsupported:
        raise ValueError(
            f"Cannot synthesize prompt types for {DxItem}: {sorted(unsupported)}"
        )
    return prompt_types


def pretrain_centroids(
    entries: Sequence[Mapping[str, Any]], model_name: str
) -> dict[tuple[str, str], torch.Tensor]:
    """Mean ``meanPooling`` vector per (DxItem, template) over pretrain entries."""

    vectors: dict[tuple[str, str], list[torch.Tensor]] = {}
    for entry in entries:
        if entry["type"] != "pretrain":
            continue
        for prompt_type, prompt_payload in entry["content"].items():
            model_payload = prompt_payload.get("embedding", {}).get(model_name, {})
            vector = model_payload.get("meanPooling")
            if torch.is_tensor(vector):
                vectors.setdefault((entry["dx_item"], prompt_type), []).append(
                    vector.detach().float().cpu()
                )
    return {key: torch.stack(group).mean(dim=0) for key, group in vectors.items()}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

_OPTION_KEYS = {"enabled", "overlay_dir", "batch_size", "max_length"}


def dynamic_embedding_options(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Parse ``backend.model.dynamic_DxResult_embeddings``; ``None`` if disabled.

    Only the native backend can generate anchors.  ``overlay_dir`` is resolved
    under the run root, because the reference tree is read-only.
    """

    backend = config.get("backend")
    if not isinstance(backend, Mapping) or backend.get("mode") != "native":
        return None
    model = backend.get("model")
    raw = model.get("dynamic_DxResult_embeddings") if isinstance(model, Mapping) else None
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("backend.model.dynamic_DxResult_embeddings must be an object")
    unknown = set(raw) - _OPTION_KEYS
    if unknown:
        raise ValueError(
            f"Unknown dynamic_DxResult_embeddings keys: {sorted(unknown)}"
        )
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("dynamic_DxResult_embeddings.enabled must be a boolean")
    if not enabled:
        return None
    overlay = raw.get("overlay_dir")
    if not isinstance(overlay, str) or not overlay:
        raise ValueError(
            "dynamic_DxResult_embeddings.overlay_dir is required when enabled"
        )
    from contracts.paths import resolve_run_path

    options = {
        "overlay_dir": resolve_run_path(overlay),
        "batch_size": raw.get("batch_size", 1),
        "max_length": raw.get("max_length", 512),
    }
    for key in ("batch_size", "max_length"):
        value = options[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"dynamic_DxResult_embeddings.{key} must be a positive integer")
    return options


# --------------------------------------------------------------------------- #
# Text model
# --------------------------------------------------------------------------- #


def _model_input_device(model: torch.nn.Module) -> torch.device:
    try:
        device = model.get_input_embeddings().weight.device
        if device.type != "meta":
            return device
    except (AttributeError, NotImplementedError):
        pass
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    raise RuntimeError("Could not determine the model input device")


def _last_hidden_state(outputs: Any) -> torch.Tensor:
    hidden = getattr(outputs, "last_hidden_state", None)
    if hidden is None:
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states:
            hidden = hidden_states[-1]
    if hidden is None and isinstance(outputs, (tuple, list)) and outputs:
        hidden = outputs[0]
    if hidden is None or hidden.ndim != 3:
        raise RuntimeError("Model output does not contain a 3D last hidden state")
    return hidden


@torch.inference_mode()
def embed_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    batch_size: int = 1,
    max_length: int = 512,
) -> dict[str, dict[str, torch.Tensor]]:
    """Return last-token and mean-pooled last hidden states per text."""

    result: dict[str, dict[str, torch.Tensor]] = {}
    input_device = _model_input_device(model)
    texts = list(texts)
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(input_device) for key, value in encoded.items()}
        outputs = model(**encoded, use_cache=False, return_dict=True)
        hidden = _last_hidden_state(outputs)
        mask = encoded["attention_mask"]
        positions = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0)
        last_indices = (positions * mask).max(dim=1).values
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        eos_vectors = hidden[rows, last_indices]
        float_mask = mask.unsqueeze(-1).to(hidden.dtype)
        mean_vectors = (hidden * float_mask).sum(dim=1) / float_mask.sum(
            dim=1
        ).clamp_min(1)
        for text, eos_vector, mean_vector in zip(batch, eos_vectors, mean_vectors):
            result[text] = {
                "eosToken": eos_vector.detach().float().cpu(),
                "meanPooling": mean_vector.detach().float().cpu(),
            }
        del encoded, outputs, hidden, mask, eos_vectors, mean_vectors
    return result


def render_repeat_prompt(tokenizer: Any, sentence: str) -> str:
    messages = [{"role": "user", "content": REPEAT_PROMPT.format(sentence=sentence)}]
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking")
        return tokenizer.apply_chat_template(messages, **kwargs)


@contextmanager
def load_text_model(
    model_path: Path,
    *,
    device: str,
    dtype: torch.dtype,
    batch_size: int = 1,
    max_length: int = 512,
):
    """Yield ``(embedder, renderer)`` backed by the frozen MedGemma model."""

    from transformers import AutoModel, AutoTokenizer

    if not (Path(model_path) / "config.json").is_file():
        raise FileNotFoundError(f"MedGemma config.json not found: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    load_kwargs: dict[str, Any] = {"local_files_only": True, "dtype": dtype}
    if device.startswith("cuda"):
        load_kwargs["device_map"] = "auto"
    model = AutoModel.from_pretrained(model_path, **load_kwargs)
    if not device.startswith("cuda"):
        model.to(device)
    model.eval()
    try:
        yield (
            lambda texts: embed_texts(
                model, tokenizer, texts, batch_size=batch_size, max_length=max_length
            ),
            lambda sentence: render_repeat_prompt(tokenizer, sentence),
        )
    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Overlay catalog
# --------------------------------------------------------------------------- #


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


@contextmanager
def _catalog_write_lock(directory: Path):
    """Serialize overlay updates made by concurrent case processes."""

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".embedding_catalog.lock").open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _overlay_manifest(directory: Path) -> dict[str, Any]:
    path = directory / EMBEDDING_MANIFEST_FILENAME
    if not path.is_file():
        return {
            "schema_version": EMBEDDING_CATALOG_SCHEMA_VERSION,
            "dx_item_order": [],
            "dx_result_order": {},
            "entries": [],
        }
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != EMBEDDING_CATALOG_SCHEMA_VERSION:
        raise ValueError(f"Unsupported overlay manifest schema: {path}")
    return manifest


def _publish_inference_pair(
    directory: Path, DxItem: str, DxResult: str, content: Mapping[str, Any]
) -> Path:
    with _catalog_write_lock(directory):
        manifest = _overlay_manifest(directory)
        existing = [
            entry
            for entry in manifest["entries"]
            if entry["dx_item"] == DxItem and entry["dx_result"] == DxResult
        ]
        filename = embedding_filename("inference", DxItem, DxResult)
        path = directory / filename
        if existing:
            # Another process published the pair first; keep its file.
            return path
        _atomic_torch_save({"type": "inference", "content": copy.deepcopy(dict(content))}, path)
        if DxItem not in manifest["dx_item_order"]:
            manifest["dx_item_order"].append(DxItem)
            manifest["dx_result_order"][DxItem] = []
        manifest["dx_result_order"][DxItem].append(DxResult)
        manifest["entries"].append(
            {
                "type": "inference",
                "dx_item": DxItem,
                "dx_result": DxResult,
                "filename": filename,
            }
        )
        _atomic_json_save(manifest, directory / EMBEDDING_MANIFEST_FILENAME)
    return path


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def build_inference_contents(
    *,
    pairs: Sequence[tuple[str, str]],
    base_entries: Sequence[Mapping[str, Any]],
    model_name: str,
    embedder: TextEmbedder,
    renderer: PromptRenderer,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Compute the six embedding designs for each requested pair."""

    centroids = pretrain_centroids(base_entries, model_name)
    contents: dict[tuple[str, str], dict[str, Any]] = {}
    records: list[tuple[str, str, str, str]] = []
    for DxItem, DxResult in _unique_in_order(pairs):
        content: dict[str, Any] = {}
        for prompt_type in pretrain_prompt_types(base_entries, DxItem):
            if (DxItem, prompt_type) not in centroids:
                raise ValueError(
                    f"Missing fixed pretrain centroid for model {model_name!r}: "
                    f"{(DxItem, prompt_type)}"
                )
            sentence = inference_sentence(DxItem, DxResult, prompt_type)
            content[prompt_type] = {"sentence": sentence, "embedding": {}}
            records.append((DxItem, DxResult, prompt_type, sentence))
        contents[(DxItem, DxResult)] = content
    if not records:
        return contents

    sentences = _unique_in_order(record[3] for record in records)
    labels = _unique_in_order(canonical_label(record[1]) for record in records)
    anchors = _unique_in_order(dx_item_anchor(record[0]) for record in records)
    plain = embedder(_unique_in_order(sentences + labels + anchors))
    rendered = {sentence: renderer(sentence) for sentence in sentences}
    prompted = embedder(_unique_in_order(rendered.values()))

    for DxItem, DxResult, prompt_type, sentence in records:
        raw = plain[sentence]
        mean = torch.as_tensor(raw["meanPooling"], dtype=torch.float32).cpu()
        contents[(DxItem, DxResult)][prompt_type]["embedding"][model_name] = {
            "eosToken": raw["eosToken"].clone(),
            "meanPooling": raw["meanPooling"].clone(),
            "PTeos": prompted[rendered[sentence]]["eosToken"].clone(),
            "labelMean": plain[canonical_label(DxResult)]["meanPooling"].clone(),
            "anchorDelta": (
                raw["meanPooling"] - plain[dx_item_anchor(DxItem)]["meanPooling"]
            ).float(),
            "classCentered": (mean - centroids[(DxItem, prompt_type)]).float(),
        }
    return contents


def generate_missing_embeddings(
    *,
    pairs: Sequence[tuple[str, str]],
    base_dir: Path,
    overlay_dir: Path,
    model_name: str,
    model_path: Path,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 1,
    max_length: int = 512,
    text_model_factory: Callable[..., Any] | None = None,
) -> list[Path]:
    """Create ``inference`` entries in ``overlay_dir`` for the given pairs.

    ``base_dir`` is only read (for templates and fixed centroids).  The caller
    passes only pairs absent from both layers.
    """

    if not pairs:
        return []
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("Dynamic DxResult embedding extraction requires model_name")
    if batch_size < 1 or max_length < 1:
        raise ValueError("batch_size and max_length must be positive")
    base_entries = load_catalog_entries(Path(base_dir))
    factory = text_model_factory or load_text_model
    with factory(
        Path(model_path),
        device=device,
        dtype=dtype,
        batch_size=batch_size,
        max_length=max_length,
    ) as (embedder, renderer):
        contents = build_inference_contents(
            pairs=pairs,
            base_entries=base_entries,
            model_name=model_name,
            embedder=embedder,
            renderer=renderer,
        )
    return [
        _publish_inference_pair(Path(overlay_dir), DxItem, DxResult, content)
        for (DxItem, DxResult), content in contents.items()
    ]
