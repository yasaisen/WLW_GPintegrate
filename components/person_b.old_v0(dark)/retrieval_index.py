"""Versioned, local-only dense/BM25 index support for Person B.

The archive deliberately uses NumPy arrays plus JSON rather than pickle.  This
keeps the preparation/runtime boundary inspectable and prevents loading
arbitrary Python objects from an external reference asset.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable

import numpy as np


INDEX_FORMAT = "person-b-hybrid-retrieval"
INDEX_VERSION = "1.0"
_TOKEN_PATTERN = re.compile(r"\b\w+\b", flags=re.UNICODE)


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_fingerprint(model_path: str | Path) -> dict[str, Any]:
    """Fingerprint the local model files that define embeddings."""

    root = Path(model_path)
    required = [
        "config.json",
        "config_sentence_transformers.json",
        "modules.json",
        "1_Pooling/config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ]
    files: dict[str, dict[str, Any]] = {}
    for relative in required:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Embedding model file does not exist: {path}")
        files[relative] = {
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
    return {"files": files, "sha256": canonical_sha256(files)}


class BM25Index:
    """Small serializable BM25 implementation matching the legacy tokenizer."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("BM25 k1 must be greater than zero")
        if not 0 <= b <= 1:
            raise ValueError("BM25 b must be between zero and one")
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_freqs: list[Counter[str]] = []
        self.idf: dict[str, float] = {}
        self.doc_len: list[int] = []
        self.avgdl = 0.0

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return _TOKEN_PATTERN.findall(text.casefold())

    def fit(self, corpus: Iterable[str]) -> None:
        documents = list(corpus)
        if not documents:
            raise ValueError("BM25 corpus must contain at least one document")
        self.doc_freqs = [Counter(self.tokenize(document)) for document in documents]
        self.doc_len = [sum(frequencies.values()) for frequencies in self.doc_freqs]
        self.avgdl = sum(self.doc_len) / len(self.doc_len)
        terms = set().union(*(frequencies.keys() for frequencies in self.doc_freqs))
        document_count = len(documents)
        self.idf = {}
        for term in terms:
            containing_docs = sum(term in frequencies for frequencies in self.doc_freqs)
            self.idf[term] = math.log(
                (document_count - containing_docs + 0.5) / (containing_docs + 0.5)
                + 1.0
            )

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.doc_freqs), dtype=np.float64)
        if not self.doc_freqs or self.avgdl <= 0:
            return scores
        for index, frequencies in enumerate(self.doc_freqs):
            document_length = self.doc_len[index]
            for token in self.tokenize(query):
                term_frequency = frequencies.get(token, 0)
                if not term_frequency:
                    continue
                numerator = term_frequency * (self.k1 + 1.0)
                denominator = term_frequency + self.k1 * (
                    1.0 - self.b + self.b * (document_length / self.avgdl)
                )
                scores[index] += self.idf.get(token, 0.0) * (
                    numerator / denominator
                )
        return scores

    def to_dict(self) -> dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "doc_freqs": [dict(frequencies) for frequencies in self.doc_freqs],
            "idf": self.idf,
            "doc_len": self.doc_len,
            "avgdl": self.avgdl,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "BM25Index":
        index = cls(k1=value["k1"], b=value["b"])
        index.doc_freqs = [Counter(item) for item in value["doc_freqs"]]
        index.idf = {str(key): float(score) for key, score in value["idf"].items()}
        index.doc_len = [int(length) for length in value["doc_len"]]
        index.avgdl = float(value["avgdl"])
        if len(index.doc_freqs) != len(index.doc_len):
            raise ValueError("BM25 archive has inconsistent document counts")
        return index


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Configured device {requested!r} is unavailable")
    if requested != "cpu" and not requested.startswith("cuda"):
        raise ValueError("device must be 'auto', 'cpu', 'cuda', or 'cuda:<index>'")
    return requested


def encode_texts(
    texts: list[str],
    *,
    model_path: str | Path,
    max_tokens: int,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, list[int], str]:
    """Encode text through the checkpoint's SentenceTransformer pipeline."""

    if not texts:
        raise ValueError("Cannot encode an empty document collection")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    from sentence_transformers import SentenceTransformer

    selected_device = resolve_device(device)
    model = SentenceTransformer(
        str(model_path), device=selected_device, local_files_only=True
    )
    model.max_seq_length = max_tokens
    encoded_tokens = model.tokenizer(
        texts,
        padding=False,
        truncation=True,
        max_length=max_tokens,
    )["input_ids"]
    token_lengths = [len(tokens) for tokens in encoded_tokens]
    matrix = np.ascontiguousarray(
        model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ),
        dtype=np.float32,
    )
    return matrix, token_lengths, selected_device


def write_archive(
    path: str | Path,
    *,
    manifest: dict[str, Any],
    documents: list[dict[str, Any]],
    embeddings: np.ndarray,
    bm25: BM25Index,
) -> None:
    """Atomically replace one complete knowledge-base archive."""

    import faiss

    target = Path(path)
    if target.suffix != ".npz":
        raise ValueError("Knowledge-base archive must use the .npz extension")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b", suffix=".npz", dir=target.parent, delete=False
        ) as temporary:
            temporary_name = temporary.name
            dense_index = faiss.IndexFlatIP(int(embeddings.shape[1]))
            dense_index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
            np.savez_compressed(
                temporary,
                manifest_json=np.asarray(
                    json.dumps(manifest, ensure_ascii=False, sort_keys=True)
                ),
                documents_json=np.asarray(
                    json.dumps(documents, ensure_ascii=False, sort_keys=True)
                ),
                bm25_json=np.asarray(
                    json.dumps(bm25.to_dict(), ensure_ascii=False, sort_keys=True)
                ),
                dense_index=faiss.serialize_index(dense_index),
            )
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, target)
    except Exception:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
        raise


def _scalar_json(archive: Any, key: str) -> Any:
    value = archive[key]
    if value.shape != ():
        raise ValueError(f"Knowledge-base {key} must be a scalar JSON value")
    return json.loads(str(value.item()))


def load_archive(
    path: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], Any, BM25Index]:
    import faiss

    source = Path(path)
    try:
        with np.load(source, allow_pickle=False) as archive:
            required = {
                "manifest_json",
                "documents_json",
                "bm25_json",
                "dense_index",
            }
            missing = required - set(archive.files)
            if missing:
                raise ValueError(
                    f"Knowledge-base archive is missing {sorted(missing)!r}"
                )
            manifest = _scalar_json(archive, "manifest_json")
            documents = _scalar_json(archive, "documents_json")
            bm25 = BM25Index.from_dict(_scalar_json(archive, "bm25_json"))
            dense_index = faiss.deserialize_index(
                np.ascontiguousarray(archive["dense_index"], dtype=np.uint8)
            )
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot load knowledge-base archive {source}: {exc}") from exc

    if manifest.get("format") != INDEX_FORMAT or manifest.get("version") != INDEX_VERSION:
        raise ValueError("Unsupported knowledge-base format or version")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Knowledge-base documents must be a non-empty array")
    if dense_index.ntotal != len(documents):
        raise ValueError("Knowledge-base dense index has an inconsistent shape")
    if len(bm25.doc_freqs) != len(documents):
        raise ValueError("Knowledge-base BM25 index has an inconsistent shape")
    if manifest.get("document_count") != len(documents):
        raise ValueError("Knowledge-base manifest document_count is inconsistent")
    indices = [document.get("index") for document in documents]
    if indices != list(range(len(documents))):
        raise ValueError("Knowledge-base document indices must be contiguous and ordered")
    if dense_index.d != manifest.get("embedding_dimension"):
        raise ValueError("Knowledge-base embedding dimension is inconsistent")
    return manifest, documents, dense_index, bm25


def software_versions() -> dict[str, str]:
    import faiss
    import sentence_transformers
    import torch
    import transformers

    return {
        "faiss": str(faiss.__version__),
        "numpy": str(np.__version__),
        "sentence_transformers": str(sentence_transformers.__version__),
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
    }
