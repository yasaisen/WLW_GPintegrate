"""Retrieve section-level literature evidence from a prepared hybrid index."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from components.person_b.retrieval_index import (
    encode_texts,
    file_sha256,
    load_archive,
    model_fingerprint,
)
from contracts.metadata import dx_items, single_case
from contracts.paths import resolve_person_reference_path, sibling_logical_path
from contracts.runtime import cli_parser, load_config, load_inputs, write_artifact


def _stable_chunk_id(case_id: str, dx_pair_id: str, section_id: str) -> str:
    canonical = json.dumps(
        [case_id, dx_pair_id, section_id],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"{case_id}-chunk-{digest}"


def _validate_retrieval_config(config: dict[str, Any]) -> dict[str, Any]:
    mode = config.get("retrieval_mode")
    if mode not in {"dense", "sparse", "hybrid"}:
        raise ValueError("retrieval_mode must be 'dense', 'sparse', or 'hybrid'")
    top_k = config.get("top_k")
    candidate_k = config.get("candidate_k")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if (
        not isinstance(candidate_k, int)
        or isinstance(candidate_k, bool)
        or candidate_k < top_k
    ):
        raise ValueError("candidate_k must be an integer greater than or equal to top_k")
    max_tokens = config.get("query_max_tokens")
    batch_size = config.get("query_batch_size")
    if not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError("query_max_tokens must be a positive integer")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("query_batch_size must be a positive integer")
    raw_weights = config.get("hybrid_weights")
    if not isinstance(raw_weights, dict):
        raise ValueError("hybrid_weights must be an object")
    weights = {
        "dense": float(raw_weights.get("dense", 0.0)),
        "sparse": float(raw_weights.get("sparse", 0.0)),
    }
    if any(not math.isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError("hybrid_weights values must be finite and non-negative")
    enabled = [mode] if mode != "hybrid" else ["dense", "sparse"]
    if sum(weights[name] for name in enabled) <= 0:
        raise ValueError("Enabled retrieval weights must have a positive sum")
    return {
        "mode": mode,
        "enabled": enabled,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "query_max_tokens": max_tokens,
        "query_batch_size": batch_size,
        "weights": weights,
    }


def _literature_sections(literature: dict[str, Any]) -> dict[str, dict[str, Any]]:
    sections: dict[str, dict[str, Any]] = {}
    for item in literature["payload"]["literature_list"]:
        for section in item["sections"]:
            section_id = section["section_id"]
            if section_id in sections:
                raise ValueError(f"A.Literature repeats section_id {section_id!r}")
            sections[section_id] = {
                "literature_id": item["literature_id"],
                "source_idx": item["source_idx"],
                "section_idx": section["section_idx"],
                "title_list": item["title_list"],
                "literature_title": item["title"],
                "section_title": section["title"],
                "source_href": item["href"],
                "text": section["text"],
            }
    return sections


def validate_knowledge_base_linkage(
    literature: dict[str, Any],
    manifest: dict[str, Any],
    documents: list[dict[str, Any]],
) -> None:
    corpus = literature["payload"]["corpus"]
    indexed_corpus = manifest.get("corpus", {})
    if indexed_corpus.get("corpus_id") != corpus["corpus_id"]:
        raise ValueError("Knowledge base corpus_id does not match A.Literature")
    if indexed_corpus.get("sha256") != corpus["sha256"]:
        raise ValueError("Knowledge base corpus SHA-256 does not match A.Literature")

    sections = _literature_sections(literature)
    compared_fields = {
        "literature_id",
        "source_idx",
        "section_idx",
        "title_list",
        "literature_title",
        "section_title",
        "source_href",
        "text",
    }
    seen: set[str] = set()
    for document in documents:
        section_id = document.get("section_id")
        if not isinstance(section_id, str) or section_id not in sections:
            raise ValueError(
                f"Knowledge base refers to unknown section_id {section_id!r}"
            )
        if section_id in seen:
            raise ValueError(f"Knowledge base repeats section_id {section_id!r}")
        seen.add(section_id)
        canonical = sections[section_id]
        for field in compared_fields:
            if document.get(field) != canonical[field]:
                raise ValueError(
                    f"Knowledge base document {section_id!r} has stale field {field!r}"
                )


def _descending_order(scores: np.ndarray) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    if not len(scores):
        return scores.astype(np.float64)
    minimum = float(np.min(scores))
    maximum = float(np.max(scores))
    if maximum <= minimum:
        return np.zeros(len(scores), dtype=np.float64)
    return (scores.astype(np.float64) - minimum) / (maximum - minimum)


def rank_documents(
    *,
    dense_scores: np.ndarray | None,
    sparse_scores: np.ndarray | None,
    mode: str,
    top_k: int,
    candidate_k: int,
    weights: dict[str, float],
) -> list[dict[str, Any]]:
    """Fuse dense/BM25 candidate lists and retain source-specific ranks."""

    if dense_scores is None and sparse_scores is None:
        raise ValueError("At least one retrieval score array is required")
    if dense_scores is not None:
        document_count = len(dense_scores)
    else:
        assert sparse_scores is not None
        document_count = len(sparse_scores)
    if dense_scores is not None and len(dense_scores) != document_count:
        raise ValueError("Dense score count is inconsistent")
    if sparse_scores is not None and len(sparse_scores) != document_count:
        raise ValueError("Sparse score count is inconsistent")
    candidate_limit = min(candidate_k, document_count)
    dense_order = _descending_order(dense_scores) if dense_scores is not None else []
    sparse_order = _descending_order(sparse_scores) if sparse_scores is not None else []
    candidates: set[int] = set()
    if mode in {"dense", "hybrid"}:
        candidates.update(dense_order[:candidate_limit])
    if mode in {"sparse", "hybrid"}:
        candidates.update(sparse_order[:candidate_limit])

    dense_ranks = {index: rank for rank, index in enumerate(dense_order, 1)}
    sparse_ranks = {index: rank for rank, index in enumerate(sparse_order, 1)}
    dense_normalized = (
        _normalize_scores(dense_scores) if dense_scores is not None else None
    )
    sparse_normalized = (
        _normalize_scores(sparse_scores) if sparse_scores is not None else None
    )
    enabled = [mode] if mode != "hybrid" else ["dense", "sparse"]
    weight_total = sum(weights[name] for name in enabled)

    ranked: list[dict[str, Any]] = []
    for index in candidates:
        relevance = 0.0
        if dense_normalized is not None and "dense" in enabled:
            relevance += weights["dense"] * float(dense_normalized[index])
        if sparse_normalized is not None and "sparse" in enabled:
            relevance += weights["sparse"] * float(sparse_normalized[index])
        relevance /= weight_total
        ranked.append(
            {
                "index": index,
                "dense_score": (
                    float(dense_scores[index]) if dense_scores is not None else None
                ),
                "dense_rank": dense_ranks.get(index),
                "sparse_score": (
                    float(sparse_scores[index]) if sparse_scores is not None else None
                ),
                "sparse_rank": sparse_ranks.get(index),
                "relevance_score": relevance,
            }
        )
    ranked.sort(
        key=lambda item: (
            -item["relevance_score"],
            item["dense_rank"] if item["dense_rank"] is not None else document_count + 1,
            item["sparse_rank"] if item["sparse_rank"] is not None else document_count + 1,
            item["index"],
        )
    )
    return ranked[:top_k]


def _query_text(dx_item: str, pair: dict[str, Any]) -> str:
    return f"{dx_item.replace('_', ' ')}: {pair['DxResultTxt']}".strip()


def main() -> None:
    args = cli_parser("乙: retrieve F literature chunks for D diagnostic pairs").parse_args()
    inputs = load_inputs(args.input, ["A.Literature", "D.DxPairs"])
    literature = inputs["A.Literature"]
    dx_pairs = inputs["D.DxPairs"]
    config = load_config(args.config)
    settings = _validate_retrieval_config(config)
    case_id = dx_pairs["case_id"]
    single_case(dx_pairs)

    archive_path = resolve_person_reference_path(
        "person_b", config["knowledge_base_path"]
    )
    model_path = resolve_person_reference_path(
        "person_b", config["embedding_model_path"]
    )
    if not archive_path.is_file():
        raise FileNotFoundError(f"Knowledge-base archive does not exist: {archive_path}")
    manifest, documents, dense_index, bm25 = load_archive(archive_path)
    validate_knowledge_base_linkage(literature, manifest, documents)
    if manifest["embedding"]["model_path"] != sibling_logical_path(model_path):
        raise ValueError("Configured embedding model path does not match the knowledge base")

    pairs = list(dx_items(dx_pairs["payload"]).items())
    queries = [_query_text(dx_item, pair) for dx_item, pair in pairs]
    query_embeddings: np.ndarray | None = None
    if queries and "dense" in settings["enabled"]:
        if not model_path.is_dir():
            raise FileNotFoundError(f"Embedding model does not exist: {model_path}")
        fingerprints = model_fingerprint(model_path)
        if fingerprints["sha256"] != manifest["embedding"]["model_sha256"]:
            raise ValueError("Embedding model SHA-256 does not match the knowledge base")
        query_embeddings, _, _ = encode_texts(
            queries,
            model_path=model_path,
            max_tokens=settings["query_max_tokens"],
            batch_size=settings["query_batch_size"],
            device=config["device"],
        )

    chunks = []
    document_count = len(documents)
    for query_index, ((dx_item, pair), query) in enumerate(zip(pairs, queries)):
        dense_scores: np.ndarray | None = None
        sparse_scores: np.ndarray | None = None
        if query_embeddings is not None:
            scores, indices = dense_index.search(
                query_embeddings[query_index : query_index + 1], document_count
            )
            dense_scores = np.empty(document_count, dtype=np.float32)
            dense_scores[indices[0]] = scores[0]
        if "sparse" in settings["enabled"]:
            sparse_scores = bm25.scores(query)
        ranked = rank_documents(
            dense_scores=dense_scores,
            sparse_scores=sparse_scores,
            mode=settings["mode"],
            top_k=settings["top_k"],
            candidate_k=settings["candidate_k"],
            weights=settings["weights"],
        )
        for retrieval_rank, result in enumerate(ranked, 1):
            document = documents[result["index"]]
            chunks.append(
                {
                    "chunk_id": _stable_chunk_id(
                        case_id, pair["dx_pair_id"], document["section_id"]
                    ),
                    "dx_pair_id": pair["dx_pair_id"],
                    "literature_id": document["literature_id"],
                    "section_id": document["section_id"],
                    "source_idx": document["source_idx"],
                    "section_idx": document["section_idx"],
                    "title_list": document["title_list"],
                    "literature_title": document["literature_title"],
                    "section_title": document["section_title"],
                    "source_href": document["source_href"],
                    "text": document["text"],
                    "indexed_token_count": document["indexed_token_count"],
                    "retrieval_rank": retrieval_rank,
                    "dense_score": (
                        round(result["dense_score"], 6)
                        if result["dense_score"] is not None
                        else None
                    ),
                    "dense_rank": result["dense_rank"],
                    "sparse_score": (
                        round(result["sparse_score"], 6)
                        if result["sparse_score"] is not None
                        else None
                    ),
                    "sparse_rank": result["sparse_rank"],
                    "relevance_score": round(result["relevance_score"], 6),
                }
            )

    artifact = {
        "contract": "F.Chunks",
        "schema_version": "2.0",
        "artifact_id": f"F-{case_id}",
        "case_id": case_id,
        "producer": config["component_version"],
        "payload": {
            "corpus_id": literature["payload"]["corpus"]["corpus_id"],
            "knowledge_base": {
                "knowledge_base_id": manifest["knowledge_base_id"],
                "archive_path": sibling_logical_path(archive_path),
                "archive_sha256": file_sha256(archive_path),
                "corpus_sha256": manifest["corpus"]["sha256"],
                "embedding_model_path": manifest["embedding"]["model_path"],
                "embedding_model_sha256": manifest["embedding"]["model_sha256"],
                "document_count": manifest["document_count"],
                "max_tokens": manifest["embedding"]["max_tokens"],
                "query_max_tokens": settings["query_max_tokens"],
                "retrieval_mode": settings["mode"],
                "top_k": settings["top_k"],
                "candidate_k": settings["candidate_k"],
                "hybrid_weights": settings["weights"],
            },
            "chunks": chunks,
        },
    }
    write_artifact(artifact, args.output, "F.Chunks")


if __name__ == "__main__":
    main()
