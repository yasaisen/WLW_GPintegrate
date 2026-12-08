"""Build the canonical A.Literature artifact and Person B retrieval index."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from components.person_b.retrieval_index import (
    BM25Index,
    INDEX_FORMAT,
    INDEX_VERSION,
    canonical_sha256,
    encode_texts,
    model_fingerprint,
    software_versions,
    write_archive,
)
from contracts.paths import resolve_person_reference_path, sibling_logical_path
from contracts.runtime import load_config, validate_artifact, write_artifact


def _stable_id(prefix: str, *parts: Any) -> str:
    canonical = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


def _validate_source_entry(entry: Any, source_idx: int) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError(f"Source entry {source_idx} must be an object")
    required = {"level", "title_list", "title", "href", "sections"}
    missing = required - set(entry)
    if missing:
        raise ValueError(f"Source entry {source_idx} is missing {sorted(missing)!r}")
    level = entry["level"]
    title_list = entry["title_list"]
    if level not in {1, 2, 3}:
        raise ValueError(f"Source entry {source_idx} has unsupported level {level!r}")
    if not isinstance(title_list, list) or len(title_list) != 4:
        raise ValueError(f"Source entry {source_idx} title_list must contain four slots")
    if any(value is not None and not isinstance(value, str) for value in title_list):
        raise ValueError(f"Source entry {source_idx} title_list values must be strings or null")
    if not isinstance(entry["title"], str) or not entry["title"]:
        raise ValueError(f"Source entry {source_idx} has no title")
    if entry["href"] is not None and not isinstance(entry["href"], str):
        raise ValueError(f"Source entry {source_idx} href must be a string or null")
    if not isinstance(entry["sections"], list):
        raise ValueError(f"Source entry {source_idx} sections must be an array")
    return entry


def build_literature_artifact(
    source_path: str | Path, config: dict[str, Any]
) -> dict[str, Any]:
    """Preserve the complete source hierarchy as A.Literature."""

    path = Path(source_path).resolve()
    raw = path.read_bytes()
    source = json.loads(raw.decode("utf-8"))
    if not isinstance(source, list) or not source:
        raise ValueError("cleanSections source must be a non-empty top-level array")

    literature_list = []
    corpus_titles: set[str] = set()
    used_literature_ids: set[str] = set()
    used_section_ids: set[str] = set()
    for source_idx, raw_entry in enumerate(source):
        entry = _validate_source_entry(raw_entry, source_idx)
        if entry["title_list"][0]:
            corpus_titles.add(entry["title_list"][0])
        literature_id = _stable_id(
            "lit", entry["level"], entry["title_list"], entry["title"], entry["href"]
        )
        if literature_id in used_literature_ids:
            raise ValueError(f"Duplicate literature identity at source index {source_idx}")
        used_literature_ids.add(literature_id)

        section_title_counts: dict[str, int] = {}
        sections = []
        for section_idx, section in enumerate(entry["sections"]):
            if not isinstance(section, dict) or set(section) != {"title", "text"}:
                raise ValueError(
                    f"Source entry {source_idx} section {section_idx} must contain title/text"
                )
            if not isinstance(section["title"], str) or not section["title"]:
                raise ValueError(
                    f"Source entry {source_idx} section {section_idx} has no title"
                )
            if not isinstance(section["text"], str):
                raise ValueError(
                    f"Source entry {source_idx} section {section_idx} text must be a string"
                )
            occurrence = section_title_counts.get(section["title"], 0)
            section_title_counts[section["title"]] = occurrence + 1
            section_id = _stable_id("sec", literature_id, section["title"], occurrence)
            if section_id in used_section_ids:
                raise ValueError(f"Duplicate section identity at {source_idx}:{section_idx}")
            used_section_ids.add(section_id)
            sections.append(
                {
                    "section_id": section_id,
                    "section_idx": section_idx,
                    "title": section["title"],
                    # Literal "None" remains unchanged in the canonical A artifact.
                    "text": section["text"],
                }
            )

        literature_list.append(
            {
                "literature_id": literature_id,
                "source_idx": source_idx,
                "level": entry["level"],
                "title_list": list(entry["title_list"]),
                "title": entry["title"],
                "href": entry["href"],
                "sections": sections,
            }
        )

    if len(corpus_titles) != 1:
        raise ValueError(f"Expected one corpus title, found {sorted(corpus_titles)!r}")
    title = next(iter(corpus_titles))
    return {
        "contract": "A.Literature",
        "schema_version": "2.0",
        "artifact_id": f"A-{config['corpus_id']}",
        "producer": config["component_version"],
        "payload": {
            "corpus": {
                "corpus_id": config["corpus_id"],
                "title": title,
                "source_file": path.name,
                "source_path": sibling_logical_path(path),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "source_size_bytes": len(raw),
                "literature_count": len(literature_list),
            },
            "literature_list": literature_list,
        },
    }


def _index_filter_config(config: dict[str, Any]) -> dict[str, Any]:
    try:
        raw = config["index_filters"]
        whitelist = raw["section_title_whitelist"]
        excluded_levels = raw["excluded_levels"]
        excluded_titles = raw["excluded_title_values"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "index_filters must define section_title_whitelist, excluded_levels, "
            "and excluded_title_values"
        ) from exc
    if not isinstance(whitelist, list) or not whitelist:
        raise ValueError("section_title_whitelist must be a non-empty list")
    if any(not isinstance(value, str) or not value for value in whitelist):
        raise ValueError("section_title_whitelist values must be non-empty strings")
    if len(set(whitelist)) != len(whitelist):
        raise ValueError("section_title_whitelist must not contain duplicates")
    if not isinstance(excluded_levels, list) or any(
        not isinstance(value, int) for value in excluded_levels
    ):
        raise ValueError("excluded_levels must be a list of integers")
    if not isinstance(excluded_titles, list) or any(
        not isinstance(value, str) for value in excluded_titles
    ):
        raise ValueError("excluded_title_values must be a list of strings")
    return {
        "section_title_whitelist": whitelist,
        "excluded_levels": excluded_levels,
        "excluded_title_values": excluded_titles,
        "skip_blank_text": bool(raw.get("skip_blank_text", True)),
        "skip_literal_none": bool(raw.get("skip_literal_none", True)),
    }


def _validate_preparation_config(config: dict[str, Any]) -> None:
    for key in ("max_tokens", "batch_size"):
        value = config.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(config.get("device"), str):
        raise ValueError("device must be a string")
    bm25 = config.get("bm25")
    if not isinstance(bm25, dict) or set(bm25) != {"k1", "b"}:
        raise ValueError("bm25 must contain exactly k1 and b")
    BM25Index(k1=float(bm25["k1"]), b=float(bm25["b"]))
    _index_filter_config(config)


def build_index_documents(
    literature: dict[str, Any], config: dict[str, Any]
) -> list[dict[str, Any]]:
    """Select section-level documents using config-owned legacy restrictions."""

    filters = _index_filter_config(config)
    whitelist = set(filters["section_title_whitelist"])
    excluded_levels = set(filters["excluded_levels"])
    excluded_title_values = set(filters["excluded_title_values"])
    documents: list[dict[str, Any]] = []
    for item in literature["payload"]["literature_list"]:
        if item["level"] in excluded_levels:
            continue
        if any(value in excluded_title_values for value in item["title_list"] if value):
            continue
        for section in item["sections"]:
            text = section["text"]
            if section["title"] not in whitelist:
                continue
            if filters["skip_blank_text"] and not text.strip():
                continue
            if filters["skip_literal_none"] and text.strip().casefold() == "none":
                continue
            # This matches the content composed by the legacy RAG framework.
            index_text = (
                f"{section['title']}: {item['title']} {section['title']}: {text}"
            )
            documents.append(
                {
                    "index": len(documents),
                    "literature_id": item["literature_id"],
                    "section_id": section["section_id"],
                    "source_idx": item["source_idx"],
                    "section_idx": section["section_idx"],
                    "title_list": item["title_list"],
                    "literature_title": item["title"],
                    "section_title": section["title"],
                    "source_href": item["href"],
                    "text": text,
                    "index_text": index_text,
                }
            )
    if not documents:
        raise ValueError("Index filters selected no literature sections")
    return documents


def build_knowledge_base(
    literature: dict[str, Any],
    *,
    model_path: Path,
    archive_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    _validate_preparation_config(config)
    documents = build_index_documents(literature, config)
    max_tokens = int(config["max_tokens"])
    batch_size = int(config["batch_size"])
    fingerprints = model_fingerprint(model_path)
    embeddings, token_lengths, selected_device = encode_texts(
        [document["index_text"] for document in documents],
        model_path=model_path,
        max_tokens=max_tokens,
        batch_size=batch_size,
        device=config["device"],
    )
    for document, token_length in zip(documents, token_lengths):
        document["indexed_token_count"] = token_length

    bm25_config = config["bm25"]
    bm25 = BM25Index(k1=float(bm25_config["k1"]), b=float(bm25_config["b"]))
    bm25.fit(document["index_text"] for document in documents)

    corpus = literature["payload"]["corpus"]
    software = software_versions()
    identity = {
        "corpus_id": corpus["corpus_id"],
        "corpus_sha256": corpus["sha256"],
        "model_sha256": fingerprints["sha256"],
        "max_tokens": max_tokens,
        "filters": _index_filter_config(config),
        "bm25": {"k1": bm25.k1, "b": bm25.b},
        "software": software,
    }
    manifest = {
        "format": INDEX_FORMAT,
        "version": INDEX_VERSION,
        "knowledge_base_id": f"kb-{canonical_sha256(identity)[:16]}",
        "document_count": len(documents),
        "embedding_dimension": int(embeddings.shape[1]),
        "corpus": {
            "corpus_id": corpus["corpus_id"],
            "sha256": corpus["sha256"],
            "source_path": corpus["source_path"],
        },
        "embedding": {
            "model_path": sibling_logical_path(model_path),
            "model_sha256": fingerprints["sha256"],
            "model_files": fingerprints["files"],
            "pooling": "attention-mask-mean",
            "normalize_l2": True,
            "max_tokens": max_tokens,
        },
        "index_filters": _index_filter_config(config),
        "bm25": {"k1": bm25.k1, "b": bm25.b},
        "software": software,
    }
    write_archive(
        archive_path,
        manifest=manifest,
        documents=documents,
        embeddings=embeddings,
        bm25=bm25,
    )
    print(
        f"Built {manifest['knowledge_base_id']} with {len(documents)} documents "
        f"on {selected_device} -> {archive_path}"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="乙: prepare A.Literature and its dense/BM25 knowledge base"
    )
    parser.add_argument("--output", required=True, help="Output A.Literature artifact")
    parser.add_argument("--config", required=True, help="Preparation config JSON")
    args = parser.parse_args()
    config = load_config(args.config)
    _validate_preparation_config(config)
    source_path = resolve_person_reference_path("person_b", config["source_path"])
    model_path = resolve_person_reference_path(
        "person_b", config["embedding_model_path"]
    )
    archive_path = resolve_person_reference_path(
        "person_b", config["knowledge_base_path"]
    )
    if not source_path.is_file():
        raise FileNotFoundError(f"Literature source does not exist: {source_path}")
    if not model_path.is_dir():
        raise FileNotFoundError(f"Embedding model does not exist: {model_path}")

    artifact = build_literature_artifact(source_path, config)
    validate_artifact(artifact, "A.Literature")
    manifest = build_knowledge_base(
        artifact,
        model_path=model_path,
        archive_path=archive_path,
        config=config,
    )
    write_artifact(artifact, args.output, "A.Literature")
    section_count = sum(
        len(item["sections"]) for item in artifact["payload"]["literature_list"]
    )
    print(
        f"Literature preparation preserved "
        f"{artifact['payload']['corpus']['literature_count']} nodes and "
        f"{section_count} sections; indexed {manifest['document_count']} sections"
    )


if __name__ == "__main__":
    main()
