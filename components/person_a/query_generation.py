"""Person A: generate G visual-attribute queries from D and F.

Conditions come from the chunkwise condition classifier (frozen Osler-4B + 6-way head, see
``chunkwise_condition_generator``):

* classes listed in the head's ``supported_classes`` (IC, DCIS, ADH, FEA, UDH, PB): conditions are
  generated from every F chunk of the DxPair; each option records its source chunk.  A supported class
  with no F chunks gets all options ``Not_Mentioned`` (``condition_source = "no_chunks"``).
* ``Normal(N)``: conditions copied from the typeLevel Normal entry (``normal_default_path``); the only
  condition reference used at inference.
* any other class (e.g. ``Others(O)``): ``criteria_status = "unmapped"``.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from typing import Any

from components.person_a.chunkwise_condition_generator import (
    CONDITION_MODES,
    load_head_config,
)
from components.person_a.reference_data import load_reference, load_visual_template
from contracts.metadata import dx_items, ensure_same_case
from contracts.runtime import cli_parser, load_config, load_inputs, write_artifact


CONDITION_LABELS = {
    "Must_True",
    "Must_False",
    "High_Possibly_True",
    "Low_Possibly_True",
    "Negligible",
    "Not_Mentioned",
}
BACKEND_MODE = "chunkwise_condition_classifier"
PROVENANCE_KEY = "chunkwise_condition_generation"


def _index_chunks(
    dx_payload: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Validate F linkage and return chunks ordered by retrieval rank."""

    dx_pair_ids = [
        str(record["dx_pair_id"]) for record in dx_items(dx_payload).values()
    ]
    if len(dx_pair_ids) != len(set(dx_pair_ids)):
        raise ValueError("D contains duplicate dx_pair_id values")
    known_dx_pairs = set(dx_pair_ids)

    by_dx: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_chunk_ids: set[str] = set()
    seen_ranks: dict[str, set[int]] = defaultdict(set)
    foreign_dx_pairs: set[str] = set()

    for chunk in chunks:
        chunk_id = str(chunk["chunk_id"])
        dx_pair_id = str(chunk["dx_pair_id"])
        retrieval_rank = int(chunk["retrieval_rank"])
        if chunk_id in seen_chunk_ids:
            raise ValueError(f"F contains duplicate chunk_id {chunk_id!r}")
        seen_chunk_ids.add(chunk_id)
        if dx_pair_id not in known_dx_pairs:
            foreign_dx_pairs.add(dx_pair_id)
            continue
        if retrieval_rank in seen_ranks[dx_pair_id]:
            raise ValueError(
                f"F contains duplicate retrieval_rank {retrieval_rank} for "
                f"DxPair {dx_pair_id!r}"
            )
        seen_ranks[dx_pair_id].add(retrieval_rank)
        by_dx[dx_pair_id].append(chunk)

    if foreign_dx_pairs:
        raise ValueError(
            "F contains chunks for dx_pair_id values absent from D: "
            f"{sorted(foreign_dx_pairs)}"
        )

    for dx_pair_id in by_dx:
        by_dx[dx_pair_id].sort(key=lambda chunk: int(chunk["retrieval_rank"]))
    return by_dx



def _build_learned_criteria(
    template: dict[str, Any],
    mapping_entry: dict[str, Any],
    generated: dict[str, Any],
    include_references: list[str],
) -> dict[str, Any]:
    """Build diagnostic criteria solely from a template and generated values."""

    visual_attrs = template.get("visualAttrs")
    if not isinstance(visual_attrs, dict):
        raise ValueError("Visual attribute template has no visualAttrs object")
    if set(generated) != set(visual_attrs):
        raise ValueError(
            "Learned Attribute groups do not match the inference template; "
            f"expected={sorted(visual_attrs)}, actual={sorted(generated)}"
        )

    criteria_visual_attrs: dict[str, dict[str, Any]] = {}
    option_types: list[str] = []
    for category, features in visual_attrs.items():
        criteria_visual_attrs[category] = {}
        generated_features = generated.get(category)
        if not isinstance(generated_features, dict) or set(generated_features) != set(
            features
        ):
            raise ValueError(
                f"Generated Attribute category {category!r} has different features"
            )
        for feature, definition in features.items():
            if not isinstance(definition, dict):
                raise ValueError(
                    f"Template visual attribute {category}.{feature} is not an object"
                )
            options = definition.get("options")
            option_type = definition.get("type")
            if not isinstance(options, list) or not isinstance(option_type, str):
                raise ValueError(
                    f"Template visual attribute {category}.{feature} lacks options/type"
                )
            generated_conditions = generated_features[feature]
            if not isinstance(generated_conditions, dict):
                raise ValueError(
                    f"Generated {category}.{feature} must map every option "
                    "to one condition"
                )
            if set(generated_conditions) != set(options):
                raise ValueError(
                    f"Generated {category}.{feature} options do not match G; "
                    f"expected={sorted(options)}, "
                    f"actual={sorted(generated_conditions)}"
                )
            illegal_conditions = sorted(
                {
                    repr(value)
                    for value in generated_conditions.values()
                    if not isinstance(value, str) or value not in CONDITION_LABELS
                }
            )
            if illegal_conditions:
                raise ValueError(
                    f"Generated {category}.{feature} has illegal conditions: "
                    f"{illegal_conditions}"
                )
            if option_type not in option_types:
                option_types.append(option_type)
            criteria_visual_attrs[category][feature] = {
                "options": deepcopy(options),
                "type": option_type,
                "conditions": {
                    option: generated_conditions[option] for option in options
                },
            }
    return {
        "version": template["version"],
        "type": "diagnosticCriteria",
        "includeReferences": list(include_references),
        "typeLevel_idx": mapping_entry["typeLevel_idx"],
        "DxItem": "Histologic_Type",
        "DxResult": mapping_entry["DxResult"],
        "attrConditions": deepcopy(template["conditionLabels"]),
        "optionTypes": option_types,
        "visualAttrs": criteria_visual_attrs,
    }


def _chunkwise_generator(backend_config: dict[str, Any], visual_template: dict[str, Any]) -> Any:
    from components.person_a.chunkwise_condition_generator import ChunkwiseConditionGenerator

    return ChunkwiseConditionGenerator(backend_config, visual_template=visual_template)


def _load_normal_default(
    configured_path: str, *, integrity_mode: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    document, provenance = load_reference(configured_path, integrity_mode=integrity_mode)
    entry = document.get("entry") if isinstance(document, dict) else None
    if not isinstance(entry, dict) or entry.get("DxResult") != "Normal(N)":
        raise ValueError("Normal default reference must contain the Normal(N) typeLevel entry")
    nested = {
        group: {feature: dict(definition["conditions"]) for feature, definition in features.items()}
        for group, features in entry["visualAttrs"].items()
    }
    return {"typeLevel_idx": int(entry["typeLevel_idx"]), "nested": nested}, provenance


def build_example_artifact(
    d_artifact: dict[str, Any],
    f_artifact: dict[str, Any],
    producer: str,
) -> dict[str, Any]:
    """Emit deterministic empty queries for the public contract smoke test."""

    case_id = ensure_same_case(d_artifact, f_artifact)
    payload = deepcopy(d_artifact["payload"])
    for record in payload["case_list"][0]["structured_report"]["DxItems"].values():
        record["visualAttrQueries"] = []
    payload.setdefault("reference_versions", {})["example_query_stub"] = {
        "implemented": False,
        "purpose": "contract smoke test",
    }
    return {
        "contract": "G.VisualAttributeQueries",
        "schema_version": "2.0",
        "artifact_id": f"G-example-{case_id}",
        "case_id": case_id,
        "producer": producer,
        "payload": payload,
    }


def generate_artifact(
    dx_artifact: dict[str, Any],
    chunks_artifact: dict[str, Any],
    config: dict[str, Any],
    generator: Any | None = None,
) -> dict[str, Any]:
    case_id = ensure_same_case(dx_artifact, chunks_artifact)
    payload = deepcopy(dx_artifact["payload"])
    integrity_mode = config.get("asset_integrity", "enforce")

    backend_config = deepcopy(config.get("backend") or {})
    backend_config["asset_integrity"] = integrity_mode
    if backend_config.get("mode") != BACKEND_MODE:
        raise ValueError(
            f"query generation backend.mode must be {BACKEND_MODE}; "
            "inference has no condition-reference fallback"
        )
    if backend_config.get("condition_mode", "text_grounded") not in CONDITION_MODES:
        raise ValueError(f"backend.condition_mode must be one of {CONDITION_MODES}")

    visual_template, template_provenance = load_visual_template(
        config["visual_attribute_template_path"],
        integrity_mode=integrity_mode,
    )
    if set(visual_template["conditionLabels"]) != CONDITION_LABELS:
        raise ValueError(
            "Visual attribute template conditionLabels do not match the runtime "
            "condition vocabulary"
        )
    head_config, head_provenance = load_head_config(
        backend_config["head_path"], integrity_mode=integrity_mode
    )
    supported = dict(head_config["supported_classes"])
    normal, normal_provenance = _load_normal_default(
        config["normal_default_path"], integrity_mode=integrity_mode
    )
    payload["candidateReference"] = {
        "visualAttrs": deepcopy(visual_template["visualAttrs"])
    }
    references = payload.setdefault("reference_versions", {})
    references["visual_attribute_template"] = template_provenance

    by_dx = _index_chunks(
        dx_artifact["payload"],
        chunks_artifact["payload"]["chunks"],
    )
    template_source = (
        f"{template_provenance['source_name']}#sha256={template_provenance['sha256']}"
    )

    query_index = 1
    option_provenance: dict[str, Any] = {}
    selected_chunks_by_dx_pair: dict[str, list[dict[str, Any]]] = {}
    normal_used = False
    for dx_item, record in dx_items(payload).items():
        record["visualAttrQueries"] = []
        if dx_item != "Histologic_Type":
            continue
        dx_result = record["DxResultCls"]
        if not isinstance(dx_result, str):
            raise ValueError("Histologic_Type DxResultCls must be a single string")
        dx_pair_id = record["dx_pair_id"]
        chunks = by_dx[dx_pair_id]
        criteria: dict[str, Any] | None = None
        mapping_source = template_source
        if dx_result in supported:
            selected_chunks_by_dx_pair[dx_pair_id] = [
                {"chunk_id": chunk["chunk_id"], "retrieval_rank": int(chunk["retrieval_rank"])}
                for chunk in chunks
            ]
            if chunks:
                if generator is None:
                    generator = _chunkwise_generator(backend_config, visual_template)
                nested, options = generator.generate(chunks)
                source = backend_config.get("condition_mode", "text_grounded")
            else:
                nested = {
                    group: {feature: {option: "Not_Mentioned" for option in definition["options"]}
                            for feature, definition in features.items()}
                    for group, features in visual_template["visualAttrs"].items()
                }
                options, source = None, "no_chunks"
            criteria = _build_learned_criteria(
                visual_template,
                {"DxResult": dx_result, "typeLevel_idx": int(supported[dx_result])},
                nested,
                ["visual_attribute_template", "chunkwise_generated_conditions"],
            )
            option_provenance[dx_pair_id] = {"DxResult": dx_result, "condition_source": source,
                                             "options": options}
            mapping_source += f";chunkwise_head#sha256={head_provenance['sha256']}"
        elif dx_result == "Normal(N)":
            criteria = _build_learned_criteria(
                visual_template,
                {"DxResult": dx_result, "typeLevel_idx": normal["typeLevel_idx"]},
                normal["nested"],
                ["visual_attribute_template", "normal_typeLevel_default"],
            )
            normal_used = True
            option_provenance[dx_pair_id] = {"DxResult": dx_result, "condition_source": "typeLevel_default",
                                             "options": None}
            mapping_source += (
                f";{normal_provenance['source_name']}#sha256={normal_provenance['sha256']}"
            )
        evidence = " ".join(chunk["text"] for chunk in chunks)
        record["visualAttrQueries"].append(
            {
                "query_id": f"{case_id}-query-{query_index:03d}",
                "dx_pair_id": dx_pair_id,
                "text": evidence or f"Evaluate visual criteria for {dx_result}.",
                "criteria_status": "mapped" if criteria is not None else "unmapped",
                "diagnosticCriteria": deepcopy(criteria),
                "mapping_source": mapping_source,
                "chunk_ids": [chunk["chunk_id"] for chunk in chunks],
            }
        )
        query_index += 1

    provenance: dict[str, Any] = (
        deepcopy(generator.provenance)
        if generator is not None
        else {
            "generator": "chunkwise_condition_classifier",
            "condition_mode": backend_config.get("condition_mode", "text_grounded"),
            "model_loaded": False,
        }
    )
    provenance.update(
        {
            "head_config": head_provenance,
            "supported_classes": supported,
            "selected_chunks_by_dx_pair": selected_chunks_by_dx_pair,
            "option_provenance_by_dx_pair": option_provenance,
        }
    )
    if normal_used:
        provenance["normal_typeLevel_default"] = normal_provenance
    references[PROVENANCE_KEY] = provenance

    return {
        "contract": "G.VisualAttributeQueries",
        "schema_version": "2.0",
        "artifact_id": f"G-{case_id}",
        "case_id": case_id,
        "producer": config["component_version"],
        "payload": payload,
    }


def main() -> None:
    args = cli_parser("甲: generate G visual attribute queries from F chunks").parse_args()
    inputs = load_inputs(args.input, ["D.DxPairs", "F.Chunks"])
    config = load_config(args.config)
    if config.get("mode") == "example":
        artifact = build_example_artifact(
            inputs["D.DxPairs"],
            inputs["F.Chunks"],
            config["component_version"],
        )
    else:
        artifact = generate_artifact(
            inputs["D.DxPairs"],
            inputs["F.Chunks"],
            config,
        )
    write_artifact(artifact, args.output, "G.VisualAttributeQueries")


if __name__ == "__main__":
    main()
