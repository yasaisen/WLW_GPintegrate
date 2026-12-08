from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


UNABLE_ALIASES = {"Unable_to_determine": "Unable to confirm"}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def as_labels(value: Any) -> list[str]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = [item for item in value if isinstance(item, str)]
    else:
        values = []
    return [UNABLE_ALIASES.get(item, item) for item in values]


def raw_score(option_payload: Any) -> float | None:
    if not isinstance(option_payload, list) or not option_payload:
        return None
    entry = option_payload[0]
    if not isinstance(entry, Mapping):
        return None
    for key in ("raw_max_similarity", "max_similarity", "decision_score"):
        value = entry.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number):
                return number
    return None


def convert_visual_attrs(raw_visual_attrs: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    values: dict[str, Any] = {}
    model_info: dict[str, Any] = {}
    for category, raw_attributes in raw_visual_attrs.items():
        if not isinstance(raw_attributes, Mapping):
            continue
        values[str(category)] = {}
        model_info[str(category)] = {}
        for attribute, raw_node in raw_attributes.items():
            if not isinstance(raw_node, Mapping):
                continue
            decision = as_labels(raw_node.get("final_decision", raw_node.get("decision")))
            scores = {
                str(option): score
                for option, option_payload in raw_node.get("options", {}).items()
                if (score := raw_score(option_payload)) is not None
            }
            best_option, best_score = max(scores.items(), key=lambda item: item[1])
            values[str(category)][str(attribute)] = decision
            model_info[str(category)][str(attribute)] = {
                "prediction": decision,
                "decision": {
                    "best_scored_option": best_option,
                    "best_scored_similarity": best_score,
                    "threshold": -1.0,
                    "comparison": ">=",
                    "fallback_used": False,
                    "fallback_label": None,
                },
                "scores": scores,
                "query_scores": {option: [score] for option, score in scores.items()},
            }
    return values, model_info


def first_roi(artifact: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    case = artifact["payload"]["case_list"][0]
    stain = case["tissue_blocks"][0]["stains"][0]
    roi = stain["roi_list"][0]
    return stain, roi


def adapt(raw_path: Path, template_root: Path, output_root: Path, producer: str) -> dict[str, Any]:
    raw_items = load_json(raw_path)
    raw_sha256 = sha256_file(raw_path)
    raw_index = {Path(str(item["image_path"])).name: item for item in raw_items}
    converted = missing = 0
    matched_names: list[str] = []

    for template_path in sorted((template_root / "cases").glob("*/J_attributes.json")):
        artifact = load_json(template_path)
        stain, roi = first_roi(artifact)
        filename = Path(str(stain.get("filename") or stain.get("filepath"))).name
        raw_item = raw_index.get(filename)
        if raw_item is None:
            missing += 1
            continue

        visual_attrs, conch_info = convert_visual_attrs(raw_item.get("visualAttrs", {}))
        vocabulary = (
            artifact.get("payload", {})
            .get("reference_versions", {})
            .get("visual_attribute_extraction", {})
            .get("vocabulary", {})
        )
        for category, attributes in vocabulary.items():
            for attribute, options in attributes.items():
                prediction_info = conch_info[category][attribute]
                for option in options:
                    prediction_info["scores"].setdefault(option, None)
                    prediction_info["query_scores"].setdefault(option, [])
        roi["visualAttrs"] = visual_attrs
        roi["visualAttrs_info"] = {
            "status": "extracted",
            "backend": "legacy_conch_adapter",
            "producer": producer,
            "implemented": True,
            "models": {"CONCH": conch_info},
            "inference": {
                "source_image_path": raw_item.get("image_path"),
                "current_mpp": raw_item.get("current_mpp"),
                "target_mpp": raw_item.get("target_mpp"),
                "mpp_scaled": raw_item.get("mpp_scaled"),
                "mpp_scale_ratio": raw_item.get("mpp_scale_ratio"),
                "processed_image_resized": raw_item.get("img_resize"),
                "window_count": raw_item.get("moved_steps"),
            },
        }
        artifact["producer"] = producer
        artifact["artifact_id"] = f"legacy-{template_path.parent.name}"
        extraction = (
            artifact.get("payload", {})
            .get("reference_versions", {})
            .get("visual_attribute_extraction", {})
        )
        if isinstance(extraction, dict):
            extraction.update(
                {
                    "backend": "legacy_conch_adapter",
                    "legacy_source_path": str(raw_path.resolve()),
                    "legacy_source_sha256": raw_sha256,
                    "legacy_producer": producer,
                }
            )

        output_path = output_root / "cases" / template_path.parent.name / "J_attributes.json"
        write_json(output_path, artifact)
        converted += 1
        matched_names.append(filename)

    report = {
        "raw_path": str(raw_path.resolve()),
        "raw_sha256": raw_sha256,
        "raw_item_count": len(raw_items),
        "template_root": str(template_root.resolve()),
        "template_case_count": len(list((template_root / "cases").glob("*/J_attributes.json"))),
        "converted_case_count": converted,
        "missing_case_count": missing,
        "matched_image_names": matched_names,
        "producer": producer,
        "score_policy": "raw_max_similarity, falling back to max_similarity then decision_score",
        "decision_policy": "final_decision, falling back to decision",
    }
    write_json(output_root / "legacy_adapter_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Adapt legacy CONCH retrievalmeta to Exp-6 J artifacts")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--template-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--producer", required=True)
    args = parser.parse_args()
    report = adapt(args.raw, args.template_root, args.output_root, args.producer)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
