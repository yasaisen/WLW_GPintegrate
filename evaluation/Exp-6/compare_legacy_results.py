from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_set(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {item for item in value if isinstance(item, str)}
    return set()


def first_stain_roi(artifact: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    case = artifact["payload"]["case_list"][0]
    stain = case["tissue_blocks"][0]["stains"][0]
    return stain, stain["roi_list"][0]


def load_system(root: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in sorted((root / "cases").glob("*/J_attributes.json")):
        artifact = load_json(path)
        stain, roi = first_stain_roi(artifact)
        name = Path(str(stain.get("filename") or stain.get("filepath"))).name
        result[name] = {
            "visual_attrs": roi.get("visualAttrs", {}),
            "model": roi.get("visualAttrs_info", {}).get("models", {}).get("CONCH", {}),
            "inference": roi.get("visualAttrs_info", {}).get("inference", {}),
        }
    return result


def flatten_attrs(value: Mapping[str, Any]) -> dict[str, set[str]]:
    return {
        str(attribute): as_set(labels)
        for attributes in value.values()
        if isinstance(attributes, Mapping)
        for attribute, labels in attributes.items()
    }


def flatten_scores(value: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for attributes in value.values():
        if not isinstance(attributes, Mapping):
            continue
        for attribute, info in attributes.items():
            raw = info.get("scores", {}) if isinstance(info, Mapping) else {}
            result[str(attribute)] = {
                str(option): float(score)
                for option, score in raw.items()
                if isinstance(score, (int, float)) and not isinstance(score, bool)
            }
    return result


def mean(values: Iterable[float]) -> float | None:
    finite = list(values)
    return statistics.fmean(finite) if finite else None


def evaluate_system(
    name: str,
    system: Mapping[str, Mapping[str, Any]],
    golden: list[dict[str, Any]],
    options: Mapping[str, list[str]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    by_attribute: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in golden:
        image_name = Path(str(item["img_path"])).name
        prediction = flatten_attrs(system[image_name]["visual_attrs"])
        scores = flatten_scores(system[image_name]["model"])
        for attribute, raw_reference in item.get("attr_list", {}).items():
            reference = as_set(raw_reference)
            predicted = prediction.get(attribute, set())
            intersection = reference & predicted
            precision = len(intersection) / len(predicted) if predicted else 0.0
            recall = len(intersection) / len(reference) if reference else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            universe = options[attribute]
            old_option_accuracy = sum(
                (option in reference) == (option in predicted) for option in universe
            ) / len(universe)
            ranked = sorted(scores.get(attribute, {}), key=lambda option: (-scores[attribute][option], option))
            row = {
                "system": name,
                "image": image_name,
                "attribute": attribute,
                "reference": sorted(reference),
                "prediction": sorted(predicted),
                "prediction_size": len(predicted),
                "any_hit": int(bool(intersection)),
                "set_exact": int(reference == predicted),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "old_option_accuracy": old_option_accuracy,
                "abstention": int(predicted == {"Unable to confirm"}),
                "hit_at_1": int(bool(reference & set(ranked[:1]))) if ranked else None,
                "hit_at_2": int(bool(reference & set(ranked[:2]))) if ranked else None,
                "hit_at_3": int(bool(reference & set(ranked[:3]))) if ranked else None,
            }
            rows.append(row)
            by_attribute[attribute].append(row)

    per_attribute: list[dict[str, Any]] = []
    for attribute, items in sorted(by_attribute.items()):
        per_attribute.append(
            {
                "system": name,
                "attribute": attribute,
                "support": len(items),
                "old_option_accuracy": mean(row["old_option_accuracy"] for row in items),
                "any_hit": mean(row["any_hit"] for row in items),
                "set_exact": mean(row["set_exact"] for row in items),
                "f1": mean(row["f1"] for row in items),
                "abstention_rate": mean(row["abstention"] for row in items),
                "mean_prediction_size": mean(row["prediction_size"] for row in items),
            }
        )

    summary = {
        "system": name,
        "image_count": len(system),
        "observed_field_count": len(rows),
        "old_option_accuracy_field_macro": mean(row["old_option_accuracy"] for row in rows),
        "old_option_accuracy_attribute_macro": mean(row["old_option_accuracy"] for row in per_attribute),
        "any_hit": mean(row["any_hit"] for row in rows),
        "set_exact": mean(row["set_exact"] for row in rows),
        "set_f1_observed_field_macro": mean(row["f1"] for row in rows),
        "set_f1_attribute_macro": mean(row["f1"] for row in per_attribute),
        "abstention_rate": mean(row["abstention"] for row in rows),
        "mean_prediction_size": mean(row["prediction_size"] for row in rows),
        "hit_at_1": mean(row["hit_at_1"] for row in rows if row["hit_at_1"] is not None),
        "hit_at_2": mean(row["hit_at_2"] for row in rows if row["hit_at_2"] is not None),
        "hit_at_3": mean(row["hit_at_3"] for row in rows if row["hit_at_3"] is not None),
    }
    return summary, rows, per_attribute


def compare_pair(
    left_name: str,
    left: Mapping[str, Mapping[str, Any]],
    right_name: str,
    right: Mapping[str, Mapping[str, Any]],
    observed_rows: Mapping[tuple[str, str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    all_exact: list[int] = []
    observed_exact: list[int] = []
    observed_overlap: list[int] = []
    outcomes = defaultdict(int)
    for image_name in sorted(set(left) & set(right)):
        left_attrs = flatten_attrs(left[image_name]["visual_attrs"])
        right_attrs = flatten_attrs(right[image_name]["visual_attrs"])
        for attribute in sorted(set(left_attrs) & set(right_attrs)):
            lpred = left_attrs[attribute]
            rpred = right_attrs[attribute]
            all_exact.append(int(lpred == rpred))
            lrow = observed_rows.get((left_name, image_name, attribute))
            rrow = observed_rows.get((right_name, image_name, attribute))
            if lrow is None or rrow is None:
                continue
            observed_exact.append(int(lpred == rpred))
            observed_overlap.append(int(bool(lpred & rpred)))
            key = (
                "both_hit" if lrow["any_hit"] and rrow["any_hit"] else
                "left_only" if lrow["any_hit"] else
                "right_only" if rrow["any_hit"] else
                "neither"
            )
            outcomes[key] += 1
    return {
        "left": left_name,
        "right": right_name,
        "all_3480_field_exact_agreement": mean(all_exact),
        "observed_310_field_exact_agreement": mean(observed_exact),
        "observed_310_field_any_overlap": mean(observed_overlap),
        "gt_hit_outcomes": dict(sorted(outcomes.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-evaluate legacy and current Exp-6 predictions")
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--system", action="append", required=True, help="NAME=J_ARTIFACT_ROOT")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    golden = load_json(args.golden)
    prompt_document = load_json(args.prompts)
    options = {
        str(attribute): list(definition["options"])
        for attributes in prompt_document["visualAttrs"].values()
        for attribute, definition in attributes.items()
    }
    system_roots = dict(item.split("=", 1) for item in args.system)
    systems = {name: load_system(Path(root)) for name, root in system_roots.items()}

    summaries: list[dict[str, Any]] = []
    field_rows: list[dict[str, Any]] = []
    attribute_rows: list[dict[str, Any]] = []
    for name, system in systems.items():
        summary, fields, attributes = evaluate_system(name, system, golden, options)
        summaries.append(summary)
        field_rows.extend(fields)
        attribute_rows.extend(attributes)

    observed_index = {
        (row["system"], row["image"], row["attribute"]): row for row in field_rows
    }
    names = list(systems)
    pairs = [
        compare_pair(names[i], systems[names[i]], names[j], systems[names[j]], observed_index)
        for i in range(len(names))
        for j in range(i + 1, len(names))
    ]

    output = args.output_dir
    write_json(output / "comparison_summary.json", {"systems": summaries, "pairwise": pairs})
    write_jsonl(output / "per_observed_field.jsonl", field_rows)
    write_csv(output / "per_attribute.csv", attribute_rows)
    write_csv(output / "system_summary.csv", summaries)
    print(json.dumps({"systems": summaries, "pairwise": pairs}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
