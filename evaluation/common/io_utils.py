from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from evaluation import METRIC_VERSION


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def json_safe(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        return json_safe(value.item())
    return value


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(json_safe(value), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(json_safe(dict(row)), ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        ordered: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    ordered.append(key)
                    seen.add(key)
        fieldnames = ordered
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True)
    return json_safe(value)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def metric_record(
    name: str,
    value: float | int | None,
    *,
    aggregation: str,
    unit: str = "fraction",
    numerator: float | int | None = None,
    denominator: float | int | None = None,
    eligible_n: int | None = None,
    total_n: int | None = None,
    null_reason: str | None = None,
    ci_low: float | None = None,
    ci_high: float | None = None,
) -> dict[str, Any]:
    return {
        "metric_name": name,
        "value": value,
        "aggregation": aggregation,
        "unit": unit,
        "numerator": numerator,
        "denominator": denominator,
        "eligible_n": eligible_n,
        "total_n": total_n,
        "null_reason": null_reason if value is None else None,
        "ci_95": None if ci_low is None or ci_high is None else [ci_low, ci_high],
    }


def git_state(repo: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(repo), *args], check=True, text=True, capture_output=True
        )
        return completed.stdout.strip()

    try:
        sha = run("rev-parse", "HEAD")
        status = run("status", "--porcelain")
        return {"commit_sha": sha, "dirty": bool(status), "dirty_paths": status.splitlines()}
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"commit_sha": None, "dirty": None, "error": str(exc)}


def build_provenance(
    *, repo: Path, source_paths: Mapping[str, str | Path], artifact_paths: Iterable[str | Path]
) -> dict[str, Any]:
    sources = {
        name: {"path": str(Path(path).resolve()), "sha256": sha256_file(path)}
        for name, path in source_paths.items()
        if path is not None  # optional inputs (e.g. the deprecated --label-map) are simply absent
    }
    artifacts: dict[str, dict[str, Any]] = {}
    for raw_path in artifact_paths:
        path = Path(raw_path)
        if path.is_file():
            artifacts[str(path.resolve())] = {"sha256": sha256_file(path), "size": path.stat().st_size}
    evaluation_root = Path(__file__).resolve().parents[1]
    evaluation_code = {
        str(path.relative_to(evaluation_root)): sha256_file(path)
        for path in sorted(evaluation_root.rglob("*.py"))
        if "__pycache__" not in path.parts
    }
    return {
        "metric_version": METRIC_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "execution": {
            "python_executable": sys.executable,
            "argv": list(sys.argv),
        },
        "git": git_state(repo),
        "evaluation_code": evaluation_code,
        "sources": sources,
        "artifacts": artifacts,
    }

