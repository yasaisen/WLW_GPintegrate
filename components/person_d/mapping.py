"""Compatibility access to the accepted diagnostic-criteria version.

The current CONCH vocabulary is already identical to the criteria vocabulary,
so the former label-alias mapping is no longer part of Person D inference.
Reduced pipeline runners still use this small, stable acceptance boundary to
normalize fixed criteria versions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ACCEPTANCE_PATH = Path(__file__).resolve().parent / "mapping_acceptance.json"


def load_acceptance(path: Path = ACCEPTANCE_PATH) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("Person D mapping acceptance must be an object")
    version = document.get("criteria_version")
    if not isinstance(version, str) or not version:
        raise ValueError("Person D mapping acceptance requires criteria_version")
    return document
