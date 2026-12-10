"""Stable label-map reader used by the offline evaluators.

Person D no longer needs the historical criteria alias map during inference.
Since 2026-12-10 the evaluators default to ``EMPTY_LABEL_MAP`` (exact, then
case-folded matching): no Golden/BRACS reference or J label uses the old
aliases, and Exp-6 with the old map (old_ref/person_d/template_ref/
criteria_label_map.json) and with the empty map are identical.  An explicit
``--label-map`` is still accepted for re-running historical evaluations.  Keeping this tiny resolver in the
evaluation package prevents evaluator reproducibility from depending on the
current Person D runtime API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


EMPTY_LABEL_MAP = {
    "version": "none",
    "criteria_version": "1.2.1",
    "global_aliases": {},
    "attribute_aliases": {},
}


@dataclass(frozen=True)
class LabelMap:
    """Extraction-label aliases for one diagnostic-criteria version."""

    criteria_version: str
    global_aliases: dict[str, list[str]]
    attribute_aliases: dict[str, dict[str, list[str]]]

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "LabelMap":
        return cls(
            criteria_version=str(document["criteria_version"]),
            global_aliases={
                str(label): [str(option) for option in options]
                for label, options in document["global_aliases"].items()
            },
            attribute_aliases={
                str(key): {
                    str(label): [str(option) for option in options]
                    for label, options in table.items()
                }
                for key, table in document["attribute_aliases"].items()
            },
        )

    def resolve(self, attribute_key: str, label: str, options: list[str]) -> list[str]:
        """Resolve by attribute alias, global alias, exact, then case-folded match."""

        for table in (self.attribute_aliases.get(attribute_key, {}), self.global_aliases):
            if label in table:
                return [option for option in table[label] if option in options]
        if label in options:
            return [label]
        folded = label.casefold()
        return [option for option in options if option.casefold() == folded]
