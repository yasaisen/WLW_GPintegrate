"""Stable label-map reader used by the offline evaluators.

Person D no longer needs the historical criteria alias map during inference,
but Exp-6 still needs that versioned asset to compare predictions with legacy
Golden and BRACS reference labels.  Keeping this tiny resolver in the
evaluation package prevents evaluator reproducibility from depending on the
current Person D runtime API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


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
