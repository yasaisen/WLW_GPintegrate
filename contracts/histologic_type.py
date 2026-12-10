"""Canonical Histologic Type labels shared by every WLW component."""

from __future__ import annotations

from typing import Any


NORMAL = "Normal(N)"
PATHOLOGICAL_BENIGN = "Pathological Benign(PB)"
USUAL_DUCTAL_HYPERPLASIA = "Usual Ductal Hyperplasia(UDH)"
FLAT_EPITHELIAL_ATYPIA = "Flat Epithelial Atypia(FEA)"
ATYPICAL_DUCTAL_HYPERPLASIA = "Atypical Ductal Hyperplasia(ADH)"
DUCTAL_CARCINOMA_IN_SITU = "Ductal Carcinoma in Situ(DCIS)"
INVASIVE_CARCINOMA = "Invasive Carcinoma(IC)"
OTHERS = "Others(O)"

HISTOLOGIC_TYPE_CLASSES = (
    NORMAL,
    PATHOLOGICAL_BENIGN,
    USUAL_DUCTAL_HYPERPLASIA,
    FLAT_EPITHELIAL_ATYPIA,
    ATYPICAL_DUCTAL_HYPERPLASIA,
    DUCTAL_CARCINOMA_IN_SITU,
    INVASIVE_CARCINOMA,
    OTHERS,
)
HISTOLOGIC_TYPE_CLASS_SET = frozenset(HISTOLOGIC_TYPE_CLASSES)

# Legacy labels are accepted only at an external input boundary.  Components
# and artifact writers must use the canonical values above.
_INPUT_ALIASES = {
    "n": NORMAL,
    "normal tissue(n)": NORMAL,
    "pb": PATHOLOGICAL_BENIGN,
    "udh": USUAL_DUCTAL_HYPERPLASIA,
    "fea": FLAT_EPITHELIAL_ATYPIA,
    "adh": ATYPICAL_DUCTAL_HYPERPLASIA,
    "dcis": DUCTAL_CARCINOMA_IN_SITU,
    "ic": INVASIVE_CARCINOMA,
    "o": OTHERS,
    "other": OTHERS,
    "others": OTHERS,
    "ambiguous": OTHERS,
    "not implemented": OTHERS,
    **{label.casefold(): label for label in HISTOLOGIC_TYPE_CLASSES},
}


def canonicalize_histologic_type(value: Any, *, context: str) -> str:
    """Canonicalize one externally supplied Histologic Type value.

    The historical abbreviations are recognized for backward-compatible
    ingestion.  Every other non-empty Histologic Type is the explicit catch-all
    class, as required by the framework vocabulary.
    """

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    return _INPUT_ALIASES.get(value.strip().casefold(), OTHERS)


def is_recognized_histologic_type_input(value: Any) -> bool:
    """True when ``value`` is a canonical class or a known alias (not the silent catch-all)."""

    return isinstance(value, str) and value.strip().casefold() in _INPUT_ALIASES


def canonicalize_label_text(value: Any) -> Any:
    """Replace an exact legacy label in a text field without rewriting prose."""

    if not isinstance(value, str):
        return value
    stripped = value.strip()
    canonical = _INPUT_ALIASES.get(stripped.casefold())
    return canonical if canonical is not None else value


def require_canonical_histologic_type(value: Any, *, context: str) -> str:
    """Require an already-canonical value at an internal artifact boundary."""

    if not isinstance(value, str) or value not in HISTOLOGIC_TYPE_CLASS_SET:
        raise ValueError(
            f"{context} must be one of {list(HISTOLOGIC_TYPE_CLASSES)!r}; "
            f"got {value!r}"
        )
    return value
