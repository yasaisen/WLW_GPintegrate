from __future__ import annotations

SEED = 20261204
BOOTSTRAP_REPETITIONS = 5000
RANDOM_REPETITIONS = 1000
COVERAGE_THRESHOLDS = (0.1, 0.5, 0.9)
HIT_THRESHOLDS = (0.1, 0.5)
TOP_K = (1, 3, 5, 10)

SEVEN_CLASSES = ("N", "PB", "UDH", "FEA", "ADH", "DCIS", "IC")
FIVE_CLASSES = ("UDH", "FEA", "ADH", "DCIS", "IC")
# Exp-4: classes without literature retrieval by design (Normal(N) uses a type-level default).
NO_RETRIEVAL_CLASSES = ("N",)

CLASS_NAMES = {
    "N": "Normal(N)",
    "PB": "Pathological Benign(PB)",
    "UDH": "Usual Ductal Hyperplasia(UDH)",
    "FEA": "Flat Epithelial Atypia(FEA)",
    "ADH": "Atypical Ductal Hyperplasia(ADH)",
    "DCIS": "Ductal Carcinoma in Situ(DCIS)",
    "IC": "Invasive Carcinoma(IC)",
}

CONDITION_LABELS = (
    "Must_True",
    "Must_False",
    "High_Possibly_True",
    "Low_Possibly_True",
    "Negligible",
    "Not_Mentioned",
)
INFORMATIVE_LABELS = frozenset(CONDITION_LABELS[:4])
MUST_LABELS = frozenset(CONDITION_LABELS[:2])

STATUS_VALUES = (
    "evaluated",
    "empty_prediction",
    "unsupported",
    "upstream_unreachable",
    "no_gt",
    "reference_unverified",
    "not_applicable",
    "failed",
    "invalid_artifact",
)


def class_abbreviation(value: object) -> str:
    text = str(value or "").strip()
    upper = text.upper()
    for abbreviation in sorted(SEVEN_CLASSES, key=len, reverse=True):
        if upper == abbreviation or f"({abbreviation})" in upper:
            return abbreviation
    aliases = {
        "NORMAL": "N",
        "PATHOLOGICAL BENIGN": "PB",
        "USUAL DUCTAL HYPERPLASIA": "UDH",
        "FLAT EPITHELIAL ATYPIA": "FEA",
        "ATYPICAL DUCTAL HYPERPLASIA": "ADH",
        "DUCTAL CARCINOMA IN SITU": "DCIS",
        "INVASIVE CARCINOMA": "IC",
        "INVASIVE BREAST CARCINOMA OF NO SPECIAL TYPE": "IC",
    }
    for name, abbreviation in aliases.items():
        if name in upper:
            return abbreviation
    return text

