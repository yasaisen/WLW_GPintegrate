"""Canonical Histologic Type normalization from the report mapping policy.

The raw extracted diagnosis is kept separately as DxResultTxt.  This module
only produces the agreed DxResultCls value.
"""

from __future__ import annotations

import re

from contracts.histologic_type import (
    ATYPICAL_DUCTAL_HYPERPLASIA,
    DUCTAL_CARCINOMA_IN_SITU,
    FLAT_EPITHELIAL_ATYPIA,
    HISTOLOGIC_TYPE_CLASSES,
    INVASIVE_CARCINOMA,
    NORMAL,
    OTHERS,
    PATHOLOGICAL_BENIGN,
    USUAL_DUCTAL_HYPERPLASIA,
    canonicalize_label_text,
)


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").casefold()).strip()


def classify_histologic_type(value: str) -> str:
    """Classify raw text using Histologic_Type_mappingTable_from_report."""

    known_label = canonicalize_label_text(value)
    if known_label in HISTOLOGIC_TYPE_CLASSES:
        return known_label

    text = _clean_text(value)
    if not text:
        return OTHERS

    if any(term in text for term in ("negative for malignancy", "unremarkable")):
        return NORMAL

    if text in {
        "breast",
        "skin",
        "lymph node",
        "breast, left, core needle biopsy",
        "breast, right, core needle biopsy",
        "benign",
    }:
        return OTHERS
    if any(term in text for term in ("e-cadherin", "all tumor cells negative")):
        return OTHERS

    if "flat epithelial atypia" in text:
        return FLAT_EPITHELIAL_ATYPIA
    if (
        "atypical ductal hyperplasia" in text
        or "atypical intraductal hyperplasia" in text
    ):
        return ATYPICAL_DUCTAL_HYPERPLASIA
    if "usual ductal hyperplasia" in text:
        return USUAL_DUCTAL_HYPERPLASIA
    if (
        ("ductal hyperplasia" in text or "intraductal hyperplasia" in text)
        and "atypical" not in text
        and "atypia" not in text
        and "carcinoma" not in text
    ):
        return USUAL_DUCTAL_HYPERPLASIA

    pathological_benign_terms = (
        "sclerosing adenosis",
        "apocrine adenosis",
        "apocrine adenoma",
        "microglandular adenosis",
        "radial scar",
        "complex sclerosing lesion",
        "tubular adenoma",
        "lactating adenoma",
        "ductal adenoma",
        "pleomorphic adenoma",
        "adenomyoepithelioma",
        "intraductal papilloma",
    )
    if any(term in text for term in pathological_benign_terms):
        if "malignant adenomyoepithelioma" not in text:
            return PATHOLOGICAL_BENIGN

    if "atypical lobular hyperplasia" in text:
        return ATYPICAL_DUCTAL_HYPERPLASIA

    in_situ_terms = (
        "ductal carcinoma in situ",
        "dcis",
        "intraductal carcinoma",
        "papillary ductal carcinoma in situ",
        "high grade ductal carcinoma in situ",
        "carcinoma in situ",
        "lobular carcinoma in situ",
        "encapsulated papillary carcinoma",
        "solid papillary carcinoma",
        "tall cell carcinoma with reversed polarity",
    )
    if any(term in text for term in in_situ_terms):
        return DUCTAL_CARCINOMA_IN_SITU

    invasive_terms = (
        "invasive",
        "infiltrating",
        "microinvasive",
        "malignant adenomyoepithelioma",
        "mucinous carcinoma",
        "lobular carcinoma",
        "tubular carcinoma",
        "cribriform carcinoma",
        "carcinoma with apocrine differentiation",
        "metaplastic carcinoma",
        "acinic cell carcinoma",
        "adenoid cystic carcinoma",
        "secretory carcinoma",
        "mucoepidermoid carcinoma",
        "polymorphous adenocarcinoma",
        "neuroendocrine tumour",
        "neuroendocrine carcinoma",
        "small cell",
        "signet ring cell carcinoma",
        "medullary carcinoma",
        "adenoid cystic carcinoma",
        "adenocarcinoma",
    )
    if any(term in text for term in invasive_terms):
        return INVASIVE_CARCINOMA

    return OTHERS
