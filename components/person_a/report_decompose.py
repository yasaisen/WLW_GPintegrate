"""Person A rule-based report decomposition for VGHTC and CGMH.

The clinical parsing rules in this module are ported from lab_19's
``metadata/analysis/report_decomposer.py``.  The standalone lab_19 file I/O is
replaced by the WLW single-case ``CaseListInput@1.0`` to ``D.DxPairs@2.0``
runtime boundary:

    structured_report = {
        "reportType":     "Biopsy" | "Surgical",
        "reportSubTypes": [procedure, ...],
        "DxItems": {
            <DxItem name>: [                       # internal multi-finding form
                {
                    "idx": 0,                      # 0 = main / first-mentioned tumor or specimen
                    "DxResultCls": str | [str],    # always a class of --dxpair-candidates
                    "DxResultTxt": str,            # normalized value text
                    "DxResultRawTxt": str,         # verbatim substring of the whitespace-collapsed report
                    "referenceBlock": str | None,  # tissue block / section letters when stated
                    "target": str | None,          # tumor / side / specimen the value belongs to
                    "flags": [str],                # ambiguity / conflict / out-of-candidate marks
                    "appear_reportTypes", "referenceType", "optionTypes", "has_numericalData"  # copied from candidates
                }, ...
            ]
        }
    }

The lab_19 parser can retain several findings for a diagnostic item.  The
current WLW contract permits one record per item, so the artifact adapter emits
the parser's primary finding (``idx == 0``) and audits dropped secondary
findings without report text.
"""
from __future__ import annotations

import collections
from copy import deepcopy
import json
import logging
import re
from typing import Any

from components.person_a.reference_data import (
    load_dx_candidates,
    load_report_histologic_mapping,
)
from contracts.histologic_type import (
    HISTOLOGIC_TYPE_CLASS_SET,
    OTHERS,
    canonicalize_label_text,
)
from contracts.runtime import (
    cli_parser,
    load_case_list_input,
    load_config,
    write_artifact,
)

# ----------------------------------------------------------------------------
# generic text helpers
# ----------------------------------------------------------------------------

I = re.I
LAB19_SOURCE_SHA256 = 'b5f2aaf368f992f2288a2e71ae7a409ffde94565cd92a34426edffc486d72edb'


def norm_text(raw):
    """Collapse all whitespace runs to one space. Every DxResultRawTxt is a substring of this."""
    return re.sub(r'\s+', ' ', raw or '').strip()


def ph(s):
    """Phrase -> regex tolerant to CGMH line-wrap artifacts ('invasive . carcinoma')."""
    return r'[\s.]+'.join(re.escape(w) for w in s.split())


def tidy(s):
    s = re.sub(r'\s+', ' ', s or '').strip()
    s = re.sub(r'(?:\s*\.\s*)+$', '', s)          # trailing dots / wrap-dots
    s = re.sub(r'^[\s.:;,]+', '', s)
    s = re.sub(r'\s\.\s', ' ', s)                   # inner wrap-dots
    return s.strip()


def strip_span(text, s, e):
    """Shrink span [s,e) to exclude surrounding spaces / dots / separators."""
    while s < e and text[s] in ' .;:,-':
        s += 1
    while e > s and text[e - 1] in ' ;:,-':
        e -= 1
    # keep a single trailing '.' if it closes the phrase, drop runs of wrap dots
    while e > s + 1 and text[e - 1] == '.' and text[e - 2] in ' .':
        e -= 1
    while e > s and text[e - 1] == ' ':
        e -= 1
    return s, e


ROMAN = {'I': 1, 'II': 2, 'III': 3, '1': 1, '2': 2, '3': 3}
GRADE_CLS = {1: 'Grade I', 2: 'Grade II', 3: 'Grade III'}
WORD_GRADE = {'low': 1, 'intermediate': 2, 'moderate': 2, 'moderately': 2, 'high': 3}


def grade_from_total(total):
    if total is None:
        return None
    if 3 <= total <= 5:
        return 1
    if 6 <= total <= 7:
        return 2
    if 8 <= total <= 9:
        return 3
    return None


class Finding(object):
    __slots__ = ('item', 'cls', 'txt', 'span', 'block', 'target', 'flags', 'order')

    def __init__(self, item, cls, txt, span, block=None, target=None, flags=None, order=0):
        self.item, self.cls, self.txt, self.span = item, cls, txt, span
        self.block, self.target = block, target
        self.flags = list(flags or [])
        self.order = order


# ----------------------------------------------------------------------------
# value parsers (shared by both hospitals); each returns (cls, txt, flags) or None
# ----------------------------------------------------------------------------

NOT_PERFORMED_RX = re.compile(r'not\s+(?:performed|done|tested|available)|deferred', I)
REFER_RX = re.compile(r'see\s+(?:the\s+)?(?:previous|prior|former)|refer\s+to|previous(?:ly)?\s+report|outside\s+(?:report|hospital)|\(S\d{2,}', I)
PENDING_RX = re.compile(r'will\s+be\s+(?:performed|done|reported|prescribed)|pending|to\s+be\s+(?:performed|done)|deferred\s+to', I)


def parse_percent(v):
    """Return (value_for_rule, display) from texts like '95 %', '>95%', '<1%', '5-10%', 'none', '0%'."""
    m = re.search(r'([<>≦≧]=?|~|less than|more than|over|about|approximately)?\s*(\d{1,3}(?:\.\d+)?)\s*(?:(?:-|~|to)\s*(\d{1,3}(?:\.\d+)?)\s*)?%', v, I)
    if m:
        op = (m.group(1) or '').lower()
        a = float(m.group(2))
        b = float(m.group(3)) if m.group(3) else None
        hi = b if b is not None else a
        if op in ('<', 'less than') and b is None:
            val = a - 0.01
        else:
            val = hi
        disp = re.sub(r'\s+', ' ', m.group(0)).strip()
        return val, disp, (b is not None)
    if re.search(r'\bnone\s+of\b|\bno\s+(?:nuclear\s+)?(?:staining|positive)|\bnone\b', v, I):
        return 0.0, 'none', False
    return None


def parse_hormone(v):
    """ER / PR."""
    t = v.strip()
    flags = []
    if re.search(r'\bnot\s+applicable\b', t, I) and not re.search(r'\d\s*%', t):
        return 'Not applicable', tidy(t), flags
    if REFER_RX.search(t) and not re.search(r'\d\s*%', t):
        return 'Refer to previous report', tidy(t), flags
    if NOT_PERFORMED_RX.search(t) and not re.search(r'\d\s*%', t):
        return 'Not performed', tidy(t), flags
    pc = parse_percent(t)
    qual = None
    # 'N % of tumor cells are (faintly) positive' describes staining, not the overall call
    t = re.sub(r'cells?[\s.]+(?:are|is|were|show)[\s.]+(?:\w+ly[\s.]+)?(?:positive|stained)', 'cells', t, flags=I)
    if re.search(r'\bnegative\b|\(\s*-\s*\)|\bneg\b', t, I):
        qual = 'Negative'
    elif re.search(r'\bpositive\b|\(\s*\+\s*\)|\bpos\b', t, I):
        qual = 'Positive'
    if pc is not None:
        val, disp, is_range = pc
        cls = 'Positive' if val >= 1 else 'Negative'
        if is_range and val >= 1 and float(re.findall(r'\d+(?:\.\d+)?', disp)[0]) < 1:
            flags.append('ambiguous:range_crosses_1pct')
        if qual and qual != cls:
            flags.append('conflict:qualitative(%s)_vs_percent(%s)->percent' % (qual, disp))
        if cls == 'Positive' and val <= 10:
            flags.append('low_positive(1-10%)')
        txt = disp if not qual else '%s (%s)' % (qual, disp)
        return cls, txt, flags
    if qual:
        return qual, qual, flags
    return None


def parse_her2(v):
    t = v.strip()
    flags = []
    if re.match(r'\W*(?:positive|negative|equivocal)\s*/\s*(?:positive|negative|equivocal)', t, I):
        return None     # unfilled template 'Positive/Equivocal/Negative'
    score = None
    m = re.search(r'(?:score\s*:?\s*|\(\s*|\b)([0-3])\s*(\+)?\s*(?:\)|\b|$)', t, I)
    # restrict to explicit IHC score notations
    for m in re.finditer(r'score\s*:?\s*([0-3])\s*\+?|\(\s*([0-3])\s*\+?\s*\)|\b([0-3])\s*\+', t, I):
        g = m.group(1) or m.group(2) or m.group(3)
        score = int(g)
        break
    qual = None
    if re.search(r'equivocal|indeterminate|borderline', t, I):
        qual = 'Equivocal'
    elif re.search(r'\bnegative\b|\(\s*-\s*\)', t, I):
        qual = 'Negative'
    elif re.search(r'\bpositive\b', t, I):
        qual = 'Positive'
    if score is None and qual is None:
        if re.search(r'\bnot\s+applicable\b', t, I):
            return 'Not applicable', tidy(t), flags
        if REFER_RX.search(t):
            return 'Refer to previous report', tidy(t), flags
        if NOT_PERFORMED_RX.search(t):
            return 'Not performed', tidy(t), flags
        return None
    if score is not None:
        cls = 'Negative' if score <= 1 else ('Equivocal' if score == 2 else 'Positive')
        if qual and qual != cls:
            flags.append('conflict:qualitative(%s)_vs_score(%d+)->score' % (qual, score))
        txt = '%s, score %s' % (qual or cls, ('%d+' % score) if score else '0')
        return cls, txt, flags
    return qual, qual, flags


def parse_ki67(v):
    t = v.strip()
    if PENDING_RX.search(t) and not re.search(r'\d\s*%', t):
        return None
    pc = re.search(r'(?:[<>≦≧]=?\s*|about\s+|approximately\s+|approx\.?\s*|~\s*)?\d{1,3}(?:\.\d+)?\s*(?:(?:-|~|to)\s*\d{1,3}(?:\.\d+)?\s*)?%|%\s*\d{1,3}\b', t, I)
    if pc:
        return 'Measurable', re.sub(r'\s+', ' ', pc.group(0)).strip(), []
    if re.search(r'\bnot\s+applicable\b', t, I):
        return 'Not applicable', tidy(t), []
    if REFER_RX.search(t):
        return 'Refer to previous report', tidy(t), []
    if NOT_PERFORMED_RX.search(t):
        return 'Not performed', tidy(t), []
    return None


def parse_tristate(v, allow_absent=True):
    """Absent / Present / Not identified / Suspicious / Not applicable / Cannot be assessed."""
    t = tidy(v)
    l = t.lower()
    l = re.sub(r'^\(\d\)\s*', '', l)
    if not l:
        return None
    if re.match(r'(?:present|absent|yes|no)\s*/\s*(?:present|absent|yes|no)\b', l):
        return 'Not applicable', t, ['ambiguous:unfilled_template']
    if re.match(r'(?:suspicious|suspected|suspect|indetermin\w*|equivocal|questionable|possible|cannot be excluded)', l) or \
            re.search(r'\b(?:suspicious|suspected|indeterminate)\b', l[:40]):
        return 'Suspicious', t, []
    if re.match(r'cannot be (?:assessed|determined|evaluated)|not assessable|unable to', l):
        return 'Cannot be assessed', t, []
    if re.match(r'not applicable|n/?a\b|no (?:\w+ )?lymph nodes? (?:is |are |was |were )?(?:submitted|found|received)', l):
        return 'Not applicable', t, []
    if re.match(r'not identified|not seen|not found|not present|not noted|no\b|none\b|not detected|negative|nil\b', l):
        if re.match(r'negative', l) and allow_absent:
            return 'Absent', t, []
        return 'Not identified', t, []
    if re.match(r'absent|\(1\)\s*absent', l):
        return 'Absent', t, []
    if re.match(r'present|identified|seen|noted|positive|yes\b|focal|focally|extensive|involved|involvement|\(\+\)|\+', l):
        return 'Present', t, []
    return None


def parse_tristate_free(sent):
    """Free-text sentence classifier for ALP / PNI / calcification."""
    l = sent.lower()
    if re.search(r'\b(?:suspicious|suspected|equivocal|indeterminate|questionable)\b', l):
        return 'Suspicious'
    if re.search(r'\bno\b[^.]{0,40}\b(?:is|are)?\s*(?:seen|noted|identified|found|present)|\bno\s+(?:evidence\s+of\s+)?(?:micro)?calcif|\bno\s+(?:definite\s+)?(?:lympho|angio|perineural)|\bwithout\b|not\s+(?:seen|identified|found|noted|present|evident)', l):
        return 'Not identified'
    if re.search(r'\babsent\b', l):
        return 'Absent'
    if re.search(r'\b(?:seen|noted|identified|present|found|observed|evident|are\s+also\s+seen|with)\b', l):
        return 'Present'
    return None


ARCH_MAP = [
    (r'micro-?papillary', 'Micropapillary'),
    (r'(?<!micro)(?<!micro-)papillary', 'Papillary'),
    (r'cribriform', 'Cribriform'),
    (r'comedo', 'Comedo'),
    (r'\bsolid\b', 'Solid'),
    (r'\bmixed\b', 'Mixed'),
    (r'\bflat\b|clinging', 'Flat'),
]


def parse_arch(v):
    t = tidy(v)
    l = t.lower()
    if re.match(r'not applicable', l):
        return ['Not applicable'], t, []
    if re.match(r'not identified|no dcis|none', l):
        return ['Not identified'], t, []
    found = []
    for rx, c in ARCH_MAP:
        m = re.search(rx, l)
        if m:
            found.append((m.start(), c))
    if not found:
        return None
    found.sort()
    cls = []
    for _, c in found:
        if c not in cls:
            cls.append(c)
    return cls, t, []


def parse_necrosis(v):
    t = tidy(v)
    l = t.lower()
    if re.match(r'not applicable', l):
        return 'Not applicable', t, []
    if re.match(r'not identified|not seen|no\b|none', l):
        return 'Not identified', t, []
    if re.match(r'absent|\(\d\)\s*none', l):
        return 'Absent', t, []
    if re.search(r'comedo|central|expansive', l):
        return 'Present (comedonecrosis)', t, []
    if re.search(r'punctate|focal|small foci|single cell', l):
        return 'Present (punctate)', t, []
    if re.match(r'present|yes|identified|seen', l):
        return 'Present (NOS)', t, []
    return None


def parse_nuclear_grade(v):
    t = tidy(v)
    l = t.lower()
    if re.match(r'not applicable', l):
        return 'Not applicable', t, []
    grades = []
    for m in re.finditer(r'grade\s*(iii|ii|i|[123])\b|\((\d)\)\s*(low|intermediate|high)|\b(low|intermediate|high)\b', l):
        if m.group(1):
            grades.append(ROMAN[m.group(1).upper()])
        elif m.group(3):
            grades.append(WORD_GRADE[m.group(3)])
        elif m.group(4):
            grades.append(WORD_GRADE[m.group(4)])
    if not grades:
        return None
    flags = []
    g = grades[0]
    if len(set(grades)) > 1 and re.search(r'\bto\b|-|~|/', l):
        g = max(grades)
        flags.append('ambiguous:range->higher(%s)' % t)
    elif len(set(grades)) > 1:
        flags.append('ambiguous:multiple_grades(%s)->first' % t)
    return GRADE_CLS[g], t, flags


def parse_focality(v):
    t = tidy(v)
    l = t.lower()
    if re.search(r'cannot be (?:assessed|determined|evaluated)', l):
        return 'Cannot be assessed', t, []
    if re.search(r'not applicable', l):
        return 'Not applicable', t, []
    if re.search(r'no residual|not identified', l):
        return 'Not identified', t, []
    if re.search(r'multiple|multifocal|multicentric|\btwo\b|\bthree\b|\(2\)|\b[2-9]\s+foci', l):
        return 'Multiple foci', t, []
    if re.search(r'single|unifocal|\bone\b|\(1\)\s*one', l):
        return 'Single focus', t, []
    return None


def parse_margin(v):
    t = tidy(v)
    l = t.lower()
    flags = []
    if not l:
        return None
    if re.search(r'cannot be (?:assessed|evaluated|determined)|not assessable', l) and not re.search(r'positive for|(?<!un)involved by', l):
        return 'Cannot be assessed', t, flags
    if re.match(r'not applicable', l):
        return 'Not applicable', t, flags
    neg_inv = re.search(r'\buninvolved\b|\bnot involved\b|free\b|negative|no tumor|clear', l)
    pos_inv = re.search(r'(?<!un)involved by|(?<!un)involved\b(?! by DCIS? \d)|positive\s+for|\bpositive\b|tumor on ink|on (?:the )?inked|transected|directly involved|ink(?:ed)? (?:on )?tumor|\(\+\)|margin positive', l)
    # 'Involved' must not be part of 'Uninvolved'
    if pos_inv:
        cls = 'Not free'
        if neg_inv:
            flags.append('mixed_margins->Not free')
        return cls, t, flags
    if neg_inv or re.search(r'\d\s*mm|\bcm\b', l):
        if re.search(r'<\s*1\s*mm|less than 1\s*mm|<\s*0\.\d\s*mm|\bclose\b', l):
            flags.append('close_margin(<1mm)')
        return 'Free', t, flags
    return None


def parse_skin_nipple(v, item):
    t = tidy(v)
    l = t.lower()
    if re.search(r'not\s+(?:received|submitted|sampled|included|present|identified in specimen)|no\s+(?:skin|nipple)\s+(?:is\s+)?(?:received|included)|\(1\)\s*not sampled', l):
        return 'Not included', t, []
    if re.match(r'not applicable', l):
        return 'Not applicable', t, []
    if 'paget' in l:
        return "Paget's disease", t, []
    if re.search(r'dermal lymph', l):
        return 'Dermal lymphatic', t, []
    if re.search(r'\b(?:free|uninvolved|not involved|unremarkable|no tumor|negative)\b|\(2\)\s*free', l):
        return 'Free', t, []
    if re.search(r'invad|involv|infiltrat|ulcerat|extension|\bpositive\b', l):
        if item == 'Nipple':
            if re.search(r'ductal carcinoma in situ|dcis', l) and not re.search(r'invasive', l):
                return 'DCIS', t, []
            return 'Invasive', t, []
        if re.search(r'epidermis|ulcerat', l):
            return 'Invaded (epidermis)', t, []
        return 'Invaded (dermis)', t, ['ambiguous:depth_not_stated->dermis'] if 'dermis' not in l else []
    return None


def parse_treatment(v):
    t = tidy(v)
    l = t.lower()
    if re.search(r'no known (?:presurgical|neoadjuvant)|no (?:presurgical|neoadjuvant) therapy', l):
        return 'Not applicable', t, ['CAP:No known presurgical therapy']
    if re.search(r'no residual (?:invasive )?(?:carcinoma|tumor)|complete (?:pathologic )?response|\bpcr\b', l):
        return 'Remarkable', t, ['CAP:No residual invasive carcinoma (complete response)']
    if re.search(r'no definite response|no (?:evidence of )?response', l):
        return 'Unremarkable', t, ['CAP:No definite response']
    if re.search(r'probable or definite response|definite response|partial response|probable response|response', l):
        return 'Fair', t, ['CAP:Probable or definite response (partial)']
    if re.match(r'not applicable', l):
        return 'Not applicable', t, []
    if re.search(r'not identified|cannot be assessed', l):
        return 'Not identified', t, []
    return None


def parse_simple_marker(v, marker):
    """E-cadherin / p63 / GATA3 / TRPS1 values from '(+)', '(loss)', 'positive', ..."""
    t = tidy(v)
    l = t.lower()
    if not l:
        return None
    flags = []
    if marker == 'p63':
        lo = re.search(r'\bloss\w*|\blost\b|\babsent\b|\bnegative\b|\babsence\b|\(\s*-\s*\)|^\(?\s*-(?:\s|$|\))|^-$|(?:^|[;,(]|\band)\s*-\s*(?:on|in)\b', l)
        pr = re.search(r'\b(?:preserved|intact|retained|present|highlight\w*|positive)\b|\(\s*\+\s*\)|^\+$|\+ on', l)
        fo = re.search(r'focal(?:ly)?\s*(?:loss|lost|\+|positive|preserved)|partial(?:ly)?\s*(?:loss|lost|\+|preserved)|discontinuous|patchy|mostly lost', l)
        if fo:
            return 'Focal loss', t, flags
        if lo and pr:
            # mixed description: invasive component decides (p63 is used to prove invasion)
            if re.search(r'(?:loss|lost|absen\w*|(?<![\w+])-)[^;,)]*(?:invasive|idc|carcinoma(?! in situ)|tumor)', l) or \
                    re.search(r'(?:invasive|idc)[^;,)]*(?:loss|lost|absent)', l):
                flags.append('mixed_components:invasive=Loss')
                return 'Loss', t, flags
            flags.append('ambiguous:mixed_loss_preserved')
            return 'Loss', t, flags
        if lo:
            return 'Loss', t, flags
        if pr:
            return 'Preserved', t, flags
        return None
    if marker == 'E-cadherin':
        pos_rx = r'\b(?:positive|intact|retained|preserved|membranous|expressed|present)\b|\(\s*\+\s*\)|^\+$|\+\s*(?:on|in)\b'
        neg_rx = r'\b(?:negative|loss|lost|absent)\b|\(\s*-\s*\)|^-$|(?:^|[;,(]|\band)\s*-\s*(?:on|in)\b'
        if re.search(r'focal(?:ly)?\s*(?:loss|lost|decreased|negative)|partial(?:ly)?\s*(?:loss|lost)', l):
            return 'Focal loss', t, flags
        p_m = re.search(pos_rx, l)
        n_m = re.search(neg_rx, l)
        if p_m and n_m:
            # mixed description: the invasive carcinoma decides
            inv_pos = re.search(r'(?:' + pos_rx + r')[^;)]{0,40}(?:invasive|idc|ductal carcinoma(?! in situ))', l)
            inv_neg = re.search(r'(?:' + neg_rx + r')[^;)]{0,40}(?:invasive|idc|lobular carcinoma(?! in situ))', l)
            if inv_pos and not inv_neg:
                return 'Positive', t, flags + ['mixed_components:invasive=Positive']
            if inv_neg and not inv_pos:
                return 'Negative', t, flags + ['mixed_components:invasive=Negative']
            if re.search(r'weak', l):
                return 'Reduced/Aberrant', t, flags + ['ambiguous:negative_or_weak']
            first = 'Positive' if p_m.start() < n_m.start() else 'Negative'
            return first, t, flags + ['ambiguous:mixed_positive_negative->first']
        if re.search(r'reduced|weak|aberrant|cytoplasmic|decreased|incomplete|fragmented', l):
            return 'Reduced/Aberrant', t, flags
        if re.search(r'equivocal', l):
            return 'Equivocal', t, flags
        if n_m:
            if re.search(r'patchy|faint|weak|focal', l):
                flags.append('ambiguous:negative_with_partial_staining')
            return 'Negative', t, flags
        if p_m:
            return 'Positive', t, flags
        return None
    # GATA3 / TRPS1
    if re.search(r'\b(?:negative|loss|lost)\b|\(\s*-\s*\)|^-$', l):
        return 'Negative', t, flags
    if re.search(r'\b(?:positive|diffuse|strong)\b|\(\s*\+\s*\)|^\+$|\+', l):
        if re.search(r'focal|weak|partial', l):
            flags.append('focal_or_weak_positive')
        return 'Positive', t, flags
    return None


def parse_tils(v):
    t = tidy(v)
    l = t.lower()
    flags = []
    if re.match(r'not applicable|not assessed|cannot', l):
        return 'Not applicable', t, flags
    if re.match(r'not identified|absent|none|no\b|nil', l):
        return 'Absent/Sparse', t, flags
    spec = re.search(r'(?:specify|\()\s*:?\s*([<>]=?)?\s*(\d{1,3})\s*%', l)
    m = re.search(r'(<=|>=|≦|≧|<|>|over|more than|less than)?\s*(\d{1,3})\s*%', l)
    if not m:
        if re.search(r'brisk|prominent|rich|dense|abundant', l):
            return 'Prominent/Rich', t, flags
        if re.search(r'mild|moderate|scattered|focal', l):
            return 'Mild/Moderate', t, flags
        if re.search(r'sparse|minimal|scant|rare', l):
            return 'Absent/Sparse', t, flags
        return None
    op = (m.group(1) or '').lower()
    val = float(spec.group(2)) if spec else float(m.group(2))
    if spec:
        # an explicit percentage: <=10% sparse, 11-49% mild/moderate, >=50% prominent
        flags.append('TILs_from_specified_value(%s%s%%)' % (spec.group(1) or '', spec.group(2)))
        if val == 0 and not spec.group(1):
            return 'Absent/Sparse', t, flags
        if val <= 10:
            flags.append('low_value(<=10%)_but_candidate_rule_<50%->Mild/Moderate')
    if not spec and op in ('<=', '≦'):
        flags.append('ambiguous:<=50%->Mild/Moderate')
        return 'Mild/Moderate', t, flags
    if not spec and op in ('<', 'less than'):
        if val <= 10:
            flags.append('low_value(<=10%)_but_candidate_rule_<50%->Mild/Moderate')
        return 'Mild/Moderate', t, flags
    if not spec and op in ('>=', '≧', '>', 'over', 'more than'):
        return 'Prominent/Rich', t, flags
    if val >= 50:
        return 'Prominent/Rich', t, flags
    return 'Mild/Moderate', t, flags


def parse_ln(v):
    """Lymph node status; fraction is positive/total."""
    t = tidy(v)
    l = t.lower()
    flags = []
    if re.search(r'cannot be (?:assessed|evaluated)', l):
        return 'Cannot be assessed', t, flags
    if re.match(r'not applicable|n/a\b|no (?:\w+ )?lymph nodes? (?:is |are |was |were )?(?:submitted|found|received|identified)|no submitted lymph node|no lymph node|no regional lymph node (?:is |are )?(?:received|submitted|found|identified)', l):
        return 'Not applicable', t, flags
    fr = re.findall(r'(\d+)\s*/\s*(\d+)', l)
    itc = re.search(r'isolated tumou?r cells?|\bitc\b|\(i\+\)', l)
    mm = re.findall(r'(\d+)\s*(?:macro|micro)-?metasta', l)
    if mm:
        n_mm = sum(int(x) for x in mm)
        tot = re.search(r'/\s*(\d+)', l)
        if itc:
            flags.append('isolated_tumor_cells(pN0(i+))')
        return ('Positive' if n_mm > 0 else 'Negative'), t, flags
    if fr:
        pos = sum(int(a) for a, b in fr)
        tot = sum(int(b) for a, b in fr)
        if pos > tot:
            flags.append('ambiguous:fraction_positive_gt_total')
        if itc:
            flags.append('isolated_tumor_cells(pN0(i+))')
        cls = 'Positive' if pos > 0 else 'Negative'
        if itc and re.search(r'only|isolated tumou?r cells? only', l) and not re.search(r'micrometast|macrometast|metastatic carcinoma', l):
            cls = 'Negative'
        qual_pos = re.search(r'(?<!un)involved|metasta(?!tic carcinoma \(0)', l) and not re.search(r'negative for metasta|no metasta|uninvolved', l)
        qual_neg = re.search(r'uninvolved|negative|unremarkable|no metasta|free', l)
        if cls == 'Positive' and qual_neg and not qual_pos:
            flags.append('conflict:fraction_vs_wording')
        if cls == 'Negative' and qual_pos and not qual_neg and not itc:
            flags.append('conflict:fraction_vs_wording')
        return cls, t, flags
    if itc:
        flags.append('isolated_tumor_cells(pN0(i+))')
        return 'Negative', t, flags
    if re.search(r'uninvolved|negative for (?:metasta|malignan|tumor)|no metasta|unremarkable|free of', l):
        return 'Negative', t, flags
    if re.search(r'(?<!un)involved|metasta|positive', l):
        return 'Positive', t, flags
    return None


PT_RX = re.compile(r'\b(y?r?[pP])T(is|x|X|0|1mi|1a|1b|1c|1|2|3|4a|4b|4c|4d|4)(?:\s*\((?:m|DCIS|LCIS|Paget|\d+)\))?', 0)
PN_RX = re.compile(r'(?:\b(y?r?p)|(?<=[0-9a-z)\]\s]))N(x|X|0\(i\+\)|0\(mol\+\)|0\(i-\)|0|1mi|1a|1b|1c|1|2a|2b|2|3a|3b|3c|3)(?:\s*\((sn|f)\))?', 0)
PM_RX = re.compile(r'\b(y?r?[pc])M(x|X|0\(i\+\)|0|1)\b')


def parse_stage(s):
    """Return dict(pT=(cls,txt), pN=(cls,txt), pM=(cls,txt), desc=set())"""
    out = {}
    desc = set()
    mt = PT_RX.search(s)
    if mt:
        pre = mt.group(1).lower()
        code = mt.group(2).replace('X', 'x')
        out['pT'] = (pre.replace('r', '') + 'T' + code, mt.group(0))
        if 'y' in pre:
            desc.add('y')
        if 'r' in pre:
            desc.add('r')
        if re.search(r'\(m\)|\(\d+\)', mt.group(0)):
            desc.add('m')
    mn = PN_RX.search(s, mt.end() if mt else 0)
    if mn:
        pre = (mn.group(1) or (mt.group(1) if mt else 'p')).lower().replace('r', '')
        code = mn.group(2).replace('X', 'x')
        out['pN'] = (pre + 'N' + code, mn.group(0))
        if mn.group(3) == 'sn':
            desc.add('sn')
    mm = PM_RX.search(s)
    if mm:
        out['pM'] = (mm.group(1).lower().replace('r', '').replace('y', '') + 'M' + mm.group(2).replace('X', 'x'), mm.group(0))
    out['desc'] = desc
    return out


def parse_descriptors(v):
    t = tidy(v)
    l = t.lower()
    if re.match(r'not applicable|none|nil|n\s*\(not applicable\)', l):
        return ['Not applicable'], t, []
    toks = []
    for m in re.finditer(r'(?:^|[\s,;(])(m|y|r|sn)\s*(?=\(|,|;|\.|$|\s(?:and|\())|multiple primary|post-?treatment|recurren|sentinel', l):
        g = m.group(1) if m.group(1) else m.group(0)
        g = g.strip()
        if g.startswith('multiple'):
            g = 'm'
        elif g.startswith('post'):
            g = 'y'
        elif g.startswith('recurren'):
            g = 'r'
        elif g.startswith('sentinel'):
            g = 'sn'
        if g in ('m', 'y', 'r', 'sn') and g not in toks:
            toks.append(g)
    if not toks:
        return None
    return toks, t, []


# ----------------------------------------------------------------------------
# Histologic type classification
# ----------------------------------------------------------------------------

def _r(s):
    s = s.replace('CARC', r'(?:adeno)?(?:carcinoma|carcinom\b|caricnoma|carincoma|carcioma|carcinonma|carcinma|carinoma)')
    s = s.replace('INV', r'(?:invasive|infiltrating|invasvie|infiltrative)')
    s = s.replace('DUCT', r'(?:ductal|duct|ducatl|dcutal)')
    s = s.replace(' ', r'[\s.]+')
    return re.compile(s, I)


# (pattern, class, rank)  rank: 6 invasive special type, 5 invasive NST, 4.5 carcinoma NOS,
#   4 microinvasive, 3 in situ, 2.5 metastatic (node / other site), 2 atypical / uncertain,
#   1 benign, 0 negative, -1 non-diagnostic.  Highest rank wins, ties -> first mention.
TYPE_RULES = [
    (_r(r'metaplastic CARC|squamous cell CARC|CARC with squamous differentiation|spindle cell CARC'), 'Metaplastic carcinoma', 6),
    (_r(r'INV (?:pleomorphic )?lobular CARC|(?<!in\x20situ\x20)lobular CARC(?! in situ)(?![\s.]*\(?lcis)'), 'Invasive lobular carcinoma', 6),
    (_r(r'INV micro-?papil+ary(?: CARC)?|micro-?papil+ary CARC(?! in situ)'), 'Invasive micropapillary carcinoma', 6),
    (_r(r'mucinous cystadenocarcinoma'), 'Mucinous cystadenocarcinoma', 6),
    (_r(r'mucinous (?:\(colloid\) )?CARC|colloid CARC|INV mucinous|pure mucinous'), 'Mucinous carcinoma', 6),
    (_r(r'tubular CARC'), 'Tubular carcinoma', 6),
    (_r(r'(?:INV )?cribriform CARC(?! in situ)'), 'Cribriform carcinoma', 6),
    (_r(r'encapsulated papillary CARC'), 'Encapsulated papillary carcinoma', 6),
    (_r(r'solid papillary CARC'), 'Solid papillary carcinoma (in situ and invasive)', 6),
    (_r(r'INV papillary CARC'), 'Invasive papillary carcinoma', 6),
    (_r(r'(?:CARC with apocrine differentiation|(?:INV )?apocrine CARC)(?! in situ)'), 'Carcinoma with apocrine differentiation', 6),
    (_r(r'adenoid cystic CARC'), 'Adenoid cystic carcinoma', 6),
    (_r(r'secretory CARC'), 'Secretory carcinoma', 6),
    (_r(r'acinic cell CARC'), 'Acinic cell carcinoma', 6),
    (_r(r'mucoepidermoid CARC'), 'Mucoepidermoid carcinoma', 6),
    (_r(r'polymorphous adenocarcinoma'), 'Polymorphous adenocarcinoma', 6),
    (_r(r'tall cell CARC'), 'Tall cell carcinoma with reversed polarity', 6),
    (_r(r'neuroendocrine CARC|small cell (?:neuroendocrine )?CARC'), 'Neuroendocrine carcinoma', 6),
    (_r(r'neuroendocrine tumou?r'), 'Neuroendocrine tumour', 6),
    (_r(r'malignant adenomyoepithelioma'), 'Malignant adenomyoepithelioma', 6),
    (_r(r'malignant phyllodes'), 'Phyllodes tumor', 6),
    (_r(r'signet[\s.-]+ring cell CARC|lipid[\s.-]+rich CARC|glycogen[\s.-]+rich|sarcoma\b|lymphoma\b|melanoma\b'), 'Others', 6),
    (_r(r'medullary CARC'), 'Invasive breast carcinoma of no special type', 5),
    (_r(r'INV (?:breast )?(?:CARC|DUCT CARC)|INV (?:\w+ ){0,2}DUCT CARC|INV DUCT|\bIDC\b|CARC,? (?:of )?no special type|CARC NST\b'
        r'|(?<!in\x20situ\x20)DUCT CARC(?! in situ)(?![\s.]*\(?dcis)|INV CARC'), 'Invasive breast carcinoma of no special type', 5),
    (_r(r'(?<!in\x20situ\x20)(?<!papillary\x20)(?<!\w)(?:CARC)(?! in situ)(?!\s*\(?(?:dcis|cis))'), 'Carcinoma, NOS', 4.5),
    (_r(r'papillary CARC(?! in situ)'), 'Papillary carcinoma, NOS', 4.5),
    (_r(r'micro-?invasi(?:ve|on)'), 'Microinvasive carcinoma', 4),
    (_r(r'papillary (?:DUCT )?CARC in situ|papillary dcis|intraductal papillary CARC'), 'Papillary ductal carcinoma in situ', 3),
    (_r(r'DUCT CARC in situ|\bDCIS\b|intraductal CARC|CARC in situ,? (?:ductal|\w+ grade)'), 'Ductal carcinoma in situ', 3),
    (_r(r'lobular CARC in situ|\bLCIS\b|lobular neoplasia'), 'Lobular carcinoma in situ', 3),
    (_r(r'(?<!lobular\x20)(?<!ductal\x20)CARC in situ'), 'Carcinoma in situ, NOS', 3),
    (_r(r'metasta\w* (?:\w+ ){0,3}?(?:CARC|tumou?r)|(?:CARC|tumou?r),? metastatic'), 'Metastatic carcinoma', 2.5),
    (_r(r'atypical DUCT (?:epithelial )?hyperplasia|atypical intraductal (?:epithelial )?hyperplasia|\bADH\b'), 'Atypical ductal hyperplasia', 2),
    (_r(r'atypical lobular hyperplasia|\bALH\b'), 'Atypical lobular hyperplasia', 2),
    (_r(r'(?:intraductal )?papill(?:oma|ary neoplasm|ary lesion) with (?:focal )?atypi|atypical (?:intraductal )?papilloma'), 'Intraductal papilloma with atypia', 2),
    (_r(r'borderline phyllodes'), 'Phyllodes tumor', 2),
    (_r(r'flat epithelial atypia|columnar cell (?:lesion|change|hyperplasia)|\bFEA\b'), 'Columnar cell lesions, including flat epithelial atypia', 2),
    (_r(r'suspicious (?:for|of) (?:malignancy|CARC)|atypical (?:epithelial )?cells|atypical (?:DUCT )?proliferat|in favor of malignan|atypical hyperplasia|\batypia\b'
        r'|(?:spindle cell|biphasic|epithelioid) (?:\w+ )?(?:neoplasm|tumou?r|lesion)'), 'Suspicious / atypical, not further classified', 2),
    (_r(r'phyllodes'), 'Phyllodes tumor', 1),
    (_r(r'(?:intraductal )?papilloma|intraductal papillary neoplasm|papillary neoplasm'), 'Intraductal papilloma', 1),
    (_r(r'radial scar|complex sclerosing'), 'Radial scar / complex sclerosing lesion', 1),
    (_r(r'sclerosing adenosis'), 'Sclerosing adenosis', 1),
    (_r(r'apocrine adenosis|apocrine adenoma'), 'Apocrine adenosis and adenoma', 1),
    (_r(r'microglandular adenosis'), 'Microglandular adenosis', 1),
    (_r(r'tubular adenoma'), 'Tubular adenoma', 1),
    (_r(r'lactating adenoma'), 'Lactating adenoma', 1),
    (_r(r'DUCT adenoma'), 'Ductal adenoma', 1),
    (_r(r'pleomorphic adenoma'), 'Pleomorphic adenoma', 1),
    (_r(r'(?<!malignant\x20)adenomyoepithelioma'), 'Adenomyoepithelioma', 1),
    (_r(r'usual DUCT hyperplasia|\bUDH\b|(?<!atypical\x20)(?<!atypical\x20)(?:intra)?DUCT hyperplasia'), 'Usual ductal hyperplasia', 1),
    (_r(r'fibroadenoma'), 'Fibroadenoma', 1),
    (_r(r'fibroepithelial (?:lesion|tumou?r|neoplasm)'), 'Fibroepithelial lesion', 1),
    (_r(r'fibrocystic'), 'Fibrocystic change', 1),
    (_r(r'\badenosis\b'), 'Adenosis', 1),
    (_r(r'insufficient for diagnosis|no pathological diagnosis|inadequate (?:for|specimen)|non-?diagnostic'), 'Others', -1),
]

NEG_TYPE_RX = _r(r'(?:negative|free) (?:for|of) (?:residual )?(?:\w+ ){0,3}?(?:malignan\w*|CARC|tumou?r|metasta\w*)'
                 r'|no (?:evidence of )?(?:residual )?(?:\w+ ){0,2}?(?:malignan\w*|CARC|tumou?r)(?: (?:is|are) (?:seen|noted|identified|found))?'
                 r'|without (?:\w+ ){0,2}?(?:CARC|malignan\w*|invasion)'
                 r'|(?:rule out|r/o) (?:\w+ ){0,3}')
# 'with (focal) mucinous features' etc. describe an NST carcinoma, not a special type (WHO: special type needs >90%)
FEATURE_RX = _r(r'with (?:focal |prominent |extensive )?(mucinous|micro-?papil+ary|lobular|papillary|neuroendocrine|signet[\s.-]+ring|medullary|cribriform|tubular|apocrine|clear cell)'
                r'(?: \w+)?[\s.]+(?:features?|differentiation|component|pattern)|(?:focal )?extracellular mucin')
SUSP_INV_RX = _r(r'(?:suspicious|suspecious|suspected|questionable|possible|cannot be excluded|equivocal) (?:\w+ ){0,4}?(?:micro-?)?invasi\w*(?: (?:\w+ ){0,2}?CARC)?'
                 r'|(?:micro-?)?invasi\w* (?:\w+ ){0,2}?cannot be (?:excluded|ruled out)')
METASTATIC_RX = _r(r'metasta\w* (?:\w+ ){0,3}?(?:CARC|tumou?r)|(?:\w+ )?(?:CARC|tumou?r),? metastatic')
UNREMARK_RX = _r(r'\bunremarkable\b|benign breast tissue|no (?:significant|remarkable) (?:pathologic|change)')
NEG_MAL_RX = _r(r'negative for malignan|no (?:evidence of )?malignan|benign\b|negative for (?:residual )?(?:\w+ ){0,3}CARC')


def classify_type(text):
    """Return (cls, rank, (s,e) of matched phrase relative to text, hits, flags) or None."""
    flags = []
    masked = text
    for rx, tag in ((NEG_TYPE_RX, None), (SUSP_INV_RX, 'suspicious_invasion_not_counted'), (FEATURE_RX, 'NST_with_special_features')):
        for m in rx.finditer(masked):
            if tag == 'NST_with_special_features' and m.group(1) and m.group(1).lower() == 'apocrine' and \
                    re.search(r'carcinoma[\s.]+with[\s.]+apocrine', text[max(0, m.start() - 12):m.end()], I):
                continue
            masked = masked[:m.start()] + ' ' * (m.end() - m.start()) + masked[m.end():]
            if tag:
                flags.append('%s(%s)' % (tag, tidy(m.group(0))))
    hits = []
    # metastatic tumour phrases describe one lesion: take them out before matching the primary types
    for m in METASTATIC_RX.finditer(masked):
        hits.append((2.5, -m.start(), 'Metastatic carcinoma', m.start(), m.end()))
        masked = masked[:m.start()] + ' ' * (m.end() - m.start()) + masked[m.end():]
    for rx, cls, rank in TYPE_RULES:
        if cls == 'Metastatic carcinoma':
            continue
        for m in rx.finditer(masked):
            hits.append((rank, -m.start(), cls, m.start(), m.end()))
    if hits:
        hits.sort(key=lambda h: (-h[0], -h[1]))
        best = hits[0]
        # several invasive components: the first-mentioned one is the main type, except that a generic
        # 'invasive carcinoma' phrase overlapping a specific one ('... with apocrine differentiation') yields
        inv = [h for h in hits if h[0] >= 5]
        inv = [h for h in inv if not (h[0] == 5 and any(k[0] == 6 and not (h[4] <= k[3] or h[3] >= k[4]) for k in inv))]
        if inv:
            inv.sort(key=lambda h: -h[1])
            best = inv[0]
            if len(set(h[2] for h in inv)) > 1 and re.search(r'\bmixed\b', masked, I):
                flags.append('mixed_type->first_mentioned')
        # the generic carcinoma / NOS patterns overlap the specific ones; drop them when a specific hit covers them
        return best[2], best[0], (best[3], best[4]), hits, flags
    if NEG_MAL_RX.search(text):
        m = NEG_MAL_RX.search(text)
        return 'Negative for malignancy', 0, (m.start(), m.end()), [], flags
    if UNREMARK_RX.search(text):
        m = UNREMARK_RX.search(text)
        return 'Unremarkable', 0, (m.start(), m.end()), [], flags
    return None


def type_flags(ct):
    """Flags of a classify_type result: other invasive types mentioned in non-overlapping text."""
    cls, rank, sp, hits, flags = ct
    flags = list(flags)
    inv = sorted([h for h in hits if h[0] >= 5], key=lambda h: (-h[0], -h[1]))
    kept = []
    for h in inv:
        if any(not (h[4] <= k[3] or h[3] >= k[4]) for k in kept):
            continue
        kept.append(h)
    if len(set(h[2] for h in kept)) > 1:
        flags.append('multiple_invasive_types_mentioned(%s)' % '|'.join(sorted(set(h[2] for h in kept))))
    return flags


# ----------------------------------------------------------------------------
# procedure / report type
# ----------------------------------------------------------------------------

PROC_RULES = [
    (r'vacuum[\s.-]+a(?:s)?sisted[\s.]+(?:breast[\s.]+)?excision(?:al)?(?:[\s.]+biops(?:y|ies))?', 'vacuum assisted excision', 'Biopsy'),
    (r'(?:vacuum[\s.-]+a(?:s)?sisted[\s.]+)?core[\s.]+(?:needle[\s.]+)?biops\w*|needle[\s.]+biops\w*|\bu?CNB\b|sono-?guided[\s.]+(?:core[\s.]+)?biops\w*', 'core needle biopsy', 'Biopsy'),
    (r'vacuum[\s.-]+a(?:s)?sisted|mammotome|\bVAB\b|encor', 'vacuum assisted biopsy', 'Biopsy'),
    (r'excisional[\s.]+biops|excision[\s.]+biops', 'excisional biopsy', 'Surgical'),
    (r'\bre-?excision', 're-excision', 'Surgical'),
    (r'wide[\s.]+excision', 'wide excision', 'Surgical'),
    (r'nipple[\s.-]+sparing[\s.]+mastectomy', 'nipple-sparing mastectomy', 'Surgical'),
    (r'skin[\s.-]+sparing[\s.]+mastectomy', 'skin-sparing mastectomy', 'Surgical'),
    (r'subcutaneous[\s.]+mastectomy', 'subcutaneous mastectomy', 'Surgical'),
    (r'modified[\s.]+radical[\s.]+mastectomy|\bMRM\b', 'modified radical mastectomy', 'Surgical'),
    (r'(?:simple|total)[\s.]+mastectomy', 'total mastectomy', 'Surgical'),
    (r'partial[\s.]+mastectomy|breast[\s.]+conserving|segmentectomy|quadrantectomy', 'partial mastectomy', 'Surgical'),
    (r'(?<!partial )(?<!sparing )(?<!radical )(?<!simple )(?<!total )(?<!subcutaneous )mastectomy', 'mastectomy', 'Surgical'),
    (r'lumpectomy', 'lumpectomy', 'Surgical'),
    (r'(?<!re-)(?<!re)(?<!wide )excision(?![\s.]+biops)', 'excision', 'Surgical'),
    (r'sentinel[\s.]+(?:lymph[\s.]+node[\s.]+)?biops|\bSLNB\b|sentinel', 'sentinel lymph node biopsy', 'Surgical'),
    (r'dissection', 'lymph node dissection', 'Surgical'),
    (r'\bresection\b', 'resection', 'Surgical'),
    (r'\bbiops(?:y|ies)\b', 'biopsy', 'Biopsy'),
]
PROC_RULES = [(re.compile(a, I), b, c) for a, b, c in PROC_RULES]


def procedures_of(header):
    found = []
    taken = []
    for rx, name, rt in PROC_RULES:
        for m in rx.finditer(header):
            if any(not (m.end() <= s or m.start() >= e) for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            found.append((m.start(), name, rt))
    found.sort()
    return [(n, rt) for _, n, rt in found]


def is_ln_header(h):
    if re.search(r'lymph[\s.]+nodes?|sentinel|\bSLNB?\b|\bLN\b|non-?sentinel', h, I):
        return not re.search(r'intramammary', h, I)
    if re.search(r'axilla(?:ry)?[\s.,]+(?:\w+[\s.,]+){0,3}(?:soft[\s.]+tissue|content|fat|dissection|tissue|level)', h, I) or re.match(r'\W*axilla', h, I):
        return True
    return False


def is_breast_header(h):
    if is_ln_header(h):
        return False
    return bool(re.search(r'breast|nipple|mastectomy|lumpectomy|margin|mammary|tumou?r|lesion|mass|excision|cavity', h, I))


# ----------------------------------------------------------------------------
# Decomposer
# ----------------------------------------------------------------------------

class CaseCtx(object):
    def __init__(self, case):
        self.case = case
        self.raw = case.get('report_raw_content') or ''
        self.norm = norm_text(self.raw)
        self.work = self.norm              # masked copy (boilerplate -> spaces), same length
        self.findings = []
        self.case_flags = []
        self.order = 0

    def mask(self, s, e):
        self.work = self.work[:s] + ' ' * (e - s) + self.work[e:]

    def add(self, item, cls, txt, span, block=None, target=None, flags=None):
        if span is None:
            return
        s, e = strip_span(self.norm, span[0], span[1])
        if e <= s:
            return
        self.order += 1
        self.findings.append(Finding(item, cls, txt, (s, e), block, target, flags, self.order))

    def has(self, item):
        return any(f.item == item for f in self.findings)


def sentences(text, s0, e0):
    """Yield (s,e) sentence spans inside [s0,e0) of text."""
    seg = text[s0:e0]
    pos = 0
    for m in re.finditer(r'\.{2,}|(?<=\.)\s+(?=[A-Z\-(])|(?<=[;])\s+', seg):
        if m.start() > pos:
            yield s0 + pos, s0 + m.start()
        pos = m.end()
    if pos < len(seg):
        yield s0 + pos, e0


def find_block_letters(s):
    m = re.search(r'(?:section|slide|block)s?\s*\(?s?\)?\s*([A-Z][0-9]{0,2}(?:\s*(?:-|,|and|&)\s*[A-Z][0-9]{0,2})*)\b', s)
    if m:
        letters = re.split(r'\s*(?:,|and|&)\s*', m.group(1))
        return ','.join(x.replace(' ', '') for x in letters if x)
    return None


# ------------------------------- VGHTC --------------------------------------

VG_HEADERS = ['Pathologic diagnosis', 'Ancillary study for diagnosis', 'Prognostic and predictive factors?',
              'Gross description', 'Microscopic description', 'Note', 'Comments?']

VG_LABELS = [
    (r'Estrogen[\s.]+receptor|ER[\s.]+status', 'ER'),
    (r'Progesterone[\s.]+receptor|PR[\s.]+status', 'PR'),
    (r'Her-?2/?-?neu[\s.]+status|HER-?2[\s.]+status', 'HER2'),
    (r'Ki-?67[\s.]+label+ing[\s.]+index', 'KI67'),
    (r'Angioly?m?phatic[\s.]+permeation|Lymphovascular[\s.]+invasion', 'ALP'),
    (r'Microcalcifications?', 'MC'),
    (r'Perineural[\s.]+invasion', 'PNI'),
    (r'Architectural[\s.]+pattern[\s.]+of[\s.]+DCIS', 'ARCH'),
    (r'Necrosis[\s.]+of[\s.]+DCIS', 'NEC'),
    (r'Nuclear[\s.]+grade[\s.]+of[\s.]+DCIS', 'NG'),
    (r'Extensive[\s.]+intraduc?a?tal[\s.]+component', 'EIC'),
    (r'Extranodal[\s.]+(?:involvement|extension)', 'ENE'),
    (r'Tumor[\s.]+focality', 'FOC'),
    (r'Margins?|Surgical[\s.]+margins?', 'MAR'),
    (r'Lymph[\s.]+node[\s.]+status(?:[\s.]*\([^)]*\)?)?', 'LN'),
    (r'Pathological[\s.]+TNM[\s.]+stage', 'TNM'),
    (r'pT[\s.]+Category', 'PT'),
    (r'pN[\s.]+Category', 'PN'),
    (r'pM[\s.]+Category(?:[\s.]*\([^)]*\))?', 'PM'),
    (r'Treatment[\s.]+effect(?:[\s.]*\([^)]*\))?', 'TX'),
    (r'TNM[\s.]+descriptors?', 'DESC'),
    (r'Histologic[\s.]+Type', 'TYPE'),
    (r'Histologic[\s.]+Grade', 'GRADE'),
    (r'(?:The[\s.]+)?largest[\s.]+size[\s.]*of[^:]{0,80}|Size[\s.]+of[\s.]+largest[^:]{0,80}', 'SIZE'),
    (r'Additional[\s.]+findings?', 'ADD'),
]
VG_LABEL_RX = re.compile(r'(?:(?<=\s)|^)(\d{1,2})\.\s*(' + '|'.join('(?:%s)' % a for a, _ in VG_LABELS) + r')', I)


def vg_label_key(label):
    for a, k in VG_LABELS:
        if re.match(r'(?:%s)$' % a, label.strip(), I):
            return k
    for a, k in VG_LABELS:
        if re.match(a, label.strip(), I):
            return k
    return None


def vg_sections(ctx):
    raw_lines = ctx.raw.split('\n')
    present = []
    for l in raw_lines:
        m = re.match(r'^[\s"\']*(%s)\s*:\s*$' % '|'.join(VG_HEADERS), l, I)
        if m:
            present.append(m.group(1))
    secs = []
    pos = 0
    for name in present:
        m = re.compile(r'(?<![A-Za-z])' + re.escape(name) + r'\s*:', I).search(ctx.norm, pos)
        if not m:
            continue
        secs.append([name.lower(), m.start(), m.end()])
        pos = m.end()
    out = {}
    for i, (name, s, b) in enumerate(secs):
        e = secs[i + 1][1] if i + 1 < len(secs) else len(ctx.norm)
        key = 'prognostic' if name.startswith('prognostic') else name.split()[0]
        out.setdefault(key, []).append((b, e))
    if 'pathologic' not in out and secs and secs[0][1] > 0 and re.search(r'-{2,}', ctx.norm[:secs[0][1]]):
        # report without the 'Pathologic diagnosis:' header: the leading text is the diagnosis
        out['pathologic'] = [(0, secs[0][1])]
        ctx.case_flags.append('pathologic_diagnosis_header_missing(leading_text_used)')
    return out


def split_targets(text, s0, e0, allow=True):
    """Split '(1) Left breast: X (2) Right breast: Y' into [(target, s, e)]; else [(None, s0, e0)]."""
    seg = text[s0:e0]
    ms = list(re.finditer(r'\((\d)\)\s*((?:In[\s.]+the[\s.]+|For[\s.]+)?[A-Za-z][A-Za-z ,\'/-]{0,40}?)\s*:', seg))
    if not allow or len(ms) < 1:
        return [(None, s0, e0)]
    out = []
    for i, m in enumerate(ms):
        e = ms[i + 1].start() if i + 1 < len(ms) else len(seg)
        out.append((tidy(m.group(2)), s0 + m.end(), s0 + e, s0 + m.start()))
    # leading text before (1) (e.g. a common statement)
    lead = seg[:ms[0].start()].strip(' .:')
    res = [(t, s, e) for t, s, e, _ in out]
    if lead and len(lead) > 3:
        res.insert(0, ('__lead__', s0, s0 + ms[0].start()))
    return res


def vg_specimens(ctx, s0, e0):
    """Split pathologic diagnosis into specimens: [(header, hs, he, bs, be)]"""
    seg = ctx.norm[s0:e0]
    starts = [m for m in re.finditer(r'(?:^|(?<=\s))(\d{1,2})\.\s+(?=[A-Z0-9"\'](?:(?!-{2,}|\s\d{1,2}\.\s+[A-Z0-9"\']).){0,200}?-{2,})', seg)]
    spans = []
    if starts:
        for i, m in enumerate(starts):
            e = starts[i + 1].start() if i + 1 < len(starts) else len(seg)
            spans.append((m.start(), e))
    else:
        spans.append((0, len(seg)))
    out = []
    for s, e in spans:
        part = seg[s:e]
        d = re.search(r'-{2,}', part)
        if not d:
            out.append(('', s0 + s, s0 + s, s0 + s, s0 + e, None))
            continue
        hs = s0 + s
        mnum = re.match(r'^(\d{1,2})\.\s*', part)
        h = re.sub(r'^\d{1,2}\.\s*', '', part[:d.start()]).strip()
        out.append((h, hs, s0 + s + d.start(), s0 + s + d.end(), s0 + e, mnum.group(1) if mnum else None))
    return out


def components(text, s0, e0):
    """Split a diagnosis body 'a. X b. Y' into component spans."""
    seg = text[s0:e0]
    ms = list(re.finditer(r'(?:^|(?<=\s))([a-h])\.\s+(?=[A-Z])', seg))
    if len(ms) < 2:
        return [(None, s0, e0)]
    out = []
    lead = seg[:ms[0].start()].strip()
    if lead:
        out.append((None, s0, s0 + ms[0].start()))
    for i, m in enumerate(ms):
        e = ms[i + 1].start() if i + 1 < len(ms) else len(seg)
        out.append((m.group(1), s0 + m.start(), s0 + e))
    return out


def vg_decompose(ctx):
    secs = vg_sections(ctx)
    for s, e in secs.get('note', []):
        ctx.mask(s, e)
    n = ctx.norm
    # ---------------- specimens / report type ----------------
    # several blocks: a block introduced by 'Revised diagnosis' / 'Erratum' / 'Addendum' /
    # 'Clinical request' supersedes the same specimen number / the same prognostic item of the
    # original report.  Authoritative blocks are processed first.
    def authority(s):
        m = re.search(r'(Revised[\s.]+diagnosis|Erratum|Addendum|Clinical[\s.]+request|Correct(?:ed|ion))[^.]{0,90}$', n[max(0, s - 260):s], I)
        return m.group(1).split()[0].lower() if m else None
    revised = any(authority(s) for key in ('pathologic', 'prognostic') for s, e in secs.get(key, []))
    specs = []
    seen_num = set()
    for si, (s, e) in sorted(enumerate(secs.get('pathologic', [])), key=lambda x: (authority(x[1][0]) is None, x[0])):
        for sp in vg_specimens(ctx, s, e):
            if revised and sp[5] and sp[5] in seen_num:
                ctx.case_flags.append('specimen_%s_superseded_by_%s_block' % (sp[5], 'revised/erratum'))
                continue
            if sp[5]:
                seen_num.add(sp[5])
            specs.append(sp[:5])
    procs = []
    for h, hs, he, bs, be in specs:
        procs += procedures_of(h)
    ctx.procs = procs
    ln_specs = [sp for sp in specs if is_ln_header(sp[0])]
    breast_specs = [sp for sp in specs if is_breast_header(sp[0])]
    if not breast_specs:
        # header without organ word (e.g. 'Left, 2 o'clock, sono-guided biopsy') -> treat as breast
        breast_specs = [sp for sp in specs if sp not in ln_specs]
    ctx.ln_only = not breast_specs and bool(ln_specs)

    # ---------------- prognostic items ----------------
    prog_items = []
    keys_prev = set()
    for s, e in sorted(secs.get('prognostic', []), key=lambda x: (authority(x[0]) is None, x[0])):
        seg = n[s:e]
        keys_here = set()
        if authority(s):
            ctx.case_flags.append('prognostic_block_from_%s_takes_priority' % authority(s))
        # optional sub-headers 'For left breast tumor:'
        ms = list(VG_LABEL_RX.finditer(seg))
        # sub-headers: 'For left breast tumor:', '##For right breast##', '[Left breast]', '(For left breast tumor)'
        subs = [(m.start(), tidy(m.group(1))) for m in re.finditer(
            r'(?:#+\s*|\[\s*|\(\s*)?(?<![A-Za-z])(?:For\s+)?((?:left|right|bilateral)\s+breast(?:\s+tumou?r)?|distant\s+metastasis|local\s+recurrence)\s*(?:#+|\]|\)|:)\s*(?=\d{1,2}\.\s)', seg, I)]
        for i, m in enumerate(ms):
            ie = ms[i + 1].start() if i + 1 < len(ms) else len(seg)
            nxt_sub = [ps for ps, _ in subs if m.start() < ps < ie]
            if nxt_sub:
                ie = nxt_sub[0]
            key = vg_label_key(m.group(2))
            vs = m.end()
            c = seg.find(':', m.end() - 1, min(ie, m.end() + 60))
            if c >= 0 and c >= m.end() - 1 and key not in ('PT', 'PN', 'PM'):
                vs = c + 1
            if revised and key in keys_prev:
                # item already given by an earlier (revised) prognostic block
                continue
            sub = None
            for ps, name in subs:
                if ps < m.start():
                    sub = name
            if sub is None:
                keys_here.add(key)
            prog_items.append((key, s + m.start(), s + vs, s + ie, tidy(m.group(2)), sub))
        keys_prev |= keys_here
    keys_seen = set(k for k, *_ in prog_items)

    ctx.deferred_grade = []
    for key, is_, vs, ie, label, sub in prog_items:
        allow_split = key not in ('PT', 'PN', 'PM')
        targets = split_targets(n, vs, ie, allow=allow_split)
        if key == 'TX':
            vg_treatment(ctx, n, is_, vs, ie, sub)
            continue
        if key == 'MAR':
            vg_margins(ctx, n, is_, vs, ie, sub)
            continue
        for tgt, ts, te in targets:
            if tgt == '__lead__':
                # a common statement before (1)(2): only use when it carries a value by itself
                if key in ('PM', 'DESC') or len(targets) == 1:
                    tgt = None
                else:
                    continue
            if sub:
                tgt = sub if tgt is None else '%s / %s' % (sub, tgt)
            raw_span = (is_, ie) if len(targets) == 1 else (ts - 0, te)
            val = n[ts:te]
            vg_prog_value(ctx, key, val, raw_span, tgt, label, ts, te)

    # ---------------- diagnosis-derived items ----------------
    vg_diagnosis(ctx, breast_specs or ln_specs, ln_specs, keys_seen)
    n_diag_grades = sum(1 for f in ctx.findings if f.item == 'Histologic_Grade')
    n_diag_subs = sum(1 for f in ctx.findings if f.item in NOTT_RX)
    for val, raw_span, tgt in ctx.deferred_grade:
        if n_diag_grades == 0:
            vg_grade_text(ctx, val, raw_span, tgt, source='prognostic_field')
        elif n_diag_subs == 0:
            # diagnosis gives the grade only: take the Nottingham subscores from the prognostic field
            vg_grade_text(ctx, val, raw_span, tgt, source='prognostic_field', subs_only=True)
    if ctx.ln_only and not ctx.has('Histologic_Type'):
        for h, hs, he, bs, be in ln_specs:
            ct = classify_type(ctx.work[bs:be])
            if ct:
                ctx.add('Histologic_Type', ct[0], tidy(n[bs:be])[:300], (bs, be), None, h,
                        ['source:pathologic_diagnosis', 'source:lymph_node_specimen(no_breast_specimen)'] + type_flags(ct))
    # ---------------- ancillary IHC ----------------
    for s, e in secs.get('ancillary', []):
        ihc_markers(ctx, s, e, vg=True)
    for key in ('microscopic', 'comment', 'comments'):
        for s, e in secs.get(key, []):
            ihc_markers(ctx, s, e, vg=True, free_only=True)
    # ---------------- free-text items not in prognostic list ----------------
    free_secs = secs.get('pathologic', []) + secs.get('microscopic', []) + secs.get('comment', []) + secs.get('comments', [])
    if 'PNI' not in keys_seen:
        free_tristate(ctx, free_secs, 'Perineural_invasion', r'perineural[\s.]+invasion')
    if 'ALP' not in keys_seen:
        free_tristate(ctx, free_secs, 'Angiolymphatic_permeation', r'(?:angio)?lympho?vascular[\s.]+(?:invasion|permeation)|angiolymphatic[\s.]+(?:invasion|permeation)')
    if 'MC' not in keys_seen:
        free_calcification(ctx, free_secs)
    vg_skin_nipple(ctx, secs, breast_specs)
    if not secs.get('pathologic'):
        ctx.case_flags.append('no_pathologic_diagnosis_section')


def vg_prog_value(ctx, key, val, raw_span, tgt, label, ts, te):
    n = ctx.norm
    block = find_block_letters(n[raw_span[0]:raw_span[1]])
    r = None
    item = None
    if key == 'ER':
        item, r = 'ER_status', parse_hormone(val)
    elif key == 'PR':
        item, r = 'PR_status', parse_hormone(val)
    elif key == 'HER2':
        item, r = 'Her-2/neu_status', parse_her2(val)
    elif key == 'KI67':
        item, r = 'Ki-67_labeling_index', parse_ki67(val)
    elif key == 'ALP':
        item, r = 'Angiolymphatic_permeation', parse_tristate(val)
    elif key == 'MC':
        item, r = 'Microcalcification', parse_tristate(val)
    elif key == 'PNI':
        item, r = 'Perineural_invasion', parse_tristate(val)
    elif key == 'ARCH':
        item, r = 'Architectural_pattern_of_DCIS', parse_arch(val)
    elif key == 'NEC':
        item, r = 'Necrosis_of_DCIS', parse_necrosis(val)
    elif key == 'NG':
        item, r = 'Nuclear_grade_of_DCIS', parse_nuclear_grade(val)
        if r is None and re.match(r'\s*not\s+identified|\s*no\s+dcis', val, I):
            r = ('Not applicable', tidy(val), ['no_DCIS'])
    elif key == 'EIC':
        item, r = 'Extensive_intraductal_component', parse_tristate(val)
    elif key == 'ENE':
        item, r = 'Extranodal_involvement', parse_tristate(val)
    elif key == 'FOC':
        item, r = 'Tumor_focality', parse_focality(val)
    elif key == 'LN':
        item, r = 'Lymph_node_status', parse_ln(val)
    elif key == 'TNM':
        vg_stage(ctx, val, raw_span, tgt)
        return
    elif key in ('PT', 'PN', 'PM'):
        st = parse_stage(val)
        k = {'PT': 'pT', 'PN': 'pN', 'PM': 'pM'}[key]
        item = {'PT': 'pT_Category', 'PN': 'pN_Category', 'PM': 'pM_Category'}[key]
        if k in st:
            # several '(1) pT2 (2) pT1c' inside one item
            codes = re.findall(r'\((\d)\)\s*(y?p[TNM][0-9a-zA-Z()+\-]*)', val)
            if len(codes) > 1:
                for num, code in codes:
                    st2 = parse_stage(code)
                    if k in st2:
                        m = re.search(re.escape(code), n[ts:te])
                        sp = (ts + m.start(), ts + m.end()) if m else raw_span
                        ctx.add(item, st2[k][0], st2[k][1], sp, block, 'tumor (%s)' % num, ['explicit_category_field'])
                return
            r = (st[k][0], st[k][1], ['explicit_category_field'])
        elif re.search(r'not applicable|cannot be determined|not assessed|required only', val, I):
            r = ('Not applicable', tidy(val), [])
    elif key == 'DESC':
        item, r = 'TNM_descriptors', parse_descriptors(val)
    elif key == 'TYPE':
        item = 'Histologic_Type'
        ct = classify_type(val)
        if ct:
            r = (ct[0], tidy(val), ['source:prognostic_field'] + type_flags(ct))
    elif key == 'GRADE':
        # handled after the diagnosis: the explicitly written grade there takes precedence
        ctx.deferred_grade.append((val, raw_span, tgt))
        return
    elif key == 'SIZE':
        item = 'size_of_invasive_carcinoma'
        r = parse_size(val, label)
    if item and r:
        cls, txt, flags = r
        ctx.add(item, cls, txt, raw_span, block, None if tgt in (None, '__lead__') else tgt, flags)


def parse_size(val, label):
    l = tidy(val).lower()
    lab = (label or '').lower()
    flags = []
    if re.search(r'no residual|not identified', l):
        return 'Not identified', tidy(val), flags
    if re.match(r'not applicable', l):
        return 'Not applicable', tidy(val), flags
    m = re.search(r'(?:<|>|less than|more than|at least|up to)?\s*\d+(?:\.\d+)?(?:\s*[x×*]\s*\d+(?:\.\d+)?)*\s*(?:mm|cm)', l)
    if not m:
        return None
    if 'invasive' not in lab and 'microinvasion' not in lab and ('in situ' in lab or 'dcis' in lab):
        return None
    if re.search(r'microinvasion', l) or ('microinvasion' in lab and 'invasive' not in lab):
        return 'Microinvasion', tidy(val), flags
    if 'in situ' in lab or 'dcis' in lab or 'microinvasion' in lab or 'tumor' in lab or re.search(r'size\s*of\s*carcinoma', lab):
        flags.append('ambiguous:label_covers_multiple_components(%s)' % tidy(label))
    return 'Measurable', tidy(val), flags


def vg_stage(ctx, val, raw_span, tgt):
    n = ctx.norm
    s, e = raw_span
    sub = n[s:e]
    codes = list(re.finditer(r'(?:\(\d\)\s*(?:[A-Za-z ]+:\s*)?)?(y?r?[pP]T(?:is|x|X|[0-4])(?:mi|[a-d])?(?:\s*\((?:m|\d)\))?(?:\s*N[xX0-3](?:mi|[a-c])?(?:\s*\((?:sn|i\+|i-|mol\+|f)\))*)?(?:\s*M[01xX])?)', sub))
    if not codes:
        if re.search(r'not applicable', val, I):
            ctx.add('Pathological_TNM_stage', 'Not applicable', tidy(val), raw_span, None, tgt)
        return
    for i, m in enumerate(codes):
        t = tgt
        tm = re.match(r'\((\d)\)\s*([A-Za-z ]+)?', m.group(0))
        if len(codes) > 1:
            t = tidy(tm.group(2)) if tm and tm.group(2) else 'tumor %d' % (i + 1)
        sp = (s + m.start(1), s + m.end(1))
        code = m.group(1)
        ctx.add('Pathological_TNM_stage', 'Measurable', code, sp, None, t)
        st = parse_stage(code)
        for k, item in (('pT', 'pT_Category'), ('pN', 'pN_Category'), ('pM', 'pM_Category')):
            if k in st:
                ctx.add(item, st[k][0], st[k][1], sp, None, t, ['derived:from_TNM_stage'])
        if st['desc']:
            ctx.add('TNM_descriptors', sorted(st['desc']), code, sp, None, t, ['derived:from_TNM_stage'])


def vg_treatment(ctx, n, is_, vs, ie, sub=None):
    val = n[vs:ie]
    parts = list(re.finditer(r'\((\d)\)\s*In[\s.]+the[\s.]+(Breast|Lymph[\s.]+Nodes?)\s*:', val, I))
    lead = val[:parts[0].start()] if parts else val
    lead_r = parse_treatment(lead) if lead.strip(' .') else None
    if not parts:
        if lead_r:
            ctx.add('Treatment_Effect', lead_r[0], lead_r[1], (is_, ie), None, sub, lead_r[2])
        return
    res = []
    for i, m in enumerate(parts):
        e = parts[i + 1].start() if i + 1 < len(parts) else len(val)
        r = parse_treatment(val[m.end():e])
        if r:
            tgt = 'breast' if m.group(2).lower().startswith('breast') else 'lymph nodes'
            if sub:
                tgt = '%s / %s' % (sub, tgt)
            res.append((tgt, r, (vs + m.start(), vs + e)))
    for tgt, r, sp in res:
        fl = list(r[2])
        if lead_r and lead_r[0] != r[0]:
            fl.append('report_internal_conflict:header_says(%s)' % lead_r[1])
        ctx.add('Treatment_Effect', r[0], r[1], sp, None, tgt, fl)


def vg_margins(ctx, n, is_, vs, ie, sub=None):
    val = n[vs:ie]
    tg = list(re.finditer(r'\((\d)\)\s*((?:Left|Right|Rigth|Lt|Rt)[A-Za-z ]*|Tumor[\s.]+\w+)\s*:', val, I))
    groups = []
    if tg:
        for i, m in enumerate(tg):
            e = tg[i + 1].start() if i + 1 < len(tg) else len(val)
            groups.append((tidy(m.group(2)), vs + m.start(), vs + e))
    else:
        groups.append((sub, is_, ie))
    for tgt, s, e in groups:
        txt = n[s:e]
        r = parse_margin(re.sub(r'^\s*(?:\(\d\)\s*[^:]*:)?', '', txt))
        if not r:
            # margin parts (a)(b): any involved -> Not free
            parts = re.split(r'\([a-e]\)', txt)
            rs = [parse_margin(re.sub(r'^[^:]*:', '', p)) for p in parts if p.strip(' .:')]
            rs = [x for x in rs if x]
            if not rs:
                continue
            cls = 'Not free' if any(x[0] == 'Not free' for x in rs) else rs[0][0]
            r = (cls, tidy(txt), sorted(set(f for x in rs for f in x[2])))
        else:
            # also check parts for mixed statement
            parts = re.split(r'\([a-e]\)', txt)
            rs = [parse_margin(re.sub(r'^[^:]*:', '', p)) for p in parts if p.strip(' .:')]
            rs = [x for x in rs if x]
            if any(x[0] == 'Not free' for x in rs):
                r = ('Not free', tidy(re.sub(r'^\s*(?:\(\d\)\s*[^:]*:)?', '', txt)),
                     sorted(set(f for x in rs for f in x[2])))
            else:
                r = (r[0], tidy(re.sub(r'^\s*(?:\(\d\)\s*[^:]*:)?', '', txt)), sorted(set(f for x in rs for f in x[2]) | set(r[2])))
        ctx.add('Margins', r[0], r[1], (s, e), find_block_letters(txt), tgt, r[2])


NOTT_RX = {
    'Tubular_formation': r'(?:Tubul(?:ar|e)[\s.]+(?:formation|differentiation)|Ductal[\s.]+formation|Tubule[\s.]+formation)\s*:?\s*(?:Score\s*)?\(?\s*(\d)?\s*\)?\s*(?:points?)?',
    'Nuclear_pleomorphism': r'Nuclear[\s.]+pleomorphism\s*:?\s*(?:Score\s*)?\(?\s*(\d)?\s*\)?\s*(?:points?)?',
    'Mitotic_count': r'Mitotic[\s.]+(?:count|rate)\s*:?\s*(?:FN\s*\d+\s*:\s*)?(?:Score\s*)?\(?\s*(\d)?\s*\)?\s*(?:points?)?',
}


def grade_group(ctx, s, e, target, source, explicit_scope=None, subs_only=False):
    """Extract Histologic_Grade + Nottingham subscores from an invasive-component span."""
    n = ctx.norm
    w = ctx.work
    seg = w[s:e]
    flags_common = ['source:%s' % source]
    subs = {}
    for item, rx in NOTT_RX.items():
        m = re.search(rx, seg, I)
        if m:
            if m.group(1) and m.group(1) in '123':
                subs[item] = (int(m.group(1)), (s + m.start(), s + m.end()))
            elif ':' in m.group(0):
                ctx.case_flags.append('nottingham_subscore_missing_number:%s' % item)
    tot = None
    mt = re.search(r'total[\s.]+score\s*:?\s*(\d)\s*(?:/\s*9)?|\bscore\s*:\s*(\d)\s*,\s*NBR|Overall[\s.]+score\s*:?\s*(\d)', seg, I)
    if mt:
        tot = int(next(g for g in mt.groups() if g))
    explicit = None
    me = re.search(r'(?:Overall[\s.]+(?:Tentative[\s.]+)?Grade|Tentative[\s.]+Overall[\s.]+Grade|Overall[\s.]+grade)\s*:?\s*Grade\s*(III|II|I|[123])\b'
                   r'|(?:NBR|Nottingham|histologic|Bloom-Richardson|SBR|BR)[\s.]+grade\s*:?\s*(III|II|I|[123])\b'
                   r'|(?<!nuclear )(?<!nuclear)\bgrade\s*:?\s*(III|II|I|[123])\b(?![\s.]*\(?(?:intermediate|low|high)?\)?[\s.]*(?:ductal[\s.]+carcinoma[\s.]+in|dcis))', seg, I)
    if me:
        g = next(x for x in me.groups() if x)
        explicit = (ROMAN[g.upper()], (s + me.start(), s + me.end()))
    word = None
    if not explicit:
        mw = re.search(r'\b(low|intermediate|moderately|high)[\s.-]+grade[\s.]+(?:invasive[\s.]+|infiltrating[\s.]+)?(?:ductal|lobular|duct|carcinoma|mucinous)(?![^.]{0,25}in[\s.]+situ)'
                       r'|\b(well|moderately|poorly)[\s.-]+differentiated', seg, I)
        if mw:
            g = mw.group(1) or {'well': 'low', 'moderately': 'intermediate', 'poorly': 'high'}[mw.group(2).lower()]
            word = (WORD_GRADE[g.lower()], (s + mw.start(), s + mw.end()))
    total_g = grade_from_total(tot)
    sum_sub = sum(v[0] for v in subs.values()) if len(subs) == 3 else None
    flags = list(flags_common)
    gval = None
    if explicit:
        gval = explicit[0]
        if total_g and total_g != gval:
            flags.append('report_internal_conflict:grade%d_vs_total_score%d->explicit_grade' % (gval, tot))
        elif sum_sub and grade_from_total(sum_sub) != gval and not tot:
            flags.append('report_internal_conflict:grade%d_vs_subscore_sum%d->explicit_grade' % (gval, sum_sub))
    elif total_g:
        gval = total_g
        flags.append('derived:grade_from_total_score(%d)' % tot)
    elif sum_sub and grade_from_total(sum_sub):
        gval = grade_from_total(sum_sub)
        flags.append('derived:grade_from_subscore_sum(%d)' % sum_sub)
    elif word:
        gval = word[0]
        flags.append('derived:grade_from_words')
    if tot and sum_sub and tot != sum_sub:
        flags.append('report_internal_conflict:subscore_sum%d_vs_total%d' % (sum_sub, tot))
    if subs_only:
        gval = None
    if not gval and not subs_only:
        mc = re.search(r'(?:Overall|Tentative)[^:]{0,30}Grade\s*:\s*(?:Score\s*)?cannot[\s.]+be[\s.]+(?:determined|assessed)[^.]*', seg, I)
        if mc:
            ctx.add('Histologic_Grade', 'Not applicable', tidy(mc.group(0)), (s + mc.start(), s + mc.end()), None, target,
                    flags + ['grade_cannot_be_determined'])
    if gval:
        if explicit:
            sp = explicit[1]
        elif word and not total_g and not sum_sub:
            sp = word[1]
        else:
            sp = (s, e)
        # widen to the whole Nottingham parenthesis when available
        txt_parts = ['grade %d' % gval]
        if tot:
            txt_parts.append('total score %d/9' % tot)
        if len(subs) == 3:
            txt_parts.append('T%d+N%d+M%d' % (subs['Tubular_formation'][0], subs['Nuclear_pleomorphism'][0], subs['Mitotic_count'][0]))
        ctx.add('Histologic_Grade', GRADE_CLS[gval], ', '.join(txt_parts), (s, e) if (tot or subs) else sp, None, target, flags)
    for item, (v, sp) in subs.items():
        ctx.add(item, 'Score %d' % v, '%s: score %d' % (item.replace('_', ' '), v), sp, None, target, ['source:%s' % source])
    return gval is not None


def vg_grade_text(ctx, val, raw_span, tgt, source, subs_only=False):
    s, e = raw_span
    n = ctx.norm
    tg = list(re.finditer(r'\((\d)\)\s*((?:Left|Right|Rigth)[A-Za-z ]*|Tumor[\s.]+\w+)\s*:', n[s:e], I))
    if tg:
        for i, m in enumerate(tg):
            ee = tg[i + 1].start() if i + 1 < len(tg) else e - s
            grade_group(ctx, s + m.start(), s + ee, tidy(m.group(2)), source, subs_only=subs_only)
    else:
        grade_group(ctx, s, e, tgt, source, subs_only=subs_only)


def vg_diagnosis(ctx, breast_specs, ln_specs, keys_seen):
    n = ctx.norm
    multi = len(breast_specs) > 1
    have_type_field = ctx.has('Histologic_Type')
    grade_from_field = ctx.has('Histologic_Grade')
    type_entries = []
    for h, hs, he, bs, be in breast_specs:
        tgt = h if multi else None
        body_end = be
        # cut trailing 'The skin and resection margins are free of tumor' etc. from type parsing
        body = ctx.work[bs:be]
        ct = classify_type(body)
        if ct and not have_type_field:
            cls, rank = ct[0], ct[1]
            flags = ['source:pathologic_diagnosis'] + type_flags(ct)
            if getattr(ctx, 'ln_only', False):
                flags.append('source:lymph_node_specimen(no_breast_specimen)')
            if cls == 'Invasive breast carcinoma of no special type' and re.search(r'^\W*(?:invasive|infiltrating)?[\s.]*carcinoma\b(?![\s.,]*(?:of|no|NST))', n[bs:be], I) and \
                    not re.search(r'duct|NST|no special', n[bs:be], I):
                flags.append('type_not_specified->NST')
            type_entries.append((rank, cls, tidy(n[bs:be])[:300], (bs, be), tgt, flags))
        # grade: per invasive component
        comps = components(ctx.work, bs, be)
        got = False
        for letter, cs, ce in comps:
            ctext = ctx.work[cs:ce]
            min_rank = 2.5 if getattr(ctx, 'ln_only', False) else 4
            if re.search(r'grade|Nottingham|differentiated', ctext, I) and \
                    classify_type(ctext) and classify_type(ctext)[1] >= min_rank:
                t2 = tgt
                ninv = sum(1 for _, a, b in comps if classify_type(ctx.work[a:b]) and classify_type(ctx.work[a:b])[1] >= 5)
                if ninv > 1 and letter:
                    t2 = ((tgt + ' / ') if tgt else '') + 'component %s' % letter
                got |= grade_group(ctx, cs, ce, t2, 'pathologic_diagnosis')
        # DCIS nuclear grade / architecture from the diagnosis line (biopsy reports have no field)
        if 'NG' not in keys_seen:
            for letter, cs, ce in comps:
                for m in re.finditer(r'(?:ductal[\s.]+carcinoma[\s.]+in[\s.]+situ|\bDCIS\b|intraductal[\s.]+carcinoma)', ctx.work[cs:ce], I):
                    ss = cs + m.start()
                    tail_end = min(ce, ss + 160)
                    tail = ctx.work[ss:tail_end]
                    # stop at next component / sentence end
                    stop = re.search(r'\.\s+[A-Z]|;\s|\band\s+(?:invasive|infiltrating)', tail[m.end() - m.start():])
                    if stop:
                        tail_end = ss + (m.end() - m.start()) + stop.start()
                    ctx_span = (max(cs, ss - 40), tail_end)
                    mg = re.search(r'(?:nuclear[\s.]+grade[\s.]*(III|II|I|[123])|(low|intermediate|high)(?:[\s.-]+to[\s.-]+(low|intermediate|high))?[\s.-]+(?:nuclear[\s.]+)?grade)',
                                   ctx.work[ctx_span[0]:ctx_span[1]], I)
                    if mg:
                        if mg.group(1):
                            g = ROMAN[mg.group(1).upper()]
                            fl = []
                        else:
                            g = WORD_GRADE[mg.group(2).lower()]
                            fl = []
                            if mg.group(3):
                                g = max(g, WORD_GRADE[mg.group(3).lower()])
                                fl.append('ambiguous:range->higher')
                        ctx.add('Nuclear_grade_of_DCIS', GRADE_CLS[g], tidy(mg.group(0)), (ctx_span[0] + mg.start(), ctx_span[0] + mg.end()),
                                None, tgt, fl + ['source:pathologic_diagnosis'])
                    if 'ARCH' not in keys_seen:
                        ma = re.search(r'((?:(?:solid|cribriform|comedo|micro-?papillary|papillary|flat|clinging|mixed)[\s.,]*(?:and|or|,)?[\s.]*)+)[\s.]+(?:type|pattern)s?\b',
                                       ctx.work[ss:tail_end], I)
                        if ma:
                            r = parse_arch(ma.group(1))
                            if r:
                                ctx.add('Architectural_pattern_of_DCIS', r[0], tidy(ma.group(0)), (ss + ma.start(), ss + ma.end()), None, tgt,
                                        ['source:pathologic_diagnosis'])
                    break
        # ENE / lymph node info sometimes inside breast specimens is ignored
    # type entries: drop negatives when a lesion exists elsewhere; keep order of mention
    if type_entries:
        if any(r > 0 for r, *_ in type_entries):
            type_entries = [t for t in type_entries if t[0] > 0]
        best = max(r for r, *_ in type_entries)
        # main (idx 0) = highest rank, earliest specimen
        type_entries.sort(key=lambda t: (-(t[0] == best), t[3][0]))
        for rank, cls, txt, sp, tgt, flags in type_entries:
            if len(type_entries) == 1:
                tgt = None
            ctx.add('Histologic_Type', cls, txt, sp, None, tgt, flags)
    if 'LN' not in keys_seen:
        for h, hs, he, bs, be in ln_specs:
            r = parse_ln(ctx.work[bs:be])
            if r:
                ctx.add('Lymph_node_status', r[0], r[1], (hs, be), None, h if len(ln_specs) > 1 else None, r[2] + ['source:pathologic_diagnosis_LN_specimen'])
    if 'ENE' not in keys_seen:
        for h, hs, he, bs, be in ln_specs:
            m = re.search(r'(?:ENE|extranodal[\s.]+(?:extension|involvement))\s*\(?\s*([+-])\s*\)?', n[bs:be], I)
            if m:
                ctx.add('Extranodal_involvement', 'Present' if m.group(1) == '+' else 'Not identified', tidy(m.group(0)),
                        (bs + m.start(), bs + m.end()), None, h if len(ln_specs) > 1 else None, ['source:pathologic_diagnosis_LN_specimen'])


SKIN_EXCL = r'skin[\s.]+(?:margin|side|coverage|surface|ellipse|incision|flap|marker|attached|edge|graft)|(?:elliptical|ellipse of|piece of|portion of)[\s.]+skin|skin[\s.,]+\d|size[\s.]+of[\s.]+skin'


def vg_skin_nipple(ctx, secs, breast_specs):
    n = ctx.norm
    w = ctx.work
    for item, word in (('Skin', r'\bskin\b'), ('Nipple', r'\bnipple\b'), ('Deep_fascia', r'deep[\s.]+fascia|pectoral(?:is)?[\s.]+fascia')):
        hits = []
        for sec, prio in (('pathologic', 0), ('microscopic', 1), ('comment', 1), ('gross', 2)):
            for s, e in secs.get(sec, []):
                for ss, se in sentences(w, s, e):
                    sent = w[ss:se]
                    if not re.search(word, sent, I):
                        continue
                    if item == 'Skin' and not re.search(r'\bskin\b(?![\s.]+(?:margin|side|coverage|surface|incision|flap|edge|ellipse))', re.sub(SKIN_EXCL, ' ', sent, flags=I), I):
                        continue
                    if item == 'Nipple' and re.search(r'(?:from|near|beneath|below|above|toward)[\s.]+(?:the[\s.]+)?(?:left|right)?[\s.]*nipple|cm[\s.]+(?:from|to)[\s.]+(?:the[\s.]+)?(?:left|right)?[\s.]*nipple|nipple[\s.]+(?:direction|areola complex is noted|-areola complex,? \d)|o\'?clock|sub-?nipple', sent, I) \
                            and not re.search(r'nipple[^.]{0,40}(?:involv|invad|free|paget|uninvolved|not received|not submitted|not sampled|tumor|carcinoma)', sent, I):
                        continue
                    if sec == 'gross' and item != 'Deep_fascia' and not re.search(r'not[\s.]+(?:received|submitted|included)|retract|ulcer|invad|involv|paget', sent, I):
                        continue
                    if item == 'Skin' and re.search(r'peripheral[\s.]+margin[\s.]+or[\s.]+skin[\s.]+margin', sent, I):
                        continue
                    r = sn_classify(sent, item)
                    if r:
                        hits.append((prio, ss, se, r, sec))
        if not hits:
            continue
        hits.sort(key=lambda h: (h[0], h[1]))
        best = hits[0]
        flags = ['source:%s' % best[4]]
        if best[4] == 'gross':
            flags.append('source:gross_only')
        others = set(h[3][0] for h in hits if h[0] == best[0])
        if len(others) > 1:
            flags.append('ambiguous:multiple_statements(%s)' % '|'.join(sorted(others)))
        ctx.add(item, best[3][0], best[3][1], (best[1], best[2]), None, None, flags + best[3][2])


def sn_classify(sent, item):
    l = sent.lower()
    if item == 'Deep_fascia':
        if re.search(r'not[\s.]+(?:received|included|identified|present)', l):
            return 'Not included', tidy(sent), []
        if re.search(r'(?:fascia)[^.]{0,40}(?:unremarkable|free|uninvolved|not involved|intact|no tumor)|(?:free|uninvolved)[^.]{0,30}fascia', l):
            return 'Not invaded', tidy(sent), []
        if re.search(r'(?:invad|involv|infiltrat)[^.]{0,40}fascia|fascia[^.]{0,30}(?:(?<!un)involved|invaded)', l):
            return 'Invaded', tidy(sent), []
        return None
    key = 'skin' if item == 'Skin' else 'nipple'
    if re.search(key + r'[^.]{0,40}not[\s.]+(?:received|submitted|sampled|included)|no[\s.]+' + key + r'[\s.]+(?:is[\s.]+)?(?:received|included|attached)', l):
        return 'Not included', tidy(sent), []
    if 'paget' in l:
        return "Paget's disease", tidy(sent), []
    if re.search(r'dermal[\s.]+lymph|' + key + r'[^.]{0,40}(?:lymphovascular|lymphatic|angiolymphatic)[\s.]+(?:invasion|permeation|emboli)', l):
        return 'Dermal lymphatic', tidy(sent), []
    neg_ulcer = re.search(r'(?:\bno|without)[\s.]+(?:\w+[\s.]+)?ulcerat', l)
    if neg_ulcer:
        l = l[:neg_ulcer.start()] + ' ' * (neg_ulcer.end() - neg_ulcer.start()) + l[neg_ulcer.end():]
    pos = re.search(r'(?:invad\w*|involv\w*|infiltrat\w*|extend\w*|ulcerat\w*)[^.]{0,40}' + key + r'|' + key + r'[^.]{0,40}(?<!un)(?:involved|invaded|infiltrated|ulcerat)', l)
    neg = re.search(key + r'[^.]{0,60}(?:free|uninvolved|not involved|unremarkable|no tumor|negative)|(?:free|uninvolved)[^.]{0,20}' + key, l)
    if pos and not re.search(r'(?:not|no)[\s.]+(?:\w+[\s.]+)?(?:invad|involv)', l[max(0, pos.start() - 15):pos.end()]):
        if item == 'Nipple':
            if re.search(r'ductal[\s.]+carcinoma[\s.]+in[\s.]+situ|dcis', l) and not re.search(r'invasive|infiltrat', l):
                return 'DCIS', tidy(sent), []
            return 'Invasive', tidy(sent), []
        if re.search(r'epidermis|ulcerat', l):
            return 'Invaded (epidermis)', tidy(sent), []
        return 'Invaded (dermis)', tidy(sent), ([] if 'dermis' in l else ['ambiguous:depth_not_stated->dermis'])
    if neg:
        return 'Free', tidy(sent), []
    return None


def free_tristate(ctx, sec_spans, item, rx):
    w = ctx.work
    for s, e in sec_spans:
        for ss, se in sentences(w, s, e):
            sent = w[ss:se]
            if re.search(rx, sent, I):
                r = parse_tristate_free(sent)
                if r:
                    ctx.add(item, r, tidy(sent), (ss, se), find_block_letters(sent), None, ['source:free_text'])
                    return


CALC_EXCL = r'decalcif|labell?ed[\s.]+(?:as[\s.]+)?["\'][^"\']{0,40}calcif|labell?ed[\s.]+(?:as[\s.]+)?\w*[\s.]*micro|for[\s.]+(?:micro)?calcification|(?:stereotactic|mammograph|sono|localization|wire|target)[^.]{0,40}calcif|calcif[^.]{0,30}(?:on|by|in)[\s.]+(?:mammogra|image|imaging|sono|x-ray)|specimen[\s.]+(?:x-ray|radiograph)'


def free_calcification(ctx, sec_spans, source='free_text'):
    w = ctx.work
    for s, e in sec_spans:
        for ss, se in sentences(w, s, e):
            sent = w[ss:se]
            if not re.search(r'calcif', sent, I):
                continue
            if re.search(CALC_EXCL, sent, I):
                continue
            r = parse_tristate_free(sent)
            if r == 'Suspicious':
                r = None
            if r:
                ctx.add('Microcalcification', r, tidy(sent), (ss, se), find_block_letters(sent), None, ['source:%s' % source])
                return True
    return False


# ------------------------------- IHC markers (both) ---------------------------

MARKERS = [
    ('ER_status', r'(?<![A-Za-z/])(?:ER|Estrogen[\s.]+receptor|ESTROGEN[\s.]+RECEPTOR)(?![A-Za-z])(?!\s*/\s*PR)(?!,)', 'hormone'),
    ('PR_status', r'(?<![A-Za-z/])(?:PR|PgR|Progesterone[\s.]+receptor|PROGESTERONE[\s.]+RECEPTOR)(?![A-Za-z])(?!,)', 'hormone'),
    ('Her-2/neu_status', r'(?:HER-?2(?:-?/?neu)?|Her-?2/?-?neu|c-?erbB-?2)(?![A-Za-z])(?![\s.]+(?:FISH|DNA|gene|oncogene|/[\s.]*CEP))', 'her2'),
    ('Ki-67_labeling_index', r'Ki-?67', 'ki67'),
    ('E-cadherin', r'E-?cadherin', 'E-cadherin'),
    ('p63', r'\bp63\b', 'p63'),
    ('GATA3', r'GATA-?3', 'GATA3'),
    ('TRPS1', r'TRPS-?1', 'TRPS1'),
]
ANY_MARKER_RX = re.compile(r'(?<![A-Za-z/])(?:ER|PR|PgR|HER-?2|Her-?2|c-?erbB|Ki-?67|KI-?67|E-?cadherin|p63|P63|GATA-?3|TRPS-?1|CK\s*5/6|CK14|CK\s*7|CK\s*20|S-?100|SMA|calponin|EMA|Laminin|collagen|CD\d+|AE1/AE3|p120|PD-?L1|Mammaglobin|GCDFP|TTF-?1|SOX10|CK\d+)(?![a-z])', I)


def marker_value_window(w, start, limit=170, end=None):
    """Text after a marker mention up to the next marker / sentence end."""
    e = min(len(w) if end is None else end, start + limit)
    seg = w[start:e]
    cut = len(seg)
    m = ANY_MARKER_RX.search(seg, 1)
    if m:
        # do not cut inside the clone parenthesis '(6F11/Novacastra)'
        cut = min(cut, m.start())
    m2 = re.search(r'\.{2,}|\.\s+(?=(?:For|The|Description|Interpretation|Note|Disclaimer|Quality|Statement)\b)|;\s', seg)
    if m2:
        cut = min(cut, m2.start())
    return start, start + cut


def ihc_markers(ctx, s0, e0, vg=False, free_only=False, section_tag=None):
    """Collect IHC marker results in [s0,e0). Combines interpretation / description of the same marker."""
    w = ctx.work
    n = ctx.norm
    per = collections.OrderedDict()
    for item, rx, kind in MARKERS:
        for m in re.finditer(rx, w[s0:e0], I if kind not in ('hormone',) else 0):
            ms = s0 + m.start()
            me = s0 + m.end()
            if kind == 'hormone' and not re.match(r'\s*[(:]|\s+status|\s+(?:is|was)\s|\s*\(\s*[+-]', w[me:me + 12]) and \
                    not re.search(r'(?:positive|negative)[\s.]+for[\s.]+(?:[\w/\-]+[\s.,]+(?:and[\s.]+)?){0,4}$', w[max(s0, ms - 60):ms], I):
                continue
            # skip clone parenthesis
            p = me
            cl = re.match(r'\s*\((?:[0-9A-Za-z\-/ .]*?(?:clone|novocastra|novacastra|dako|ventana|polyclon|mib-?1|36b5|sp\d|1a6|6f11|4b5|epr\d+|\d)[^)]*)\)', w[p:p + 50], I)
            if cl:
                p += cl.end()
            vs, ve = marker_value_window(w, p, end=e0)
            mp = re.match(r'\s*\(', w[p:p + 3])
            if mp and kind not in ('hormone', 'her2', 'ki67'):
                # whole parenthesised result, e.g. 'P63 (+ on DCIS; loss on invasive carcinoma)'
                depth, q = 0, p + mp.end() - 1
                while q < min(len(w), p + 260):
                    if w[q] == '(':
                        depth += 1
                    elif w[q] == ')':
                        depth -= 1
                        if depth == 0:
                            break
                    q += 1
                if depth == 0 and re.search(r'[+\-]|loss|lost|positiv|negativ|preserv|intact|retain|highlight|absen|presen|focal|reduc|aberrant|equivocal|express|stain', w[p:q], I):
                    vs, ve = p, q + 1
                elif depth == 0:
                    vs, ve = marker_value_window(w, q + 1, end=e0)
            val = w[vs:ve]
            # 'positive / negative for X and Y' patterns
            pre = w[max(s0, ms - 80):ms]
            mpre = re.search(r'\b((?i:positive|negative|lost|retained|preserved|intact))\s+(?:for|of)\s+(?:[\w/()\-]+(?:\s|,\s)+(?:and\s+)?){0,5}$', pre)
            if kind == 'p63' and re.search(r'(?:absence|absent|lack|loss|devoid|without|no)[\s.]+(?:of[\s.]+)?(?:the[\s.]+)?(?:[\w/()-]+[\s.]+and[\s.]+)?$', pre, I) and \
                    re.match(r'[\s.-]*(?:positive|\(\+\)|stain|immunoreactive)', w[me:me + 20], I):
                r = ('Loss', tidy(w[max(s0, ms - 30):min(e0, me + 40)]), ['source:free_text(absence_of_p63_positive_cells)'])
                per.setdefault((item, None), []).append((ms, (max(s0, ms - 30), min(e0, me + 40)), r, 'absence'))
                continue
            if PENDING_RX.search(w[ms:min(e0, ms + 90)]) and not re.search(r'\d\s*%|\(\s*[+-]\s*\)|positive|negative', val, I):
                continue
            if re.search(r'(?:will|should|to)[\s.]+be[\s.]+(?:performed|done)|deferred|recommended', w[max(s0, ms - 120):ms + 10], I) and \
                    not re.search(r'\d\s*%|\(\s*[+-]\s*\)', val):
                continue
            if mpre and not re.search(r'\(\s*[+-]\s*\)|:\s*\w', val[:6]):
                val2 = mpre.group(1)
                span = (max(s0, ms - 80) + mpre.start(), me)
            else:
                val2 = val
                span = (ms, ve)
            if not val2.strip(' .:;,'):
                continue
            if kind == 'hormone':
                r = parse_hormone(val2)
            elif kind == 'her2':
                if re.search(r'FISH|SISH|ISH\b|amplif', val2 + w[max(s0, ms - 30):ms], I):
                    continue
                r = parse_her2(val2)
            elif kind == 'ki67':
                r = parse_ki67(val2)
            else:
                r = parse_simple_marker(val2, kind)
            if not r:
                continue
            # target: DCIS-specific interpretation
            ctxt = w[max(s0, ms - 160):ms]
            tgt = None
            lastthe = None
            for mm in re.finditer(r'(?:The|the)[\s.]+([\w\s.,()-]{3,60}?)[\s.]+(?:is|are)[\s.]*:|in[\s.]+the[\s.]+(ductal[\s.]+carcinoma[\s.]+in[\s.]+situ|DCIS|invasive[\s.]+\w+)', ctxt):
                lastthe = mm.group(1) or mm.group(2)
            after = w[me:min(len(w), me + 60)]
            if re.search(r'in[\s.]+the[\s.]+(?:ductal[\s.]+carcinoma[\s.]+in[\s.]+situ|DCIS)', after[:45], I):
                tgt = 'DCIS'
            elif lastthe and re.search(r'in[\s.]+situ|DCIS', lastthe, I) and not re.search(r'invasive', lastthe, I):
                tgt = 'DCIS'
            per.setdefault((item, tgt), []).append((ms, span, r, val2))
    # merge mentions of the same marker/target inside this section
    for (item, tgt), lst in per.items():
        lst.sort()
        if item in ('ER_status', 'PR_status', 'Her-2/neu_status'):
            # prefer the mention carrying a percent / score; keep qualitative for conflict check
            with_num = [x for x in lst if re.search(r'\d\s*%|none|score|\(\s*[0-3]\s*\+?\s*\)|[0-3]\s*\+', x[3], I)]
            quals = [x for x in lst if x not in with_num]
            main = with_num[0] if with_num else lst[0]
            cls, txt, flags = main[2]
            flags = list(flags)
            for q in quals + with_num[1:]:
                if q[2][0] != cls and q[2][0] in ('Positive', 'Negative', 'Equivocal'):
                    if with_num and q in quals:
                        flags.append('conflict:interpretation(%s)_vs_description(%s)->numeric' % (q[2][0], txt))
                    elif q in with_num[1:]:
                        flags.append('ambiguous:multiple_numeric_values(%s|%s)' % (txt, q[2][1]))
            if with_num and quals:
                q0 = quals[0][2][0]
                if q0 in ('Positive', 'Negative', 'Equivocal') and q0 == cls and not txt.lower().startswith(q0.lower()):
                    txt = '%s (%s)' % (q0, txt)
            span = main[1]
            ctx.add(item, cls, txt, span, find_block_letters(ctx.norm[s0:e0]) if vg else None, tgt, flags + (['source:free_text'] if free_only else []))
        else:
            main = lst[0]
            cls, txt, flags = main[2]
            flags = list(flags)
            for o in lst[1:]:
                if o[2][0] != cls:
                    flags.append('ambiguous:multiple_values(%s|%s)' % (cls, o[2][0]))
            ctx.add(item, cls, txt, main[1], find_block_letters(ctx.norm[s0:e0]) if vg else None, tgt,
                    flags + (['source:free_text'] if free_only else []))


# ------------------------------- CGMH ---------------------------------------

CG_SEC_RX = re.compile(r'(?:^|\.{2,})\.?\s?(SNOMED|DX|MICRO D(?:\(Cont\))?|GROSS D(?:\(Cont\))?|ADDENDUM|Material & Method|Result|Comments|Interpretation|FROZEN DX)\s*:\.', I)
CG_BOILER = r'Disclaimer\s*:|Quality[\s.]+control|Statement\s*:|Reference\s*:|\*\s*Note[\s.]*\(only|QUALITY[\s.]+OF[\s.]+|Method[\s.]+used'


def cg_sections(ctx):
    n = ctx.norm
    ms = list(CG_SEC_RX.finditer(n))
    out = []
    for i, m in enumerate(ms):
        e = ms[i + 1].start() if i + 1 < len(ms) else len(n)
        name = m.group(1).upper().replace('(CONT)', '')
        out.append((name.strip(), m.end(), e))
    return out


def cg_dx_specimens(n, s, e):
    """'Breast, left, core needle biopsy----X----Y. Lymph node, ...----Z' -> [(header, hs, he, [(ds,de),...])]"""
    seg = n[s:e]
    parts = [(m.start(), m.end()) for m in re.finditer(r'-{2,}', seg)]
    if not parts:
        return [('', s, s, [(s, e)])]
    specs = []
    cur_h = (0, parts[0][0])
    cur_d = []
    for i, (ps, pe) in enumerate(parts):
        de = parts[i + 1][0] if i + 1 < len(parts) else len(seg)
        dtext = seg[pe:de]
        # does the diagnosis text end with a new specimen header?
        mh = None
        if i + 1 < len(parts):
            for m in re.finditer(r'(?:^|\.\s+|\.\.?\s*)((?:(?:FROZEN|Section)[\s.]+)?(?:[A-Z]\s*[.:][\s.]*|\(\d\)\s*)?(?:Breast|BREAST|Lymph[\s.]+node|LYMPH[\s.]+NODE|Axilla|AXILLA|Skin|SKIN|Nipple|NIPPLE|Soft[\s.]+tissue|Sentinel|SENTINEL|Chest|Mass|Tumor|Margin|MARGIN)(?:(?!-{2,}).)*)$', dtext):
                mh = m
                break
        if mh:
            cur_d.append((s + pe, s + pe + mh.start(1)))
            specs.append((tidy(seg[cur_h[0]:cur_h[1]]), s + cur_h[0], s + cur_h[1], cur_d))
            cur_h = (pe + mh.start(1), de)
            cur_d = []
        else:
            cur_d.append((s + pe, s + de))
    specs.append((tidy(seg[cur_h[0]:cur_h[1]]), s + cur_h[0], s + cur_h[1], cur_d))
    return specs


CG_BLOCK_RX = re.compile(
    r'(?:(?<=\s)|^)[-]\s*(Invasive[\s.]+carcinoma|Ductal[\s.]+Carcinoma[\s.]+In[\s.]+Situ|Carcinoma[\s.]+In[\s.]+Situ|Lobular[\s.]+carcinoma[\s.]+in[\s.]+situ|Locular[\s.]+carcinoma[\s.]+in[\s.]+situ|Tumor[\s.]+Extension|Margins|Regional[\s.]+Lymph[\s.]+Nodes|Lymphovascular[\s.]+Invasion|Microcalcifications?|Tumor[\s.]+infiltrating|Additional[\s.]+changes|Comments?|Treatment[\s.]+Effect|Pathological[\s.]+TNM)'
    r'|(?:(?<=\s)|^)\d\.\s*(Ductal[\s.]+carcinoma[\s.]+in[\s.]+situ|Lobular[\s.]+carcinoma[\s.]+in[\s.]+situ|Invasive[\s.]+(?:ductal|lobular|mucinous|micropapillary|papillary)?[\s.]*carcinoma|Calcification|Nearest[\s.]+margin|Angiolymphatic|Tumor[\s.]+area|Skin|Nipple|Muscle|Lymph[\s.]+node[\s.]+status|Other[\s.]+changes)', I)


def cg_blocks(ctx, s0, e0):
    w = ctx.work
    out = []
    ms = list(CG_BLOCK_RX.finditer(w[s0:e0]))
    for i, m in enumerate(ms):
        e = ms[i + 1].start() if i + 1 < len(ms) else e0 - s0
        name = (m.group(1) or m.group(2)).lower()
        name = re.sub(r'[\s.]+', ' ', name)
        if name.startswith('invasive'):
            kind = 'INV'
        elif 'ductal carcinoma in situ' in name:
            kind = 'DCIS'
        elif name.startswith('carcinoma in situ'):
            kind = 'CIS'
        elif 'lobular' in name or 'locular' in name:
            kind = 'LCIS'
        else:
            kind = name.upper()
        out.append((kind, s0 + m.start(), s0 + e))
    return out


def cg_label(w, s, e, label_rx):
    """Find 'Label: value' inside [s,e). Return list of (value_start, value_end, label_start)."""
    out = []
    for m in re.finditer(r'(?:' + label_rx + r')\s*(?:\([^)]{0,40}\))?\s*:', w[s:e], I):
        vs = s + m.end()
        seg = w[vs:e]
        mm = re.search(r'\.{2,}|\.\s+(?=[-]\s)|\.\s+\.\s|\s-\s(?=[A-Z])|\.\s+(?=[A-Z][A-Za-z ()/,>=%-]{2,60}:)|\.\s+(?=\d{1,2}\.\s*[A-Z])|\.\s+(?=[IVX]+\.\s?[A-Z])|\.\s+(?=[A-Z]\.\s)', seg[1:] if seg[:1] in ' .' else seg)
        off = 1 if seg[:1] in ' .' else 0
        # skip leading ' . ' (value on the next line)
        ve = vs + (mm.start() + off if mm else len(seg))
        if re.match(r'^[\s.]*$', w[vs:ve]):
            # empty: value on following wrap-line
            mm2 = re.search(r'\.{2,}|\.\s+(?=[-]\s)|\.\s+\.\s', seg[3:])
            ve = vs + 3 + (mm2.start() if mm2 else len(seg) - 3)
        out.append((vs, ve, s + m.start()))
    return out


def cg_decompose(ctx):
    n = ctx.norm
    secs = cg_sections(ctx)
    ctx.cg_secs = secs
    # mask boilerplate inside ADDENDUM / FISH sections
    for name, s, e in secs:
        if name in ('ADDENDUM', 'RESULT', 'COMMENTS', 'INTERPRETATION', 'MATERIAL & METHOD', 'MICRO D'):
            m = re.search(CG_BOILER, ctx.work[s:e], I)
            if m:
                ctx.mask(s + m.start(), e)
        if name == 'SNOMED':
            ctx.mask(s, e)
    w = ctx.work
    # ---------------- DX specimens ----------------
    specs = []
    seen = set()
    for name, s, e in secs:
        if name in ('DX', 'FROZEN DX'):
            for h, hs, he, ds in cg_dx_specimens(n, s, e):
                key = (h.lower(), tuple(tidy(n[a:b]).lower() for a, b in ds))
                if key in seen:
                    continue
                seen.add(key)
                specs.append((h, hs, he, ds, name))
    procs = []
    for h, hs, he, ds, name in specs:
        if name == 'DX':
            procs += procedures_of(h)
    ctx.procs = procs
    breast_specs = [sp for sp in specs if sp[4] == 'DX' and (is_breast_header(sp[0]) or (len(specs) == 1 and not is_ln_header(sp[0])))]
    if not breast_specs:
        breast_specs = [sp for sp in specs if sp[4] == 'FROZEN DX' and is_breast_header(sp[0])]
    ln_specs = [sp for sp in specs if sp[4] == 'DX' and is_ln_header(sp[0])]
    # collapse breast specimens that only repeat the same header (multiple DX sections)
    bh = collections.OrderedDict()
    for sp in breast_specs:
        bh.setdefault(sp[0].lower(), []).append(sp)
    multi = len(bh) > 1

    micro = [(s, e) for name, s, e in secs if name == 'MICRO D']
    blocks = []
    for s, e in micro:
        blocks += cg_blocks(ctx, s, e)
    inv_blocks = [b for b in blocks if b[0] == 'INV']
    if not inv_blocks:
        # checklist without an '- Invasive carcinoma' header ('- Histologic Type: ...',
        # 'For invasive lobular carcinoma: Histologic Grade ...'): synthesize the invasive block
        for s, e in micro:
            m = re.search(r'(?:For[\s.]+invasive[^:]{0,40}:|[-.][\s.]*Histologic[\s.]+Type\s*:|(?:Tentative[\s.]+)?Histologic[\s.]+Grade[\s.]*\((?:Nottingham|based))', ctx.work[s:e], I)
            if m:
                bs = s + m.start()
                nxt = [b[1] for b in blocks if b[1] > bs + 5 and b[0] not in ('INV',)]
                be = min([e] + nxt + [bs + 900])
                inv_blocks = [('INV', bs, be)]
                break
    dcis_blocks = [b for b in blocks if b[0] in ('DCIS', 'CIS')]

    # ---------------- Histologic type ----------------
    checklist_type = None
    for kind, s, e in inv_blocks:
        for vs, ve, ls in cg_label(w, s, e, r'Histologic[\s.]+Type|Tumor[\s.]+type'):
            ct = classify_type(w[vs:ve])
            if ct:
                checklist_type = (ct, vs, ve, ls)
                break
        if checklist_type:
            break
    type_groups = bh.items() if bh else [(sp[0].lower(), [sp]) for sp in ln_specs]
    type_entries = []
    for hkey, lst in type_groups:
        h = lst[0][0]
        best = None
        for sp in lst:
            for a, b in sp[3]:
                ct = classify_type(w[a:b])
                if ct and (best is None or ct[1] > best[0][1]):
                    best = (ct, a, b)
        if best:
            type_entries.append((best, h))
    if type_entries:
        if any(t[0][0][1] > 0 for t in type_entries):
            type_entries = [t for t in type_entries if t[0][0][1] > 0]
        top = max(t[0][0][1] for t in type_entries)
        type_entries.sort(key=lambda t: (-(t[0][0][1] == top), t[0][1]))
        for (ct, a, b), h in type_entries:
            cls, rank = ct[0], ct[1]
            flags = ['source:DX'] + type_flags(ct)
            if not bh:
                flags.append('source:lymph_node_specimen(no_breast_specimen)')
            if checklist_type and rank >= 4.5 and bh:
                cct = checklist_type[0]
                ccls = cct[0]
                c_generic = ccls == 'Invasive breast carcinoma of no special type' and not re.search(r'no[\s.]+special|NST|ductal', w[checklist_type[1]:checklist_type[2]], I)
                if ccls != cls:
                    if cls in ('Invasive breast carcinoma of no special type', 'Carcinoma, NOS') and cct[1] >= 5 and not c_generic:
                        flags.append('refined_by_MICRO_checklist(DX:%s)' % tidy(n[a:b])[:60])
                        cls = ccls
                        a, b = checklist_type[3], checklist_type[2]
                    elif not c_generic:
                        flags.append('conflict:DX(%s)_vs_checklist(%s)->DX' % (cls, ccls))
            if cls == 'Invasive breast carcinoma of no special type' and re.search(r'^[\s.]*(?:invasive|infiltrating)?[\s.]*carcinoma[\s.]*(?:,|$|\(|\.)', n[a:b], I) and \
                    not re.search(r'duct|NST|no[\s.]+special', n[a:b], I):
                flags.append('type_not_specified->NST')
            ctx.add('Histologic_Type', cls, tidy(n[a:b])[:300], (a, b), None, h if len(type_entries) > 1 or not bh else None, flags)
    elif checklist_type:
        ct, vs, ve, ls = checklist_type
        ctx.add('Histologic_Type', ct[0], tidy(n[vs:ve]), (ls, ve), None, None, ['source:MICRO_checklist'] + type_flags(ct))

    # ---------------- Histologic grade + Nottingham ----------------
    got_grade = False
    for i, (kind, s, e) in enumerate(inv_blocks):
        got_grade |= grade_group(ctx, s, e, ('invasive tumor %d' % (i + 1)) if len(inv_blocks) > 1 else None, 'MICRO_checklist')
    if not got_grade:
        # DX components (lymph-node specimens only when the case has no breast specimen)
        for hkey, lst in (bh.items() if bh else [(sp[0].lower(), [sp]) for sp in ln_specs]):
            done = False
            for sp in lst:
                for a, b in sp[3]:
                    ct = classify_type(w[a:b])
                    if ct and ct[1] >= 4 and re.search(r'grade|differentiated', w[a:b], I):
                        if grade_group(ctx, a, b, lst[0][0] if multi else None, 'DX'):
                            done = got_grade = True
                            break
                if done:
                    break
    if not got_grade:
        # free text in MICRO D (then ADDENDUM comments such as 'Therefore, it is a grade 2 invasive ductal carcinoma')
        for s, e in list(micro) + [(s2, e2) for name, s2, e2 in secs if name == 'ADDENDUM']:
            for ss, se in sentences(w, s, e):
                sent = w[ss:se]
                # 'grade 2 ductal carcinoma in situ and grade 2 invasive ductal carcinoma'
                mi = re.search(r'(?:grade[\s.]*([123]|III|II|I)|(low|intermediate|high)[\s.-]+grade)[\s.]+(?:(?:invasive|infiltrating)[\s.]+(?:\w+[\s.]+)?carcinoma|ductal[\s.]+carcinoma(?![\s.]+in[\s.]+situ))', sent, I)
                if mi and re.search(r'in[\s.]+situ|DCIS', sent, I):
                    g = ROMAN[mi.group(1).upper()] if mi.group(1) else WORD_GRADE[mi.group(2).lower()]
                    ctx.add('Histologic_Grade', GRADE_CLS[g], tidy(mi.group(0)), (ss + mi.start(), ss + mi.end()), None, None,
                            ['source:MICRO_free_text'] + ([] if mi.group(1) else ['derived:grade_from_words']))
                    got_grade = True
                    break
                if re.search(r'grade|differentiated|Nottingham|NBR', sent, I) and not re.search(r'nuclear[\s.]+grade|in[\s.]+situ|DCIS', sent, I) \
                        and re.search(r'carcinoma|tumou?r', sent, I):
                    if grade_group(ctx, ss, se, None, 'MICRO_free_text'):
                        got_grade = True
                        break
            if got_grade:
                break

    # ---------------- DCIS block items ----------------
    for kind, s, e in dcis_blocks:
        btxt = w[s:e]
        is_lcis = bool(re.search(r'lobular[\s.]+(?:carcinoma[\s.]+in[\s.]+situ|CIS)|LCIS', btxt[:200], I)) and not re.search(r'ductal', btxt[:120], I)
        if re.search(r'DCIS[\s.]+is[\s.]+absent|No[\s.]+DCIS|not[\s.]+identified', btxt[:120], I):
            continue
        for vs, ve, ls in cg_label(w, s, e, r'Nuclear[\s.]+Grade'):
            r = parse_nuclear_grade(w[vs:ve])
            if r:
                if is_lcis:
                    ctx.case_flags.append('CIS_block_is_LCIS:nuclear_grade_not_mapped_to_DCIS(%s)' % r[1])
                else:
                    ctx.add('Nuclear_grade_of_DCIS', r[0], r[1], (ls, ve), None, None, r[2] + ['source:MICRO_checklist'])
            break
        for vs, ve, ls in cg_label(w, s, e, r'Architectural[\s.]+Patterns?'):
            r = parse_arch(w[vs:ve])
            if r and not is_lcis:
                ctx.add('Architectural_pattern_of_DCIS', r[0], r[1], (ls, ve), None, None, ['source:MICRO_checklist'])
            elif is_lcis:
                ctx.case_flags.append('CIS_block_is_LCIS:architecture_not_mapped(%s)' % tidy(w[vs:ve]))
            break
        for vs, ve, ls in cg_label(w, s, e, r'Necrosis'):
            r = parse_necrosis(w[vs:ve])
            if r and not is_lcis:
                ctx.add('Necrosis_of_DCIS', r[0], r[1], (ls, ve), None, None, ['source:MICRO_checklist'])
            break
        for vs, ve, ls in cg_label(w, s, e, r'Extensive[\s.]+intraductal[\s.]+component'):
            v = w[vs:ve]
            l = tidy(v).lower()
            cls = 'Absent' if l.startswith('negative') else ('Present' if l.startswith('positive') else None)
            r = (cls, tidy(v), []) if cls else parse_tristate(v)
            if r:
                ctx.add('Extensive_intraductal_component', r[0], r[1], (ls, ve), None, None, r[2] + ['source:MICRO_checklist'])
            break
    # old-format DCIS blocks ('1. Ductal carcinoma in situ ... III. Nuclear grade: (2)intermediate')
    # are handled by the same labels above (block kind DCIS).

    # DCIS nuclear grade from DX / free text when no checklist
    if not ctx.has('Nuclear_grade_of_DCIS'):
        srcs = []
        for hkey, lst in bh.items():
            for sp in lst:
                srcs += [(a, b, 'DX') for a, b in sp[3]]
        srcs += [(s, e, 'MICRO_free_text') for s, e in micro]
        for a, b, src in srcs:
            seg = w[a:b]
            m = re.search(r'(?:(low|intermediate|high)(?:[\s.-]+(?:to|-)[\s.-]+(low|intermediate|high))?[\s.-]+(?:nuclear[\s.]+)?grade[\s.,]+(?:\w+[\s.]+){0,2}?(?:ductal[\s.]+carcinoma[\s.]+in[\s.]+situ|DCIS|intraductal[\s.]+carcinoma)'
                          r'|(?:ductal[\s.]+carcinoma[\s.]+in[\s.]+situ|DCIS|intraductal[\s.]+carcinoma)[\s.,]+(?:\w+[\s.,]+){0,3}?(low|intermediate|high)(?:[\s.-]+(?:to|-)[\s.-]+(low|intermediate|high))?[\s.-]+(?:nuclear[\s.]+)?grade'
                          r'|(?:ductal[\s.]+carcinoma[\s.]+in[\s.]+situ|DCIS)[\s.,]+(?:\w+[\s.,]+){0,3}?nuclear[\s.]+grade[\s.]*(III|II|I|[123])\b)', seg, I)
            if m:
                g1 = m.group(1) or m.group(3)
                g2 = m.group(2) or m.group(4)
                if g1:
                    g = WORD_GRADE[g1.lower()]
                    fl = []
                    if g2:
                        g = max(g, WORD_GRADE[g2.lower()])
                        fl.append('ambiguous:range->higher')
                else:
                    g = ROMAN[m.group(5).upper()]
                    fl = []
                ctx.add('Nuclear_grade_of_DCIS', GRADE_CLS[g], tidy(m.group(0)), (a + m.start(), a + m.end()), None, None, fl + ['source:%s' % src])
                break

    # ---------------- simple checklist labels (anywhere in MICRO D) ----------------
    labels = [
        ('Angiolymphatic_permeation', r'Lymphovascular[\s.]+Invasion|Angiolymphatic[\s.]+invasion|Lymphatic[\s.]+invasion', parse_tristate),
        ('Microcalcification', r'Microcalcifications?', parse_tristate),
        ('Microcalcification', r'(?<![-\w])Calcifications?', parse_tristate),
        ('Perineural_invasion', r'Perineural[\s.]+invasion', parse_tristate),
        ('Tumor_infiltrating_lymphocytes_(TILs)', r'Tumou?r[\s.]+infiltrating[\s.]+lymphocytes(?:[\s.]*\(TILs\))?', parse_tils),
        ('Tumor_focality', r'Tumor[\s.]+Focality|Tumor[\s.]+area', parse_focality),
        ('Extranodal_involvement', r'Extranodal[\s.]+Extension', parse_tristate),
        ('Treatment_Effect', r'Treatment[\s.]+Effect', parse_treatment),
        ('TNM_descriptors', r'TNM[\s.]+Descriptors', parse_descriptors),
    ]
    for item, rx, fn in labels:
        if ctx.has(item):
            continue
        for s, e in micro:
            hits = cg_label(w, s, e, rx)
            for vs, ve, ls in hits:
                # calcification label inside DCIS block ('Calcification: Present') is fine as well
                r = fn(w[vs:ve])
                if r:
                    ctx.add(item, r[0], r[1], (ls, ve), None, None, r[2] + ['source:MICRO_checklist'])
                    break
            if ctx.has(item):
                break
    # skin / nipple / muscle (Tumor Extension block or old format)
    for item, rx in (('Skin', r'(?<![\w-])Skin'), ('Nipple', r'(?<![\w-])Nipple')):
        for s, e in micro:
            for vs, ve, ls in cg_label(w, s, e, rx):
                r = parse_skin_nipple(w[vs:ve], item)
                if r:
                    ctx.add(item, r[0], r[1], (ls, ve), None, None, r[2] + ['source:MICRO_checklist'])
                    break
            if ctx.has(item):
                break
    # invasive tumor size (checklist only; biopsy fragment sizes are not tumor size)
    for i, (kind, s, e) in enumerate(inv_blocks):
        for vs, ve, ls in cg_label(w, s, e, r'Tumor[\s.]+Size|Tumor[\s.]+extent|(?<![\w])Size'):
            v = w[vs:ve]
            if re.search(r'\d\s*(?:mm|cm)', v, I):
                r = parse_size(v, 'invasive carcinoma')
                if r:
                    ctx.add('size_of_invasive_carcinoma', r[0], r[1], (ls, ve), find_block_letters(v), ('invasive tumor %d' % (i + 1)) if len(inv_blocks) > 1 else None,
                            r[2] + ['source:MICRO_checklist'])
                break
    # margins
    cg_margins(ctx, micro, specs, bh)
    # lymph nodes
    cg_lymph(ctx, micro, ln_specs)
    # TNM
    cg_tnm(ctx, micro, bh)
    # ---------------- IHC ----------------
    for name, s, e in secs:
        if name in ('ADDENDUM', 'MICRO D', 'COMMENTS'):
            ihc_markers(ctx, s, e)
    # ---------------- FISH ----------------
    cg_fish(ctx, secs)
    # ---------------- free text fallbacks ----------------
    # free text: microscopic description + diagnosis lines (specimen headers such as
    # 'Breast, left, without calcification, core biopsy' are not findings)
    free_secs = list(micro) + [d for sp in specs for d in sp[3]]
    if not ctx.has('Microcalcification'):
        free_calcification(ctx, free_secs)
    if not ctx.has('Angiolymphatic_permeation'):
        free_tristate(ctx, free_secs, 'Angiolymphatic_permeation', r'lympho-?vascular[\s.]+(?:invasion|permeation|emboli)|angiolymphatic[\s.]+(?:invasion|permeation)|vascular[\s.]+invasion|lymphatic[\s.]+(?:invasion|emboli)')
    if not ctx.has('Perineural_invasion'):
        free_tristate(ctx, free_secs, 'Perineural_invasion', r'perineural[\s.]+invasion')
    if not ctx.has('Tumor_infiltrating_lymphocytes_(TILs)'):
        for s, e in free_secs:
            for ss, se in sentences(w, s, e):
                sent = w[ss:se]
                if re.search(r'\bTILs?\b|tumou?r[\s.-]+infiltrating[\s.]+lymphocyte', sent, I):
                    m = re.search(r'(?:TILs?|lymphocytes?)[^.]{0,30}?((?:over|more than|less than|<=|>=|<|>|about)?\s*\d{1,3}\s*%)', sent, I)
                    if m:
                        r = parse_tils(m.group(1))
                        if r:
                            ctx.add('Tumor_infiltrating_lymphocytes_(TILs)', r[0], tidy(sent), (ss, se), None, None, r[2] + ['source:free_text'])
                            break
            if ctx.has('Tumor_infiltrating_lymphocytes_(TILs)'):
                break
    if not specs:
        ctx.case_flags.append('no_DX_section')


def cg_margins(ctx, micro, specs, bh):
    w = ctx.work
    n = ctx.norm
    for s, e in micro:
        blocks = cg_blocks(ctx, s, e)
        for kind, bs, be in blocks:
            if kind in ('MARGINS', 'NEAREST MARGIN'):
                txt = w[bs:be]
                parts = cg_label(w, bs, be, r'Invasive[\s.]+Carcinoma|DCIS[\s.]+Margins|Margins?|Nearest[\s.]+margin')
                rs = []
                for vs, ve, ls in parts:
                    r = parse_margin(w[vs:ve])
                    if r:
                        rs.append((r, ls, ve))
                if not rs:
                    r = parse_margin(re.sub(r'^[-\d.\s]*(?:Margins|Nearest margin)\s*:?', '', txt, flags=I))
                    if r:
                        rs.append((r, bs, be))
                if rs:
                    cls = 'Not free' if any(x[0][0] == 'Not free' for x in rs) else rs[0][0][0]
                    flags = sorted(set(f for x in rs for f in x[0][2]))
                    ctx.add('Margins', cls, tidy(n[rs[0][1]:rs[-1][2]]), (rs[0][1], rs[-1][2]), find_block_letters(txt), None, flags + ['source:MICRO_checklist'])
                    return
        for vs, ve, ls in cg_label(w, s, e, r'(?<![\w])Margins|Nearest[\s.]+margin'):
            r = parse_margin(w[vs:ve])
            if r:
                ctx.add('Margins', r[0], r[1], (ls, ve), None, None, r[2] + ['source:MICRO_checklist'])
                return
    # DX: 'margin negative/positive/free'
    found_dx = False
    for hkey, lst in bh.items():
        for sp in lst:
            for a, b in sp[3]:
                m = re.search(r'margins?[\s.]+(negative|positive|free|involved|uninvolved)|(?:with[\s.]+)?(negative|positive|free|involved|uninvolved)[\s.]+(?:\w+[\s.]+)?margins?\b|(\d+(?:\.\d+)?\s*mm)[\s.]+to[\s.]+(?:the[\s.]+)?(?:inked[\s.]+)?\w*[\s.]*margin', w[a:b], I)
                if m:
                    v = m.group(1) or m.group(2) or ''
                    if v.lower() in ('negative', 'free', 'uninvolved') or m.group(3):
                        cls = 'Free'
                    else:
                        cls = 'Not free'
                    ctx.add('Margins', cls, tidy(m.group(0)), (a + m.start(), a + m.end()), None, hkey if len(bh) > 1 else None, ['source:DX'])
                    return
    # gross 'Nearest resection margin: free (2 mm ...)' (gross estimate only)
    for name, s, e in getattr(ctx, 'cg_secs', []):
        if name == 'GROSS D':
            for vs, ve, ls in cg_label(w, s, e, r'Nearest[\s.]+(?:resection[\s.]+)?margin'):
                r = parse_margin(w[vs:ve])
                if r:
                    ctx.add('Margins', r[0], r[1], (ls, ve), None, None, r[2] + ['source:gross_only'])
                    return


def cg_lymph(ctx, micro, ln_specs):
    w = ctx.work
    for s, e in micro:
        for vs, ve, ls in cg_label(w, s, e, r'Lymph[\s.]+node[\s.]+status'):
            v = w[vs:ve]
            v2 = re.sub(r'\(positive/total\)', '', v, flags=I)
            r = parse_ln(v2)
            if r:
                ctx.add('Lymph_node_status', r[0], r[1], (ls, ve), None, None, r[2] + ['source:MICRO_checklist'])
                return
        for kind, bs, be in cg_blocks(ctx, s, e):
            if kind == 'REGIONAL LYMPH NODES':
                txt = w[bs:be]
                mt = re.search(r'Number[\s.]+of[\s.]+(?:lymph[\s.]+nodes[\s.]+with[\s.]+)?(?:macro)?metasta\w*[^:]*:\s*(\d+)', txt, I)
                mx = re.search(r'Total[\s.]+number[\s.]+of[\s.]+lymph[\s.]+nodes[\s.]+examined[^:]*:\s*(\d+)', txt, I)
                if mt or mx:
                    pos = int(mt.group(1)) if mt else None
                    cls = 'Positive' if pos else ('Negative' if pos == 0 else None)
                    if cls:
                        ctx.add('Lymph_node_status', cls, tidy(txt)[:200], (bs, be), None, None, ['source:MICRO_checklist'])
                        return
    for h, hs, he, ds, name in ln_specs:
        for a, b in ds:
            v = w[a:b]
            r = None
            mfr = re.search(r'\((\d+)\s*/\s*(\d+)\)', v)
            l = v.lower()
            if re.search(r'negative|no[\s.]+metasta|free|unremarkable|reactive|benign', l) and not re.search(r'metastatic[\s.]+carcinoma|positive', l):
                fl = []
                if mfr and int(mfr.group(1)) > 0:
                    fl.append('ambiguous:fraction_denotes_negative_nodes(%s)' % mfr.group(0))
                r = ('Negative', tidy(v), fl)
            elif re.search(r'metasta|carcinoma|positive|isolated[\s.]+tumor', l):
                r = parse_ln(v)
                if r and r[0] == 'Negative' and re.search(r'metastatic[\s.]+carcinoma', l) and not re.search(r'isolated', l):
                    r = ('Positive', tidy(v), r[2] + ['conflict:fraction_vs_wording'])
            if r:
                ctx.add('Lymph_node_status', r[0], r[1], (hs, b), None, h if len(ln_specs) > 1 else None, r[2] + ['source:DX_LN_specimen'])


def cg_tnm(ctx, micro, bh):
    w = ctx.work
    n = ctx.norm
    # checklist pT / pN fields
    for s, e in micro:
        for item, rx, k in (('pT_Category', r'Primary[\s.]+Tumor[\s.]+\(pT\)', 'pT'), ('pN_Category', r'Regional[\s.]+Lymph[\s.]+Nodes[\s.]+\(pN\)', 'pN'),
                            ('pM_Category', r'Distant[\s.]+Metastasis[\s.]+\(pM\)', 'pM')):
            for vs, ve, ls in cg_label(w, s, e, rx):
                v = w[vs:ve]
                st = parse_stage(v if k != 'pN' else ' pT0' + v)
                if k in st:
                    ctx.add(item, st[k][0], st[k][1], (ls, ve), None, None, ['explicit_category_field'])
                elif re.search(r'not applicable|cannot be determined|not assessed', v, I):
                    ctx.add(item, 'Not applicable', tidy(v), (ls, ve), None, None, ['explicit_category_field'])
                break
    # stage strings in DX / MICRO
    found = []
    for hkey, lst in bh.items():
        for sp in lst:
            for a, b in sp[3]:
                for m in re.finditer(r'\b((?:y?r?[pP]?T(?:is|x|X|[0-4])(?:mi|[a-d])?(?:\s*\((?:m|\d)\))?N(?:x|X|[0-3])(?:mi|[a-c])?(?:\s*\((?:sn|i\+|i-|mol\+)\))*'
                                      r'|y?r?[pP]T(?:is|x|X|[0-4])(?:mi|[a-d])?(?:\s*\((?:m|\d)\))?(?![\w-]))(?:\s*\(\*\))?(?:M[01xX])?)', w[a:b]):
                    found.append((m.group(1), a + m.start(1), a + m.end(1), hkey if len(bh) > 1 else None))
    done = set()
    for code, s, e, tgt in found:
        if (code, tgt) in done:
            continue
        done.add((code, tgt))
        fl = []
        if not re.match(r'y?r?p', code):
            fl.append('stage_prefix_missing(p_assumed)')
        ctx.add('Pathological_TNM_stage', 'Measurable', code, (s, e), None, tgt, fl)
        st = parse_stage(code if re.match(r'y?r?p', code) else 'p' + code)
        for k, item in (('pT', 'pT_Category'), ('pN', 'pN_Category'), ('pM', 'pM_Category')):
            if k in st and not any(f.item == item and 'explicit_category_field' in f.flags for f in ctx.findings):
                ctx.add(item, st[k][0], st[k][1], (s, e), None, tgt, ['derived:from_TNM_stage'] + fl)
        if st['desc'] and not ctx.has('TNM_descriptors'):
            ctx.add('TNM_descriptors', sorted(st['desc']), code, (s, e), None, tgt, ['derived:from_TNM_stage'])


def cg_fish(ctx, secs):
    w = ctx.work
    n = ctx.norm
    res = [(s, e) for name, s, e in secs if name in ('RESULT', 'INTERPRETATION', 'COMMENTS', 'ADDENDUM', 'MICRO D', 'MATERIAL & METHOD')]
    cep = her = ratio = None
    cells = None
    for s, e in res:
        seg = w[s:e]
        if cells is None:
            m = re.search(r'(?:Tumor[\s.]+cells[\s.]+counted|Number[\s.]+of[\s.]+(?:tumor[\s.]+)?cells[\s.]+counted)\s*:?\s*(\d+)', seg, I)
            if m:
                cells = m.group(1)
        if cep is None:
            m = re.search(r'(?:Copy[\s.]+number[\s.]+of[\s.]+CEP[\s.]*17|Average[\s.]+(?:number[\s.]+of[\s.]+)?CEP[\s.]*17(?:[\s.]+signals?)?(?:[\s.]+per[\s.]+cell)?|CEP[\s.]*17[\s.]+(?:copy[\s.]+number|signals?[\s.]+per[\s.]+cell))\s*[:=]?\s*(\d+(?:\.\d+)?)', seg, I)
            if m:
                cep = (m.group(1), s + m.start(), s + m.end(), 'average' in m.group(0).lower() or 'per cell' in m.group(0).lower())
        if her is None:
            m = re.search(r'(?:Copy[\s.]+number[\s.]+of[\s.]+HER-?2|Average[\s.]+(?:number[\s.]+of[\s.]+)?HER-?2(?:[\s.]+signals?)?(?:[\s.]+per[\s.]+cell)?|HER-?2[\s.]+(?:copy[\s.]+number|signals?[\s.]+per[\s.]+cell))\s*[:=]?\s*(\d+(?:\.\d+)?)', seg, I)
            if m:
                her = (m.group(1), s + m.start(), s + m.end(), 'average' in m.group(0).lower() or 'per cell' in m.group(0).lower())
        if ratio is None:
            m = re.search(r'HER-?2\s*/\s*CEP[\s.]*17(?:[\s.]+ratio)?\s*[:=]?\s*(\d+(?:\.\d+)?)', seg, I)
            if m:
                ratio = (m.group(1), s + m.start(), s + m.end())
    percell = None
    for s, e in res:
        m = re.search(r'Copy[\s.]+number[\s.]+per[\s.]+cell\s*:?\s*(\d+(?:\.\d+)?)', w[s:e], I)
        if m:
            percell = m.group(1)
            break
    if cep:
        txt = cep[0] + (' (per cell)' if cep[3] else (' signals / %s cells' % cells if cells else ' signals'))
        ctx.add('FISH_CEP17', 'Measurable', txt, (cep[1], cep[2]), None, None, ['source:FISH'])
    if her:
        txt = her[0] + (' (per cell)' if her[3] else (' signals / %s cells' % cells if cells else ' signals'))
        if percell and not her[3]:
            txt += '; HER2 copy number per cell %s' % percell
        ctx.add('FISH_HER2', 'Measurable', txt, (her[1], her[2]), None, None, ['source:FISH'])
    if ratio:
        v = float(ratio[0])
        cls = 'Amplified' if v >= 2.0 else 'Not Amplified'
        fl = ['source:FISH']
        # ASCO/CAP 2018 group 2/3/4 interplay is reported in Txt
        grp = None
        for s, e in res:
            m = re.search(r'Group[\s.]+(\d)', w[s:e])
            if m:
                grp = m.group(1)
                break
        txt = ratio[0] + (' (ASCO/CAP group %s)' % grp if grp else '')
        if grp in ('2', '4') or (grp == '3' and v < 2):
            fl.append('ASCO/CAP_group%s:ratio_rule_differs_from_final_interpretation' % grp)
        ctx.add('FISH_HER2_Ratio', cls, txt, (ratio[1], ratio[2]), None, None, fl)


# ----------------------------------------------------------------------------
# candidate handling
# ----------------------------------------------------------------------------

# fallback from extended classes to the classes of the original candidates (generalization / NA)
FALLBACK = {
    'Suspicious': ['Not applicable'],
    'Not performed': ['Not applicable'],
    'Refer to previous report': ['Not applicable'],
    'Cannot be assessed': ['Not applicable'],
    'Flat': [],
    'Fibroadenoma': ['Others'],
    'Phyllodes tumor': ['Others'],
    'Fibroepithelial lesion': ['Others'],
    'Fibrocystic change': ['Others'],
    'Adenosis': ['Others'],
    'Metastatic carcinoma': ['Others'],
    'Intraductal papilloma with atypia': ['Intraductal papilloma', 'Others'],
    'Suspicious / atypical, not further classified': ['Others'],
    'Absent': ['Not identified'],
}


def stage_parent(cls):
    """pT4b -> pT4, ypN1a -> ypN1, pN0(i+) -> pN0 ..."""
    m = re.match(r'^(y?p[TNM])(is|x|\d)(.*)$', cls)
    if not m:
        return []
    out = []
    if m.group(3):
        out.append(m.group(1) + m.group(2))
    return out


WLW_ITEM_NAMES = {
    'Her-2/neu_status': 'Her_2_neu_status',
    'Ki-67_labeling_index': 'Ki_67_labeling_index',
    'Tumor_infiltrating_lymphocytes_(TILs)': 'Tumor_infiltrating_lymphocytes_TILs',
}


def _wlw_histologic_class(cls, report_mapping):
    """Map a lab_19 parser result through the authoritative report table."""

    if cls in HISTOLOGIC_TYPE_CLASS_SET:
        return cls
    if isinstance(cls, str) and cls in report_mapping:
        return report_mapping[cls]
    return OTHERS


class Candidates(object):
    """Adapt the WLW in-memory candidate catalog to the lab_19 parser."""

    def __init__(self, items, report_histologic_mapping):
        self.items = items
        self.report_histologic_mapping = report_histologic_mapping

    def canonical_name(self, item):
        name = WLW_ITEM_NAMES.get(item, item)
        return name if name in self.items else None

    def has(self, item):
        return self.canonical_name(item) is not None

    def meta(self, item):
        d = self.items[item]
        return {k: d.get(k) for k in ('appear_reportTypes', 'referenceType', 'optionTypes', 'has_numericalData')}

    def resolve(self, item, cls, text=None):
        """Return (cls_in_candidates, note or None)."""
        allowed = self.items[item]['DxResultCls']
        if item == 'Histologic_Type':
            resolved = _wlw_histologic_class(
                cls, self.report_histologic_mapping
            )
            if resolved in allowed:
                note = None if resolved == cls else 'normalized_histologic_type:%s->%s' % (cls, resolved)
                return resolved, note
        # The lab_24 catalog intentionally treats non-histologic items as free
        # text.  Keep the normalized lab_19 result instead of forcing it into a
        # non-existent candidate list.
        if not allowed:
            return cls, None
        if isinstance(cls, list):
            out, notes = [], []
            for c in cls:
                if c in allowed:
                    out.append(c)
                else:
                    r, note = self.resolve(item, c, text)
                    if isinstance(r, list):
                        r = r[0] if r else None
                    if r in ('Not applicable', 'Others') and len(cls) > 1:
                        # drop an unrepresentable value from a multi-value list instead of mixing in 'Not applicable'
                        notes.append('out_of_candidates:%s->dropped' % c)
                        continue
                    notes.append(note)
                    if r and r not in out:
                        out.append(r)
            if not out:
                out = ['Not applicable'] if 'Not applicable' in allowed else [allowed[0]]
            return out, ('; '.join(n for n in notes if n) or None)
        if cls in allowed:
            return cls, None
        chain = list(FALLBACK.get(cls, [])) + stage_parent(cls)
        for c in chain:
            if c in allowed:
                return c, 'out_of_candidates:%s->%s' % (cls, c)
        for c in ('Others', 'Not applicable'):
            if c in allowed:
                return c, 'out_of_candidates:%s->%s' % (cls, c)
        return allowed[0], 'out_of_candidates:%s->%s' % (cls, allowed[0])


# ----------------------------------------------------------------------------
# main per-case routine
# ----------------------------------------------------------------------------

def postprocess(ctx):
    """Cross-item consistency: explicit fields beat values derived from the TNM string."""
    F = ctx.findings
    for item in ('TNM_descriptors', 'pT_Category', 'pN_Category', 'pM_Category'):
        explicit = [f for f in F if f.item == item and not any(x.startswith('derived:') for x in f.flags)]
        derived = [f for f in F if f.item == item and any(x.startswith('derived:') for x in f.flags)]
        if not explicit or not derived:
            continue
        for d in derived:
            same = [e for e in explicit if e.target == d.target or e.target is None or d.target is None]
            if not same:
                continue
            e = same[0]
            ev = e.cls if not isinstance(e.cls, list) else sorted(e.cls)
            dv = d.cls if not isinstance(d.cls, list) else sorted(d.cls)
            if ev != dv and not (isinstance(ev, list) and ev == ['Not applicable'] and not dv):
                e.flags.append('report_internal_conflict:field(%s)_vs_TNM_string(%s)->field' % (
                    ','.join(ev) if isinstance(ev, list) else ev, ','.join(dv) if isinstance(dv, list) else dv))
            F.remove(d)
    # lymph node status from pN when not stated
    if not any(f.item == 'Lymph_node_status' for f in F):
        for f in [f for f in F if f.item == 'pN_Category']:
            m = re.match(r'y?pN(x|0|1|2|3)', f.cls)
            if not m or m.group(1) == 'x':
                continue
            cls = 'Negative' if m.group(1) == '0' else 'Positive'
            fl = ['derived:from_pN_category(%s)' % f.cls]
            if '(i+)' in f.cls:
                fl.append('isolated_tumor_cells(pN0(i+))')
            ctx.add('Lymph_node_status', cls, f.cls, f.span, None, f.target, fl)


ITEM_ORDER = None


def decompose_case(case, cands, log):
    ctx = CaseCtx(case)
    hosp = (case.get('hospital') or '').upper()
    if not ctx.norm:
        ctx.procs = []
        ctx.case_flags.append('empty_report')
    elif hosp == 'VGHTC' or re.search(r'Pathologic diagnosis\s*:', ctx.raw):
        vg_decompose(ctx)
    else:
        cg_decompose(ctx)
    postprocess(ctx)

    # report type / subtypes
    subtypes = []
    rtype = 'Biopsy'
    for name, rt in ctx.procs:
        if name not in subtypes:
            subtypes.append(name)
        if rt == 'Surgical':
            rtype = 'Surgical'
    if not ctx.procs:
        surg_items = {'Margins', 'pT_Category', 'Pathological_TNM_stage', 'Lymph_node_status', 'Tumor_focality'}
        rtype = 'Surgical' if any(f.item in surg_items for f in ctx.findings) else 'Biopsy'
        ctx.case_flags.append('reportType_inferred_from_items(no_procedure_in_specimen_header)')

    # group / dedupe / resolve candidates
    by_item = collections.OrderedDict()
    for f in ctx.findings:
        original_item = f.item
        item = cands.canonical_name(original_item)
        if item is None:
            log['unknown_items'][original_item] += 1
            continue
        f.item = item
        by_item.setdefault(item, []).append(f)
    dx = collections.OrderedDict()
    order_items = list(cands.items.keys())
    for item in sorted(by_item, key=lambda k: order_items.index(k)):
        lst = by_item[item]
        if item == 'Histologic_Type' and len(lst) > 1:
            # several benign / negative specimens (e.g. frozen-section margins) -> one entry listing the targets
            merged = []
            for f in lst:
                same = next((m for m in merged if m.cls == f.cls and f.cls in ('Negative for malignancy', 'Unremarkable')), None)
                if same:
                    same.target = ' | '.join(x for x in (same.target, f.target) if x)
                else:
                    merged.append(f)
            lst = merged
        uniq = []
        for f in lst:
            key = (json.dumps(f.cls), f.target)
            dup = next((u for u in uniq if (json.dumps(u.cls), u.target) == key), None)
            if dup:
                continue
            same_t = [u for u in uniq if u.target == f.target]
            if same_t:
                for u in same_t:
                    tag = 'conflicting_values_same_target'
                    if tag not in u.flags:
                        u.flags.append(tag)
                f.flags.append('conflicting_values_same_target')
            uniq.append(f)
        entries = []
        for i, f in enumerate(uniq):
            cls, note = cands.resolve(item, f.cls, f.txt)
            flags = list(f.flags)
            if note:
                flags.append(note)
                log['out_of_candidates'][item][json.dumps(f.cls, ensure_ascii=False)] += 1
                log['out_of_candidates_cases'][item].setdefault(json.dumps(f.cls, ensure_ascii=False), []).append(case.get('case_id'))
            meta = cands.meta(item)
            if rtype not in (meta.get('appear_reportTypes') or []):
                log['reportType_not_in_appear'][item][rtype] += 1
            if meta.get('optionTypes') == 'multiple' and not isinstance(cls, list):
                cls = [cls]
            raw = ctx.norm[f.span[0]:f.span[1]]
            e = collections.OrderedDict()
            e['idx'] = i
            e['DxResultCls'] = cls
            e['DxResultTxt'] = f.txt if isinstance(f.txt, str) else str(f.txt)
            e['DxResultRawTxt'] = raw
            e['referenceBlock'] = f.block
            e['target'] = f.target
            e['flags'] = flags
            for k, v in meta.items():
                e[k] = v
            entries.append(e)
            for fl in flags:
                log['flag_counts'][re.sub(r'\(.*', '', fl.split(':')[0] + ':' + (fl.split(':')[1] if ':' in fl else ''))[:80]] += 1
        dx[item] = entries
    sr = collections.OrderedDict()
    sr['reportType'] = rtype
    sr['reportSubTypes'] = subtypes
    sr['DxItems'] = dx
    if ctx.case_flags:
        log['case_flags'][case.get('case_id')] = ctx.case_flags
    return sr


def _component_version(config: dict[str, Any]) -> str:
    version = config.get('component_version')
    if not isinstance(version, str) or not version:
        raise ValueError('report_decompose config requires component_version')
    return version


def _new_log() -> dict[str, Any]:
    return {
        'unknown_items': collections.Counter(),
        'out_of_candidates': collections.defaultdict(collections.Counter),
        'out_of_candidates_cases': collections.defaultdict(dict),
        'reportType_not_in_appear': collections.defaultdict(collections.Counter),
        'flag_counts': collections.Counter(),
        'case_flags': collections.OrderedDict(),
        'secondary_findings_dropped': collections.Counter(),
    }


def _example_artifact(source: dict[str, Any], producer: str) -> dict[str, Any]:
    """Keep the public contract example independent of external references."""

    case = deepcopy(source['case_list'][0])
    case_id = case['case_id']
    records: dict[str, dict[str, Any]] = {}
    for index, name in enumerate(source['DxItem_list']):
        records[name] = {
            'dx_pair_id': f'{case_id}-example-dx-{index + 1:03d}',
            'source_report_id': f'{case_id}-example-report',
            'DxResultCls': (
                OTHERS if name == 'Histologic_Type' else 'Not implemented'
            ),
            'DxResultTxt': 'Example stub; replace with Person A implementation.',
            'DxResultRawTxt': None,
            'referenceBlock': None,
            'referenceType': [],
            'referenceWSI': [],
            'appear_reportTypes': [],
            'optionTypes': 'example',
            'has_numericalData': False,
        }
    case['structured_report'] = {
        'reportType': None,
        'reportSubTypes': [],
        'DxItems': records,
    }
    for block in case['tissue_blocks']:
        for stain in block['stains']:
            stain['roi_num'] = 0
            stain['roi_list'] = []
    return {
        'contract': 'D.DxPairs',
        'schema_version': '2.0',
        'artifact_id': f'D-example-{case_id}',
        'case_id': case_id,
        'producer': producer,
        'payload': {
            'data_mode': 'inference',
            'DxItem_list': list(source['DxItem_list']),
            'reference_versions': {
                'example_stub': {
                    'implemented': False,
                    'purpose': 'contract smoke test',
                }
            },
            'case_list': [case],
        },
    }


def _stated_blocks(value: Any) -> list[str]:
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    blocks: list[str] = []
    for raw in values:
        for block in re.split(r'\s*(?:,|\band\b|&)\s*', str(raw), flags=I):
            block = block.strip()
            if block and block not in blocks:
                blocks.append(block)
    return blocks


def _reference_wsi_ids(
    finding: dict[str, Any],
    source_case: dict[str, Any],
    definition: dict[str, Any],
) -> list[str]:
    stated_blocks = set(_stated_blocks(finding.get('referenceBlock')))
    allowed = {str(item).upper() for item in definition.get('referenceType', [])}
    selected: list[str] = []
    for block in source_case['tissue_blocks']:
        if stated_blocks and str(block['block_id']) not in stated_blocks:
            continue
        for stain in block['stains']:
            if allowed and str(stain['stain_type']).upper() not in allowed:
                continue
            selected.append(stain['stain_id'])
    return selected


def _reference_wsi_status(
    finding: dict[str, Any],
    source_case: dict[str, Any],
    definition: dict[str, Any],
    reference_wsi: list[str],
) -> str:
    """Explain an empty referenceWSI (which downstream treats as every WSI)."""

    if reference_wsi:
        return 'matched'
    stated_blocks = set(_stated_blocks(finding.get('referenceBlock')))
    known_blocks = {str(block['block_id']) for block in source_case['tissue_blocks']}
    if stated_blocks and not stated_blocks & known_blocks:
        return 'no_stated_block_match_all_wsi'
    return 'no_reference_type_match_all_wsi'


def _reference_blocks(
    finding: dict[str, Any],
    reference_wsi: list[str],
    source_case: dict[str, Any],
) -> list[str] | None:
    stated = _stated_blocks(finding.get('referenceBlock'))
    if stated:
        return stated
    selected = set(reference_wsi)
    blocks = [
        str(block['block_id'])
        for block in source_case['tissue_blocks']
        if str(block['block_id'])
        and any(stain['stain_id'] in selected for stain in block['stains'])
    ]
    return list(dict.fromkeys(blocks)) or None


def _structured_case(
    source_case: dict[str, Any],
    parsed: dict[str, Any],
    requested: list[str],
    catalog: dict[str, Any],
    log: dict[str, Any],
) -> dict[str, Any]:
    records: dict[str, dict[str, Any]] = {}
    case_id = source_case['case_id']
    for requested_index, item in enumerate(requested, start=1):
        findings = parsed['DxItems'].get(item, [])
        if not findings:
            continue
        finding = findings[0]
        if len(findings) > 1:
            log['secondary_findings_dropped'][item] += len(findings) - 1
        definition = catalog[item]
        reference_wsi = _reference_wsi_ids(finding, source_case, definition)
        reference_status = _reference_wsi_status(
            finding, source_case, definition, reference_wsi
        )
        if reference_status != 'matched':
            # An empty referenceWSI means "every WSI" downstream; make the fallback visible.
            log['case_flags'].setdefault(case_id, []).append(f'{item}:{reference_status}')
            logging.getLogger(__name__).warning(json.dumps({
                'event': 'reference_wsi_fallback_all_wsi',
                'case_id': case_id,
                'dx_item': item,
                'reference_wsi_status': reference_status,
            }, ensure_ascii=True))
        result_text = finding['DxResultTxt']
        raw_result_text = finding['DxResultRawTxt']
        if item == 'Histologic_Type':
            result_text = canonicalize_label_text(result_text)
            raw_result_text = canonicalize_label_text(raw_result_text)
        records[item] = {
            'dx_pair_id': f'{case_id}-dx-{requested_index:03d}',
            'source_report_id': f'{case_id}-report',
            'DxResultCls': finding['DxResultCls'],
            'DxResultTxt': result_text,
            'DxResultRawTxt': raw_result_text,
            'referenceBlock': _reference_blocks(
                finding, reference_wsi, source_case
            ),
            'referenceType': list(definition.get('referenceType', [])),
            'referenceWSI': reference_wsi,
            'referenceWSI_status': reference_status,
            'appear_reportTypes': list(definition.get('appear_reportTypes', [])),
            'optionTypes': definition['optionTypes'],
            'has_numericalData': definition['has_numericalData'],
        }

    case = deepcopy(source_case)
    case['structured_report'] = {
        'reportType': parsed['reportType'],
        'reportSubTypes': list(parsed['reportSubTypes']),
        'DxItems': records,
    }
    for block in case['tissue_blocks']:
        for stain in block['stains']:
            stain['roi_num'] = 0
            stain['roi_list'] = []
    return case


def _audit(case: dict[str, Any], parsed: dict[str, Any], log: dict[str, Any]) -> None:
    """Log parser diagnostics without report text or extracted values."""

    logging.getLogger(__name__).info(json.dumps({
        'event': 'rule_report_decompose_complete',
        'case_id': case['case_id'],
        'hospital': case['hospital'],
        'report_type': parsed['reportType'],
        'dx_items': list(parsed['DxItems']),
        'unknown_items': dict(log['unknown_items']),
        'secondary_findings_dropped': dict(log['secondary_findings_dropped']),
        'case_flags': list(log['case_flags'].get(case['case_id'], [])),
    }, ensure_ascii=True))


def build_artifact(
    source: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    producer = _component_version(config)
    if config.get('mode') == 'example':
        return _example_artifact(source, producer)

    candidate_reference, candidate_provenance = load_dx_candidates(
        config['dx_candidates_path'],
        integrity_mode=config.get('asset_integrity', 'enforce'),
    )
    report_mapping, report_mapping_provenance = load_report_histologic_mapping(
        config['histologic_report_mapping_path'],
        integrity_mode=config.get('asset_integrity', 'enforce'),
    )
    full_catalog = candidate_reference['DxItems']
    requested = source['DxItem_list']
    unknown = [name for name in requested if name not in full_catalog]
    if unknown:
        raise ValueError(f'CaseList requests unknown DxItems: {unknown}')

    source_case = source['case_list'][0]
    log = _new_log()
    parsed = decompose_case(
        source_case,
        Candidates(full_catalog, report_mapping),
        log,
    )
    case = _structured_case(source_case, parsed, requested, full_catalog, log)
    _audit(source_case, parsed, log)
    case_id = case['case_id']
    return {
        'contract': 'D.DxPairs',
        'schema_version': '2.0',
        'artifact_id': f'D-{case_id}',
        'case_id': case_id,
        'producer': producer,
        'payload': {
            'data_mode': 'inference',
            'DxItem_list': list(requested),
            'reference_versions': {
                'dx_candidates': candidate_provenance,
                'histologic_type_report_mapping': report_mapping_provenance,
                'report_decomposer': {
                    'algorithm': 'lab19-rule-based-v4.0',
                    'source': 'lab_19/metadata/analysis/report_decomposer.py',
                    'source_sha256': LAB19_SOURCE_SHA256,
                    'model_used': False,
                },
            },
            'case_list': [case],
        },
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    args = cli_parser('Person A: rule-based CaseList to D.DxPairs').parse_args()
    if len(args.input) != 1:
        raise ValueError('report_decompose accepts exactly one CaseList input')
    source = load_case_list_input(args.input[0], single_case=True)
    config = load_config(args.config)
    write_artifact(build_artifact(source, config), args.output, 'D.DxPairs')


if __name__ == '__main__':
    main()
