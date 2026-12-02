"""PII anonymization for resumes.

Pure-Python (regex + heuristics) so it runs anywhere with zero dependencies.
An optional BERT NER model (see ``ml.py``) can add person/location detection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class Redaction:
    label: str
    original: str
    start: int
    end: int
    replacement: str


@dataclass
class AnonymizationResult:
    text: str
    redactions: List[Redaction] = field(default_factory=list)

    def counts(self) -> dict:
        out: dict = {}
        for r in self.redactions:
            out[r.label] = out.get(r.label, 0) + 1
        return out


_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_DATE = (
    rf"(?:\d{{1,2}}[/.\-]\d{{1,2}}[/.\-]\d{{2,4}}|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\.?,?\s+\d{{4}}|"
    rf"{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}})"
)

# (label, compiled regex, replacement). Order does not matter: overlaps are
# resolved by span length.
_PATTERNS: List[Tuple[str, "re.Pattern[str]", str]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    (
        "URL",
        re.compile(
            r"(?:https?://|www\.)[^\s)>\]]+|"
            r"\b(?:linkedin\.com|github\.com|gitlab\.com|twitter\.com|x\.com|"
            r"facebook\.com|instagram\.com)/[^\s)>\]]+",
            re.I,
        ),
        "[URL]",
    ),
    (
        "DOB",
        re.compile(
            rf"\b(?:date\s+of\s+birth|d\.?o\.?b\.?|born(?:\s+on)?)\s*[:\-]?\s*{_DATE}",
            re.I,
        ),
        "[DOB]",
    ),
    (
        "AGE",
        re.compile(r"\bage[d]?\s*[:\-]?\s*\d{2}\b|\b\d{2}\s*[- ]?(?:years?|yrs?)[- ]old\b", re.I),
        "[AGE]",
    ),
    (
        "PERSONAL_FIELD",
        re.compile(
            r"\b(?:gender|sex|marital\s+status|nationality|citizenship|religion|caste|"
            r"ethnicity|race|(?:father|mother|husband|wife|spouse)(?:'s|s)?\s+name|"
            r"passport\s*(?:no\.?|number)?)\s*[:\-]\s*[^\n]+",
            re.I,
        ),
        "[PERSONAL_FIELD]",
    ),
    (
        "ADDRESS",
        re.compile(
            r"\b(?:address|residence|permanent\s+address|current\s+address)\s*[:\-]\s*[^\n]+|"
            r"\b\d{1,5}\s+[A-Z][\w.]*(?:\s+[A-Z][\w.]*){0,3}\s+"
            r"(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Dr|Boulevard|Blvd|Nagar|Colony)\b\.?",
            re.I,
        ),
        "[ADDRESS]",
    ),
    ("TITLE", re.compile(r"\b(?:Mr|Mrs|Ms|Miss)\.?(?=\s)"), "[TITLE]"),
    (
        "PRONOUN",
        re.compile(r"\b(?:he|she|him|her|hers|his|himself|herself)\b", re.I),
        "[PRONOUN]",
    ),
    (
        "FAMILY",
        re.compile(
            r"\b(?:mother|father|mom|mum|dad|parent)\s+of\s+(?:\w+(?:\s+(?:children|kids|sons|daughters))?)",
            re.I,
        ),
        "[FAMILY]",
    ),
    (
        "MARITAL",
        re.compile(r"\b(?:married|unmarried|divorced|widowed|pregnan\w+)\b", re.I),
        "[MARITAL]",
    ),
]

_PHONE_CANDIDATE = re.compile(r"(?<![\w.])\+?\d[\d\s().\-]{8,17}\d(?![\w])")
_NAME_LINE = re.compile(r"^[A-Z][a-zA-Z'’\-]+(?:\s+[A-Z][a-zA-Z.'’\-]+){1,3}$")
_NAME_LABEL = re.compile(r"\bname\s*[:\-]\s*([A-Z][^\n,|]{2,60})", re.I)
_NON_NAME_HEADERS = {
    "curriculum vitae", "resume", "résumé", "education", "skills", "projects",
    "experience", "certifications", "work experience", "summary", "objective",
}


def _phone_spans(text: str) -> Iterable[Tuple[int, int, str]]:
    for m in _PHONE_CANDIDATE.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 10 <= len(digits) <= 13:
            yield m.start(), m.end(), "PHONE"


def _detect_names(text: str, extra_names: Iterable[str]) -> List[str]:
    names: List[str] = [n.strip() for n in extra_names if n and n.strip()]
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Header line: first non-empty line that looks like "Firstname Lastname".
        if (
            _NAME_LINE.match(line)
            and not any(ch.isdigit() for ch in line)
            and line.lower() not in _NON_NAME_HEADERS
        ):
            names.append(line)
        break
    for m in _NAME_LABEL.finditer(text):
        names.append(m.group(1).strip())
    seen, out = set(), []
    for n in names:
        if n.lower() not in seen:
            seen.add(n.lower())
            out.append(n)
    return out


def _name_spans(text: str, names: List[str]) -> Iterable[Tuple[int, int, str]]:
    for full in names:
        for m in re.finditer(re.escape(full), text, re.I):
            yield m.start(), m.end(), "NAME"
        # Individual name parts (case-sensitive to limit false positives).
        for part in re.split(r"\s+", full):
            part = part.strip(".,")
            if len(part) >= 3 and part[0].isupper():
                for m in re.finditer(rf"\b{re.escape(part)}\b", text):
                    yield m.start(), m.end(), "NAME"


def anonymize(
    text: str,
    names: Optional[Iterable[str]] = None,
    extra_spans: Optional[Iterable[Tuple[int, int, str]]] = None,
) -> AnonymizationResult:
    """Redact PII and bias-carrying personal fields from ``text``.

    Args:
        text: raw resume or job-description text.
        names: names to always redact (in addition to auto-detected ones).
        extra_spans: additional ``(start, end, LABEL)`` spans, e.g. from the
            optional NER model.
    """
    spans: List[Tuple[int, int, str, str]] = []  # start, end, label, replacement
    for label, pat, repl in _PATTERNS:
        for m in pat.finditer(text):
            spans.append((m.start(), m.end(), label, repl))
    for s, e, label in _phone_spans(text):
        spans.append((s, e, label, "[PHONE]"))
    for s, e, label in _name_spans(text, _detect_names(text, names or [])):
        spans.append((s, e, label, "[NAME]"))
    for s, e, label in extra_spans or []:
        spans.append((s, e, label, f"[{label}]"))

    # Resolve overlaps: prefer longer spans, then earlier ones.
    spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    chosen: List[Tuple[int, int, str, str]] = []
    for s in spans:
        if all(s[1] <= c[0] or s[0] >= c[1] for c in chosen):
            chosen.append(s)
    chosen.sort(key=lambda s: s[0])

    out, last = [], 0
    redactions: List[Redaction] = []
    for start, end, label, repl in chosen:
        out.append(text[last:start])
        out.append(repl)
        redactions.append(Redaction(label, text[start:end], start, end, repl))
        last = end
    out.append(text[last:])
    return AnonymizationResult("".join(out), redactions)
