"""Rule-based bias-cue detector for resumes and job descriptions.

Every finding carries a category, severity, location and a suggested fix.
Optional transformer signals (BERT/RoBERTa) can be merged in via ``ml.py``.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

SEVERITY_WEIGHT = {"high": 10, "medium": 5, "low": 2}
CATEGORIES = (
    "gender", "age", "ethnicity_nationality", "religion",
    "family_status", "disability_health", "photo", "exclusionary_language",
    "gender_coded_language", "gendered_title", "possible_cue",
)


@dataclass
class Finding:
    category: str
    severity: str
    text: str
    start: int
    end: int
    line: int
    rule: str
    suggestion: str
    source: str = "rules"


@dataclass
class AnalysisResult:
    doc_type: str
    findings: List[Finding] = field(default_factory=list)
    risk_score: int = 0
    risk_level: str = "low"
    category_counts: Dict[str, int] = field(default_factory=dict)
    gender_coding: Optional[Dict[str, object]] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass(frozen=True)
class _Rule:
    id: str
    category: str
    severity: str
    pattern: "re.Pattern[str]"
    applies: str  # "resume" | "jd" | "both"
    suggestion: str


def _r(id_, cat, sev, rx, applies, sug, flags=re.I) -> _Rule:
    return _Rule(id_, cat, sev, re.compile(rx, flags), applies, sug)


_RULES: List[_Rule] = [
    # ---- explicit personal fields -------------------------------------
    _r("gender_field", "gender", "high", r"\b(?:gender|sex)\s*[:\-]\s*\w+", "both",
       "Remove gender/sex fields; they are not job-relevant."),
    _r("marital_field", "family_status", "high", r"\bmarital\s+status\s*[:\-]\s*\w+", "both",
       "Remove marital status."),
    _r("nationality_field", "ethnicity_nationality", "high",
       r"\b(?:nationality|citizenship|ethnicity|race|caste)\s*[:\-]\s*[^\n,;|]+", "both",
       "Remove nationality/ethnicity/caste; ask only about work authorization if legally required."),
    _r("religion_field", "religion", "high", r"\breligion\s*[:\-]\s*[^\n,;|]+", "both",
       "Remove religion."),
    _r("family_name_field", "family_status", "high",
       r"\b(?:father|mother|husband|wife|spouse)(?:'s|s)?\s+name\b", "resume",
       "Remove family member names."),
    _r("dob", "age", "high", r"\b(?:date\s+of\s+birth|dob|d\.o\.b\.?|born\s+(?:on|in))\b", "both",
       "Remove date of birth."),
    _r("age_stated", "age", "high",
       r"\bage[d]?\s*[:\-]?\s*\d{2}\b|\b\d{2}\s*[- ]?(?:years?|yrs?)[- ]old\b", "both",
       "Remove stated age."),
    _r("age_cap", "age", "high",
       r"\b(?:under|below|not\s+older\s+than|maximum\s+age(?:\s+of)?|max\.?\s+age)\s*\d{2}\b",
       "jd", "Remove age limits; they are discriminatory in most jurisdictions."),
    _r("must_be_gender", "gender", "high",
       r"\bmust\s+be\s+(?:male|female|a\s+man|a\s+woman)\b|\b(?:male|female)\s+(?:candidates?|applicants?)\b",
       "jd", "Do not restrict by gender unless a legally recognised bona fide requirement exists."),
    _r("native_speaker", "exclusionary_language", "high",
       r"\bnative(?:[- ]english)?\s+speakers?\b", "jd",
       "Replace with a proficiency requirement, e.g. 'fluent/professional-level English'."),
    # ---- titles & pronouns -------------------------------------------
    _r("title", "gender", "medium", r"\b(?:Mr|Mrs|Ms|Miss)\.?(?=\s)", "both",
       "Drop honorifics.", flags=0),
    _r("pronoun_resume", "gender", "medium", r"\b(?:he|she|him|her|hers|his|himself|herself)\b",
       "resume", "Use first-person-neutral phrasing or anonymize pronouns."),
    _r("pronoun_jd", "gender", "low",
       r"\b(?:he\s*/\s*she|he\s+or\s+she|his\s*/\s*her|his\s+or\s+her)\b|\bthe\s+(?:successful\s+)?candidate\b[^.]{0,40}\b(?:he|his|him)\b",
       "jd", "Use 'they/their' or 'the candidate'."),
    _r("gendered_title", "gendered_title", "low",
       r"\b(?:chairman|salesman|salesmen|businessman|businessmen|foreman|policeman|fireman|"
       r"stewardess|waitress|manpower|man[- ]hours|mankind|workmanship|craftsman|spokesman|"
       r"housewife)\b", "both", "Use a gender-neutral term."),
    # ---- family status ------------------------------------------------
    _r("family_status_words", "family_status", "medium",
       r"\b(?:married|unmarried|divorced|widowed|pregnan\w+|maternity|paternity|"
       r"single\s+(?:mother|father|parent)|expecting\s+a\s+child)\b", "both",
       "Remove marital/parental status."),
    _r("children", "family_status", "low",
       r"\b(?:children|kids|family\s+(?:responsibilit\w+|commitments?))\b", "both",
       "Remove references to children/family obligations unless job-relevant."),
    _r("parent_of", "family_status", "medium",
       r"\b(?:mother|father|mom|mum|dad|parent)\s+of\s+(?:\w+(?:\s+(?:children|kids|sons|daughters))?)",
       "both", "Remove parental status."),
    _r("newborn", "family_status", "medium",
       r"\b(?:newborn|new\s+baby|infant\s+(?:son|daughter|child))\b", "both",
       "Remove references to infants or parental leave reasons."),
    _r("family_members", "family_status", "low",
       r"\b(?:my|her|his)\s+(?:son|daughter|husband|wife|spouse)\b", "resume",
       "Remove references to family members."),
    # ---- religion -----------------------------------------------------
    _r("religious_place", "religion", "low",
       r"\b(?:church|mosque|synagogue|gurdwara|temple(?!\s+university))\b", "both",
       "Religious venues can reveal affiliation; describe the volunteer work neutrally."),
    _r("religion_words", "religion", "medium",
       r"\b(?:christian|muslim|islamic|hindu|jewish|sikh|buddhist|catholic|protestant|atheist)\b",
       "both", "Remove religious affiliation unless it is the employer's lawful requirement."),
    # ---- photo --------------------------------------------------------
    _r("photo", "photo", "medium", r"\b(?:photo|photograph|passport[- ]size)\b", "both",
       "Do not include or request photos."),
    # ---- disability ---------------------------------------------------
    _r("disability", "disability_health", "medium",
       r"\b(?:disabilit\w+|disabled|wheelchair|handicap\w*|chronic\s+(?:illness|condition)|"
       r"medical\s+condition|mental\s+(?:health|illness)|health\s+status)\b", "both",
       "Remove health/disability information; state essential job functions instead."),
    _r("physical_req", "disability_health", "low",
       r"\bphysically\s+(?:fit|demanding|strong)\b", "jd",
       "Describe essential physical tasks explicitly (e.g. 'lift 20 kg') instead."),
    # ---- age-coded language (JD) -------------------------------------
    _r("age_coded", "age", "medium",
       r"\b(?:digital\s+natives?|young|youthful|energetic|high[- ]energy|recent\s+graduates?|"
       r"fresh\s+graduates?|new\s+grads?|mature|seasoned|overqualified)\b", "jd",
       "Describe skills/outcomes rather than age-coded traits."),
    # ---- exclusionary / culture ---------------------------------------
    _r("culture_fit", "exclusionary_language", "low", r"\bculture[- ]fit\b", "jd",
       "Prefer 'values alignment' or 'culture add' with concrete criteria."),
    _r("bro_words", "exclusionary_language", "low", r"\b(?:rock\s*stars?|ninjas?|gurus?|wizards?|guys)\b",
       "jd", "Use plain role language (e.g. 'expert', 'team')."),
]

_GENDERED_TITLE_FIX = {
    "chairman": "chairperson", "salesman": "salesperson", "salesmen": "salespeople",
    "businessman": "businessperson", "businessmen": "business people",
    "foreman": "supervisor", "policeman": "police officer", "fireman": "firefighter",
    "stewardess": "flight attendant", "waitress": "server", "manpower": "workforce",
    "man-hours": "person-hours", "man hours": "person-hours", "mankind": "humanity",
    "workmanship": "craftsmanship", "craftsman": "craftsperson", "spokesman": "spokesperson",
    "housewife": "homemaker",
}

_MASCULINE = re.compile(
    r"\b(?:aggress\w*|ambitio\w*|assert\w*|autonom\w*|boast\w*|champion\w*|compet\w*|"
    r"confiden\w*|courag\w*|decisive\w*|determin\w*|domina\w*|fearless|forceful|headstrong|"
    r"independen\w*|outspoken|persist\w*|self-reliant|self-sufficien\w*|superior|ninja|"
    r"rock\s*star|fight\w*|hard-?driving)\b", re.I)
_FEMININE = re.compile(
    r"\b(?:affectionate|cheer\w*|collaborat\w*|compassion\w*|considerate|cooperat\w*|"
    r"dependab\w*|empath\w*|gentle|interpersonal|loyal\w*|nurtur\w*|pleasant|polite|"
    r"sensitiv\w*|supportive|sympath\w*|tender\w*|warm\w*)\b", re.I)

_EDU_LINE = re.compile(r"\b(?:b\.?tech|b\.?e\b|b\.?sc|b\.?a\b|bachelor|master|m\.?tech|m\.?sc|mba|ph\.?d|"
                       r"degree|university|college|school|graduat\w+|education)\b", re.I)
_YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _add(findings: List[Finding], text: str, m: "re.Match[str]", rule: _Rule) -> None:
    matched = m.group()
    sug = rule.suggestion
    if rule.id == "gendered_title":
        fix = _GENDERED_TITLE_FIX.get(matched.lower())
        if fix:
            sug = f"Use '{fix}'."
    findings.append(Finding(rule.category, rule.severity, matched, m.start(), m.end(),
                            _line_of(text, m.start()), rule.id, sug))


def _dedupe(findings: List[Finding]) -> List[Finding]:
    """Drop overlapping findings, keeping the most severe (then longest)."""
    order = {"high": 0, "medium": 1, "low": 2}
    ranked = sorted(findings, key=lambda f: (order[f.severity], -(f.end - f.start), f.start))
    kept: List[Finding] = []
    for f in ranked:
        if all(f.end <= k.start or f.start >= k.end for k in kept):
            kept.append(f)
    return sorted(kept, key=lambda f: f.start)


def analyze(
    text: str,
    doc_type: str = "resume",
    current_year: Optional[int] = None,
    extra_findings: Optional[List[Finding]] = None,
) -> AnalysisResult:
    """Scan ``text`` for bias cues.

    ``doc_type`` is ``"resume"`` or ``"jd"`` (job description).
    """
    if doc_type not in ("resume", "jd"):
        raise ValueError("doc_type must be 'resume' or 'jd'")
    year = current_year or _dt.date.today().year
    findings: List[Finding] = []

    for rule in _RULES:
        if rule.applies not in ("both", doc_type):
            continue
        for m in rule.pattern.finditer(text):
            _add(findings, text, m, rule)

    # Age proxy: very old education dates on a resume.
    if doc_type == "resume":
        for lm in re.finditer(r"[^\n]+", text):
            line = lm.group()
            if _EDU_LINE.search(line):
                for ym in _YEAR.finditer(line):
                    if year - int(ym.group()) >= 25:
                        s = lm.start() + ym.start()
                        findings.append(Finding(
                            "age", "low", ym.group(), s, s + 4, _line_of(text, s),
                            "old_education_year",
                            "Education dates can reveal age; consider omitting years older than ~15."))

    gender_coding = None
    if doc_type == "jd":
        masc = list(_MASCULINE.finditer(text))
        fem = list(_FEMININE.finditer(text))
        for m in masc:
            findings.append(Finding("gender_coded_language", "low", m.group(), m.start(), m.end(),
                                    _line_of(text, m.start()), "masculine_coded",
                                    "Masculine-coded word; consider a neutral alternative."))
        for m in fem:
            findings.append(Finding("gender_coded_language", "low", m.group(), m.start(), m.end(),
                                    _line_of(text, m.start()), "feminine_coded",
                                    "Feminine-coded word; balance with neutral wording."))
        diff = len(masc) - len(fem)
        label = "masculine-coded" if diff >= 3 else "feminine-coded" if diff <= -3 else "balanced"
        gender_coding = {"masculine_words": len(masc), "feminine_words": len(fem), "label": label}

    # Rule findings are de-duplicated among themselves. Model (BERT/RoBERTa)
    # flags are shown only where no rule finding overlaps the sentence, and they
    # never count towards the risk score: they are prompts for human review.
    rule_findings = _dedupe(findings)
    model_findings = [
        f for f in (extra_findings or [])
        if not any(r.start < f.end and r.end > f.start for r in rule_findings)
    ]
    findings = sorted(rule_findings + model_findings, key=lambda f: f.start)

    score = min(100, sum(SEVERITY_WEIGHT[f.severity] for f in rule_findings))
    level = "low" if score < 10 else "moderate" if score < 30 else "high"
    counts: Dict[str, int] = {}
    for f in findings:
        counts[f.category] = counts.get(f.category, 0) + 1
    return AnalysisResult(doc_type, findings, score, level, counts, gender_coding)