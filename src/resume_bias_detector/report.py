"""Render analysis/anonymization output as Markdown or JSON."""

from __future__ import annotations

import json
from typing import Optional

from .anonymizer import AnonymizationResult
from .detector import AnalysisResult

_BADGE = {"low": "🟢 Low", "moderate": "🟡 Moderate", "high": "🔴 High"}


def to_json(analysis: AnalysisResult, anon: Optional[AnonymizationResult] = None) -> str:
    data = analysis.to_dict()
    if anon is not None:
        data["redaction_counts"] = anon.counts()
    return json.dumps(data, indent=2, ensure_ascii=False)


def to_markdown(analysis: AnalysisResult, source: str = "document",
                anon: Optional[AnonymizationResult] = None) -> str:
    kind = "Job description" if analysis.doc_type == "jd" else "Resume"
    lines = [
        f"# Diversity-Risk Report: {source}",
        "",
        f"- **Document type:** {kind}",
        f"- **Risk level:** {_BADGE[analysis.risk_level]} (score {analysis.risk_score}/100)",
        f"- **Findings:** {len(analysis.findings)}",
    ]
    if analysis.gender_coding:
        g = analysis.gender_coding
        lines.append(f"- **Gender coding:** {g['label']} "
                     f"({g['masculine_words']} masculine / {g['feminine_words']} feminine words)")
    flagged = sum(1 for f in analysis.findings if f.source != "rules")
    if flagged:
        lines.append(f"- **Model flags for review:** {flagged} (not included in the score)")
    if anon is not None and analysis.doc_type == "resume":
        lines.append(f"- **Redactions applied:** {sum(anon.counts().values())}")
    lines.append("")
    if analysis.category_counts:
        lines += ["## By category", "", "| Category | Count |", "|---|---|"]
        for cat, n in sorted(analysis.category_counts.items(), key=lambda kv: -kv[1]):
            lines.append(f"| {cat.replace('_', ' ')} | {n} |")
        lines.append("")
        lines += ["## Findings", "", "| Line | Severity | Category | Text | Suggestion | Source |",
                  "|---|---|---|---|---|---|"]
        order = {"high": 0, "medium": 1, "low": 2}
        for f in sorted(analysis.findings, key=lambda f: (order[f.severity], f.line)):
            text = f.text.replace("|", "\\|").replace("\n", " ")[:60]
            lines.append(f"| {f.line} | {f.severity} | {f.category.replace('_', ' ')} | "
                         f"`{text}` | {f.suggestion} | {'model' if f.source != 'rules' else 'rules'} |")
    else:
        lines.append("No bias cues detected by the rule set.")
    lines += ["", "> Heuristic screening aid, not a legal or compliance determination. "
              "Review findings with a human."]
    return "\n".join(lines) + "\n"