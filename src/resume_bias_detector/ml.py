"""Optional transformer layer (BERT / RoBERTa). Requires ``pip install .[ml]``.

* NER (``dslim/bert-base-NER``) finds person and location names that regexes miss.
* Zero-shot classification (``roberta-large-mnli``) flags sentences that carry
  demographic cues the rule lexicons do not cover.

Models are downloaded from the Hugging Face Hub on first use. This module is
imported lazily so the core package has no heavy dependencies.
"""

from __future__ import annotations

import re
from typing import List, Tuple

from .detector import Finding

DEFAULT_NER = "dslim/bert-base-NER"
DEFAULT_ZS = "roberta-large-mnli"
CUE_LABELS = {
    "gender": "this sentence reveals the person's gender",
    "age": "this sentence reveals the person's age",
    "ethnicity_nationality": "this sentence reveals the person's ethnicity or nationality",
    "religion": "this sentence reveals the person's religion",
    "family_status": "this sentence reveals marital or parental status",
}


def _require():
    try:
        from transformers import pipeline  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Transformer features need extra dependencies: pip install 'resume-bias-detector[ml]'"
        ) from exc
    from transformers import pipeline
    return pipeline


def ner_spans(text: str, model: str = DEFAULT_NER) -> List[Tuple[int, int, str]]:
    """Return ``(start, end, LABEL)`` spans for PER/LOC entities."""
    pipe = _require()("ner", model=model, aggregation_strategy="simple")
    label_map = {"PER": "NAME", "LOC": "LOCATION"}
    return [
        (e["start"], e["end"], label_map[e["entity_group"]])
        for e in pipe(text)
        if e["entity_group"] in label_map and e["score"] >= 0.85
    ]


def pick_top(labels, scores, threshold: float):
    """Return ``(label, score)`` of the best-scoring label if it clears ``threshold``."""
    best_label, best_score = max(zip(labels, scores), key=lambda t: t[1])
    return (best_label, best_score) if best_score >= threshold else None


def zero_shot_findings(text: str, model: str = DEFAULT_ZS, threshold: float = 0.9) -> List[Finding]:
    """Flag sentences the zero-shot model thinks leak a demographic cue.

    Zero-shot scores are high for *every* label on a sentence that leaks anything,
    so the model is only trusted to say "this sentence needs review". One flag is
    emitted per sentence, with the top label as a hint (not a verdict).
    """
    pipe = _require()("zero-shot-classification", model=model)
    inv = {v: k for k, v in CUE_LABELS.items()}
    out: List[Finding] = []
    for m in re.finditer(r"[^.\n!?]+[.!?]?", text):
        sent = m.group().strip()
        if len(sent) < 15:
            continue
        res = pipe(sent, candidate_labels=list(CUE_LABELS.values()), multi_label=True)
        top = pick_top(res["labels"], res["scores"], threshold)
        if top:
            label, score = top
            hint = inv[label].replace("_", " ")
            out.append(Finding("possible_cue", "low", sent, m.start(), m.end(),
                               text.count("\n", 0, m.start()) + 1, "zero_shot",
                               f"Model flagged this sentence (p={score:.2f}, best guess: {hint}); "
                               "review manually.", source="roberta"))
    return out