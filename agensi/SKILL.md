---
name: resume-bias-detector
summary: Scan resumes and job descriptions for gender, age, ethnicity, religion, family-status and disability bias cues, anonymize PII, and get a diversity-risk report.
version: 1.0.0
tags: [hr, hiring, recruiting, bias, anonymization, dei, compliance]
keywords: [resume anonymizer, blind hiring, job description bias, gender-coded language, PII redaction, diversity report, inclusive hiring]
use_cases:
  - Anonymize a stack of resumes before the hiring team screens them
  - Audit a job description for age-coded, gender-coded or exclusionary wording
  - Produce a per-document diversity-risk report and a CSV summary for a batch
description: Detects demographic bias cues in resumes and job descriptions, redacts personal identifiers (names, emails, phones, addresses, DOB, gender, nationality, religion, marital status, pronouns), and writes diversity-risk reports with suggested rewrites. Use this skill whenever the user mentions blind or anonymous resume screening, removing PII or personal info from a CV, checking a job posting for biased, gendered, ageist or exclusionary language, inclusive hiring, or a diversity or fairness audit of hiring documents, even if they do not name the skill.
---

# Resume Bias Detector & Anonymizer

Bundled Python tool (standard library only) that screens hiring documents for bias cues,
anonymizes resumes, and writes reports. It is a heuristic screening aid, not legal advice.

## When to use

- User wants resumes anonymized for blind screening.
- User wants a job description checked for biased or exclusionary wording.
- User wants a risk report for one document or a folder of documents.

## Setup

Requires Python 3.9+. No installs needed. All commands run from this skill's folder:

```bash
python scripts/rbd.py --help
```

Only if the user's input is a PDF: `pip install pypdf` (or ask for a .txt/.md copy).

## Workflow

1. **Identify the document type**: `resume` (default) or `jd` (job description).
2. **Run the right command.** Paths may be files or folders.

   | Goal | Command |
   |---|---|
   | Bias findings for one doc | `python scripts/rbd.py analyze FILE [--type jd] [--format json]` |
   | Anonymized copy | `python scripts/rbd.py anonymize FILE -o OUT.txt` |
   | Report + anonymized text | `python scripts/rbd.py report FILE [--type jd] -o OUTDIR` |
   | Whole folder + summary.csv | `python scripts/rbd.py batch FOLDER [--type jd] -o OUTDIR` |

3. **Pass `--name "Full Name"`** (repeatable) when the candidate's name is known; the tool
   also auto-detects a name on the first line or after a `Name:` label.
4. **Read the output** and summarize for the user:
   - risk level and score (low < 10, moderate < 30, high ≥ 30),
   - findings grouped by category with line numbers,
   - the suggested fix for each high/medium finding,
   - for job descriptions, the masculine/feminine coding balance.
5. **Offer a rewrite** of the flagged wording when analysing a job description, using the
   suggestions in the report. Keep the original meaning and requirements intact.
6. **Verify anonymization** by reading the anonymized text once. Check that the name, contact
   details and personal fields are gone and that skills, education and experience remain.

## Rules

- Never claim the output is a legal compliance determination. Say it is a screening aid.
- Findings are context-blind (e.g. "children" in a teaching role). Tell the user which hits look like
  false positives instead of silently dropping them.
- Do not guess or infer a candidate's gender, age, ethnicity or religion yourself. Only report
  what the tool found in the text.
- Keep original files untouched; write outputs to a separate folder.
- Do not upload candidate data anywhere. Everything runs locally.

## What it detects

See [references/categories.md](references/categories.md) for the category list, severity
weights, and known limitations.
