# Resume Bias Detector & Anonymizer

Find demographic bias cues in **resumes** and **job descriptions**, strip personal
identifiers before screening, and get a per-document **diversity-risk report**.

- **Anonymizer**: redacts names, emails, phones, URLs, addresses, DOB/age, gender and
  other personal fields, titles, and gendered pronouns.
- **Bias detector**: flags gender, age, ethnicity/nationality, religion, family-status and
  disability/health cues, exclusionary wording, and gender-coded language (job descriptions).
- **Reports**: Markdown + JSON per document, plus a CSV summary for batches.
- **Optional transformer layer**: BERT NER (`dslim/bert-base-NER`) for names/locations and
  RoBERTa zero-shot (`roberta-large-mnli`) for cues the rules miss.
- **Zero dependencies** for the core. Runs on Python 3.9+; Docker image included.

> This is a heuristic screening aid. It is not a legal or compliance determination, and it will
> produce both false positives and false negatives. Always keep a human in the loop.

## Install

```bash
git clone https://github.com/<mishraprabhat056-ctrl>/resume-bias-detector.git
cd resume-bias-detector
pip install .            # core
pip install ".[pdf]"     # + PDF input
pip install ".[ml]"      # + BERT / RoBERTa layer (downloads models on first use)
```

## Usage

```bash
# Detect bias cues (resume is the default type)
rbd analyze examples/sample_resume.txt
rbd analyze examples/sample_job_description.txt --type jd --format json

# Anonymize
rbd anonymize examples/sample_resume.txt -o anonymized.txt
rbd anonymize cv.txt --name "Jane Q. Doe"      # force-redact specific names

# Report folder (anonymized text + .md + .json)
rbd report examples/sample_resume.txt -o out/

# Whole folder → per-file reports + summary.csv
rbd batch ./resumes -o out/
rbd batch ./job_descriptions --type jd -o out/

# Add the transformer layer
rbd analyze cv.txt --ml
```

### Python API

```python
from resume_bias_detector import analyze, anonymize

clean = anonymize(open("cv.txt").read())
print(clean.text, clean.counts())

result = analyze(open("jd.txt").read(), doc_type="jd")
print(result.risk_score, result.risk_level, result.gender_coding)
for f in result.findings:
    print(f.line, f.severity, f.category, f.text, "->", f.suggestion)
```

### Docker

```bash
docker build -t rbd .                          # core
docker build --build-arg WITH_ML=1 -t rbd:ml . # with BERT/RoBERTa (larger image)
docker run --rm -v "$PWD":/data rbd analyze sample.txt
docker run --rm -v "$PWD":/data rbd batch ./resumes -o out
```

## Risk score

Each finding adds points by severity (high 10, medium 5, low 2), capped at 100.
Levels: **low** < 10, **moderate** < 30, **high** ≥ 30. Overlapping matches are merged,
keeping the most severe one.

## How it works

| Layer | What it does |
|---|---|
| Regex + heuristics | PII patterns, labelled personal fields, lexicons for bias cues |
| Header heuristics | Detects the candidate name (first line / `Name:` label) and redacts every occurrence |
| Gender-coding lexicon | Counts masculine/feminine-coded words in job ads (based on published research on gendered wording) |
| BERT NER *(optional)* | Person and location entities |
| RoBERTa zero-shot *(optional)* | Sentence-level demographic-cue detection |

## Limitations

- Name detection without `--ml` relies on resume layout; pass `--name` when in doubt.
- Lexicon hits are context-blind (e.g. "temple" in an institution name, "children" in a
  teaching role). Findings are suggestions to review, not verdicts.
- English only. PDF extraction quality depends on the source file.
- The transformer layer needs network access to download models the first time.

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT
