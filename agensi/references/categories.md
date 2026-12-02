# Categories, severity and limitations

| Category | Examples | Typical severity |
|---|---|---|
| gender | `Gender: Female`, Mr/Mrs/Ms, he/she, "must be male" | high / medium |
| age | DOB, stated age, "under 28", "digital native", very old graduation years | high / medium / low |
| ethnicity_nationality | `Nationality:`, `Caste:`, "native English speaker" | high |
| religion | `Religion:`, religious-affiliation words | high / medium |
| family_status | marital status, pregnancy/maternity, children, family names | high / medium / low |
| disability_health | disability or medical-condition mentions, "physically fit" | medium / low |
| photo | photo / passport-size photo | medium |
| exclusionary_language | "culture fit", "rockstar", "guys" | low |
| gender_coded_language | aggressive, competitive, dominant vs. supportive, collaborative (job descriptions only) | low |
| gendered_title | salesman, chairman, manpower | low |

Severity points: high 10, medium 5, low 2. Score capped at 100.

## Anonymizer placeholders

`[NAME] [EMAIL] [PHONE] [URL] [ADDRESS] [DOB] [AGE] [PERSONAL_FIELD] [TITLE] [PRONOUN] [FAMILY] [MARITAL]`

## Limitations

- English only; regex and lexicon based, so context-blind.
- Name detection depends on layout (first line or `Name:` label). Use `--name` otherwise.
- PDF text extraction quality varies.
- Optional BERT/RoBERTa mode (`--ml`) requires `pip install torch transformers` and network
  access to download models. It is not needed for normal use.
