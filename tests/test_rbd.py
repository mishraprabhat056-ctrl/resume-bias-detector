import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from resume_bias_detector import analyze, anonymize  # noqa: E402
from resume_bias_detector.detector import Finding  # noqa: E402
from resume_bias_detector.report import to_markdown  # noqa: E402

RESUME = (ROOT / "examples" / "sample_resume.txt").read_text()
JD = (ROOT / "examples" / "sample_job_description.txt").read_text()


class AnonymizerTests(unittest.TestCase):
    def setUp(self):
        self.out = anonymize(RESUME).text

    def test_contact_info_removed(self):
        for s in ("priya.sharma@example.com", "98765 43210", "linkedin.com/in", "github.com/priya"):
            self.assertNotIn(s, self.out)

    def test_name_removed_everywhere(self):
        self.assertNotIn("Priya", self.out)
        self.assertNotIn("Sharma", self.out)

    def test_personal_fields_removed(self):
        for s in ("Female", "Married", "Hindu", "Indian", "14/03/1999", "MG Road"):
            self.assertNotIn(s, self.out)

    def test_pronouns_and_title_removed(self):
        self.assertNotIn(" She ", self.out)
        self.assertIn("[PRONOUN]", self.out)

    def test_skills_preserved(self):
        for s in ("Python", "SQL", "Tableau", "B.Tech"):
            self.assertIn(s, self.out)

    def test_numbers_not_mistaken_for_phone(self):
        txt = "Analyzed 80,000+ listings in 2023-2024 with 95% accuracy."
        self.assertEqual(anonymize(txt).text, txt)

    def test_explicit_name(self):
        self.assertEqual(anonymize("Contact Zed Qux today", names=["Zed Qux"]).text, "Contact [NAME] today")


class DetectorTests(unittest.TestCase):
    def test_resume_categories(self):
        res = analyze(RESUME, "resume", current_year=2026)
        cats = set(res.category_counts)
        for c in ("gender", "age", "family_status", "religion", "ethnicity_nationality"):
            self.assertIn(c, cats)
        self.assertEqual(res.risk_level, "high")

    def test_clean_resume_low_risk(self):
        clean = "Data analyst. Skills: Python, SQL. Built dashboards that cut reporting time."
        res = analyze(clean, "resume")
        self.assertEqual(res.findings, [])
        self.assertEqual(res.risk_level, "low")

    def test_jd_findings(self):
        res = analyze(JD, "jd")
        rules = {f.rule for f in res.findings}
        for r in ("age_cap", "native_speaker", "gendered_title", "age_coded", "culture_fit"):
            self.assertIn(r, rules)
        self.assertEqual(res.gender_coding["label"], "masculine-coded")

    def test_gendered_title_suggestion(self):
        f = [x for x in analyze(JD, "jd").findings if x.text == "Salesman"][0]
        self.assertIn("salesperson", f.suggestion)

    def test_bad_type(self):
        with self.assertRaises(ValueError):
            analyze("x", "cv")

    def test_old_education_year_flag(self):
        res = analyze("B.Sc University 1995", "resume", current_year=2026)
        self.assertIn("old_education_year", {f.rule for f in res.findings})


class NewBehaviourTests(unittest.TestCase):
    def test_parent_and_temple_flagged(self):
        rules = {f.rule for f in analyze(RESUME, "resume", current_year=2026).findings}
        self.assertIn("parent_of", rules)
        self.assertIn("religious_place", rules)

    def test_temple_university_not_flagged(self):
        res = analyze("Studied at Temple University.", "resume")
        self.assertNotIn("religious_place", {f.rule for f in res.findings})

    def test_family_phrase_anonymized(self):
        out = anonymize("She is a mother of two children and codes.").text
        self.assertNotIn("mother", out)
        self.assertIn("[FAMILY]", out)

    def test_model_flag_kept_when_no_rule_overlaps_and_not_scored(self):
        text = "I led a team.\nI grew up speaking a minority language at home."
        mf = Finding("possible_cue", "low", "I grew up speaking a minority language at home.",
                     14, 61, 2, "zero_shot", "check", source="roberta")
        res = analyze(text, "resume", extra_findings=[mf])
        self.assertIn("zero_shot", {f.rule for f in res.findings})
        self.assertEqual(res.risk_score, 0)

    def test_model_flag_dropped_when_any_rule_overlaps(self):
        text = "Marital Status: Married"
        mf = Finding("possible_cue", "low", text, 0, len(text), 1, "zero_shot", "check", source="roberta")
        res = analyze(text, "resume", extra_findings=[mf])
        self.assertNotIn("zero_shot", {f.rule for f in res.findings})

    def test_newborn_rule(self):
        res = analyze("I took a career break to care for my newborn.", "resume")
        self.assertIn("newborn", {f.rule for f in res.findings})

    def test_pick_top(self):
        from resume_bias_detector.ml import pick_top
        self.assertEqual(pick_top(["a", "b"], [0.5, 0.97], 0.9), ("b", 0.97))
        self.assertIsNone(pick_top(["a", "b"], [0.5, 0.6], 0.9))

    def test_report_mentions_model_flags(self):
        text = "Hello there.\nI grew up speaking a minority language at home."
        mf = Finding("possible_cue", "low", "x", 13, 40, 2, "zero_shot", "check", source="roberta")
        md = to_markdown(analyze(text, "resume", extra_findings=[mf]), "r.txt")
        self.assertIn("Model flags for review", md)

    def test_jd_report_has_no_redaction_line(self):
        res = analyze(JD, "jd")
        self.assertNotIn("Redactions applied", to_markdown(res, "jd.txt", anonymize(JD)))

    def test_report_has_source_column(self):
        self.assertIn("| Source |", to_markdown(analyze(RESUME, "resume"), "r.txt"))


class CLITests(unittest.TestCase):
    def run_cli(self, *args):
        env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
        return subprocess.run([sys.executable, "-m", "resume_bias_detector", *args],
                              capture_output=True, text=True, env=env)

    def test_analyze_json(self):
        p = self.run_cli("analyze", str(ROOT / "examples/sample_job_description.txt"),
                         "--type", "jd", "--format", "json")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("risk_score", json.loads(p.stdout))

    def test_batch(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.run_cli("batch", str(ROOT / "examples"), "-o", d)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertTrue((Path(d) / "summary.csv").exists())


if __name__ == "__main__":
    unittest.main()