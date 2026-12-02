#!/usr/bin/env python3
"""Build dist/resume-bias-detector.zip for upload to Agensi (text files only)."""
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "resume_bias_detector"
OUT = ROOT / "dist" / "resume-bias-detector.zip"

WRAPPER = '''#!/usr/bin/env python3
"""Entry point: python scripts/rbd.py <analyze|anonymize|report|batch> ..."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from resume_bias_detector.cli import main  # noqa: E402

raise SystemExit(main())
'''


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT / "agensi" / "SKILL.md", "SKILL.md")
        z.write(ROOT / "agensi" / "references" / "categories.md", "references/categories.md")
        z.write(ROOT / "LICENSE", "LICENSE")
        z.writestr("scripts/rbd.py", WRAPPER)
        for f in sorted(PKG.glob("*.py")):
            z.write(f, f"scripts/resume_bias_detector/{f.name}")
        z.write(ROOT / "examples" / "sample_resume.txt", "examples/sample_resume.txt")
        z.write(ROOT / "examples" / "sample_job_description.txt", "examples/sample_job_description.txt")
    print("built", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
