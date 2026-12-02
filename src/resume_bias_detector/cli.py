"""Command-line interface: ``rbd analyze | anonymize | report | batch``."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .anonymizer import anonymize
from .detector import analyze
from .report import to_json, to_markdown

TEXT_EXT = {".txt", ".md", ".text"}


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise SystemExit("PDF input needs pypdf: pip install pypdf (or convert to .txt)")
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def _ml_extras(text: str, use_ml: bool):
    if not use_ml:
        return None, None
    from . import ml
    return ml.ner_spans(text), ml.zero_shot_findings(text)


def _run(text: str, doc_type: str, names: Optional[List[str]], use_ml: bool):
    spans, ml_findings = _ml_extras(text, use_ml)
    res = analyze(text, doc_type, extra_findings=ml_findings)
    anon = anonymize(text, names=names, extra_spans=spans)
    return res, anon


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rbd", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, with_type=True):
        sp.add_argument("--ml", action="store_true", help="enable BERT/RoBERTa layer (needs [ml] extra)")
        sp.add_argument("--name", action="append", default=[], help="name to always redact (repeatable)")
        if with_type:
            sp.add_argument("--type", choices=["resume", "jd"], default="resume", dest="doc_type")

    a = sub.add_parser("analyze", help="detect bias cues")
    a.add_argument("file", type=Path)
    a.add_argument("--format", choices=["md", "json"], default="md")
    common(a)

    z = sub.add_parser("anonymize", help="write an anonymized copy")
    z.add_argument("file", type=Path)
    z.add_argument("-o", "--out", type=Path, help="output file (default: stdout)")
    common(z, with_type=False)

    r = sub.add_parser("report", help="analysis report + anonymized text in a folder")
    r.add_argument("file", type=Path)
    r.add_argument("-o", "--out", type=Path, default=Path("rbd_output"))
    common(r)

    b = sub.add_parser("batch", help="process every .txt/.md/.pdf in a folder")
    b.add_argument("folder", type=Path)
    b.add_argument("-o", "--out", type=Path, default=Path("rbd_output"))
    common(b)
    return p


def _write_report(path: Path, out: Path, doc_type: str, names, use_ml: bool):
    text = read_document(path)
    res, anon = _run(text, doc_type, names, use_ml)
    out.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    (out / f"{stem}.anonymized.txt").write_text(anon.text, encoding="utf-8")
    (out / f"{stem}.report.md").write_text(to_markdown(res, path.name, anon), encoding="utf-8")
    (out / f"{stem}.report.json").write_text(to_json(res, anon), encoding="utf-8")
    return res, anon


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "analyze":
        text = read_document(args.file)
        res, anon = _run(text, args.doc_type, args.name, args.ml)
        print(to_json(res, anon) if args.format == "json" else to_markdown(res, args.file.name, anon))
        return 0

    if args.cmd == "anonymize":
        text = read_document(args.file)
        _, anon = _run(text, "resume", args.name, args.ml)
        if args.out:
            args.out.write_text(anon.text, encoding="utf-8")
            print(f"Wrote {args.out} ({sum(anon.counts().values())} redactions)", file=sys.stderr)
        else:
            sys.stdout.write(anon.text)
        return 0

    if args.cmd == "report":
        res, anon = _write_report(args.file, args.out, args.doc_type, args.name, args.ml)
        print(f"{args.file.name}: risk {res.risk_level} ({res.risk_score}/100); outputs in {args.out}/")
        return 0

    if args.cmd == "batch":
        files = sorted(p for p in args.folder.iterdir()
                       if p.suffix.lower() in TEXT_EXT | {".pdf"})
        if not files:
            print("No .txt/.md/.pdf files found.", file=sys.stderr)
            return 1
        args.out.mkdir(parents=True, exist_ok=True)
        rows = []
        for f in files:
            res, anon = _write_report(f, args.out, args.doc_type, args.name, args.ml)
            rows.append([f.name, res.risk_score, res.risk_level, len(res.findings),
                         sum(anon.counts().values())])
        with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "risk_score", "risk_level", "findings", "redactions"])
            w.writerows(rows)
        print(f"Processed {len(files)} files -> {args.out}/summary.csv")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
