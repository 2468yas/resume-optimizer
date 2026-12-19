"""Run the gap analysis from the terminal.

    python -m backend.app.cli path/to/resume.pdf path/to/job.txt
    python -m backend.app.cli resume.docx job.txt --json > report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyzer import analyze
from .parsing import extract_text


def _bar(pct: int | None, width: int = 20) -> str:
    if pct is None:
        return "n/a"
    filled = round(width * pct / 100)
    return "[" + "#" * filled + "-" * (width - filled) + f"] {pct}%"


def print_report(report: dict) -> None:
    s = report["scores"]
    print("\n=== RESUME vs JOB ===")
    print(f"overall          {_bar(s['overall'])}")
    print(f"skills coverage  {_bar(s['skills_coverage'])}")
    print(f"keyword coverage {_bar(s['keyword_coverage'])}")

    sk = report["skills"]
    print(f"\nskills you have that they want ({len(sk['matched'])}):")
    for r in sk["matched"]:
        flag = "  <- different wording" if r.get("synonym") else ""
        print(f"  + {r['skill']} (job {r['job_mentions']}x, you {r['resume_mentions']}x){flag}")
    print(f"\nskills they want that you don't show ({len(sk['missing'])}):")
    for r in sk["missing"]:
        print(f"  - {r['skill']} (job {r['job_mentions']}x)")

    kw = report["keywords"]
    print("\nmissing keywords (most important first):")
    for r in kw["missing"][:12]:
        print(f"  - {r['keyword']}  (weight {r['importance']})")

    if report["sections"]["missing_expected"]:
        print("\nmissing sections:", ", ".join(report["sections"]["missing_expected"]))

    print("\nsuggestions:")
    for tip in report["suggestions"]:
        print(f"  * {tip}")
    print()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare a resume against a job posting")
    ap.add_argument("resume", help="resume file (.pdf, .docx, .txt)")
    ap.add_argument("job", help="job description file (.txt or any supported type)")
    ap.add_argument("--json", action="store_true", help="print the raw report as JSON")
    ap.add_argument("--top", type=int, default=25, help="how many job keywords to check")
    args = ap.parse_args(argv)

    resume_text = extract_text(Path(args.resume))
    job_text = extract_text(Path(args.job))
    report = analyze(resume_text, job_text, top_k=args.top)

    if args.json:
        json.dump(report, sys.stdout, indent=2)
        print()
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
