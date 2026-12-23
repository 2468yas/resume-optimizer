"""Run the gap analysis from the terminal.

    python -m backend.app.cli path/to/resume.pdf path/to/job.txt
    python -m backend.app.cli resume.docx job.txt --json > report.json
    python -m backend.app.cli resume.pdf job.txt --semantic   # + embedding matcher
    python -m backend.app.cli resume.pdf job.txt --role ml    # force a role preset
    python -m backend.app.cli --list-roles
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyzer import analyze
from .parsing import extract_text
from .roles import ROLE_IDS, list_presets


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
    if s.get("semantic_match") is not None:
        print(f"semantic match   {_bar(s['semantic_match'])}")

    role = report.get("role")
    if role:
        how = f"detected, {role['confidence']}% sure" if role["auto_detected"] else "picked by you"
        print(f"role             {role['label']} ({how})")
        if role["common_skills_missing"]:
            print(f"  {role['label']} roles usually also want: {', '.join(role['common_skills_missing'])}")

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

    sem = report.get("semantic")
    if sem:
        if sem["error"]:
            print(f"\nsemantic scoring skipped: {sem['error']}")
        else:
            print(f"\nrequirements your bullets cover: {sem['covered']}/{sem['total']}")
            for m in sem["weak_spots"][:8]:
                print(f"  ? [{m['score']}] {m['requirement']}")

    if report["sections"]["missing_expected"]:
        print("\nmissing sections:", ", ".join(report["sections"]["missing_expected"]))

    print("\nsuggestions:")
    for tip in report["suggestions"]:
        print(f"  * {tip}")
    print()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare a resume against a job posting")
    ap.add_argument("resume", nargs="?", help="resume file (.pdf, .docx, .txt)")
    ap.add_argument("job", nargs="?", help="job description file (.txt or any supported type)")
    ap.add_argument("--json", action="store_true", help="print the raw report as JSON")
    ap.add_argument("--top", type=int, default=25, help="how many job keywords to check")
    ap.add_argument("--semantic", action="store_true",
                    help="also run the embedding matcher (downloads a small model the first time)")
    ap.add_argument("--role", default="auto", choices=ROLE_IDS,
                    help="role preset to compare against (default: detect it from the posting)")
    ap.add_argument("--list-roles", action="store_true", help="show the role presets and exit")
    args = ap.parse_args(argv)

    if args.list_roles:
        for p in list_presets():
            print(f"{p['id']:<10} {p['label']:<14} {p['description']}")
        return 0
    if not args.resume or not args.job:
        ap.error("need a resume file and a job file (or --list-roles)")

    resume_text = extract_text(Path(args.resume))
    job_text = extract_text(Path(args.job))
    report = analyze(resume_text, job_text, top_k=args.top, semantic=args.semantic, role=args.role)

    if args.json:
        json.dump(report, sys.stdout, indent=2)
        print()
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
