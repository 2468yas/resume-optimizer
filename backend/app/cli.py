"""Run the gap analysis from the terminal.

    python -m backend.app.cli path/to/resume.pdf path/to/job.txt
    python -m backend.app.cli resume.docx job.txt --json > report.json
    python -m backend.app.cli resume.pdf job.txt --semantic   # + embedding matcher
    python -m backend.app.cli resume.pdf job.txt --role ml    # force a role preset
    python -m backend.app.cli --list-roles
    python -m backend.app.cli resume.pdf --bullets          # just grade the bullets, no job needed
    python -m backend.app.cli resume.pdf --bullets --role ml
    python -m backend.app.cli resume.pdf --bullets --no-classify   # rules only, skip the PyTorch classifier
    python -m backend.app.cli resume.pdf --ats              # just the ATS format checks
    python -m backend.app.cli resume.pdf --classify         # PyTorch strong / weak verdict per bullet
    python -m backend.app.cli resume.pdf --rewrite --role backend   # suggested rewrites for weak bullets
    python -m backend.app.cli resume.pdf --rewrite --llm    # ask the LLM in RESUME_OPTIMIZER_LLM_URL first
    python -m backend.app.cli resume.pdf job.txt --charts charts.html   # + Plotly charts as a web page
    python -m backend.app.cli job.txt --skills              # spaCy NER: known + unknown skills in one file
    python -m backend.app.cli --add-skill Temporal --category backend   # add a discovered tool to your list
    python -m backend.app.cli --add-skill gdb --category systems --alias GDB
    python -m backend.app.cli --remove-skill Temporal
    python -m backend.app.cli --my-skills                   # list the skills you added
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyzer import analyze
from .ats import ats_report, inspect_file
from .bullets import bullet_report
from .charts import charts_html
from .classifier import add_classifier, classifier_report
from .ner import skills_extract
from .parsing import extract_text
from .rewrite import add_rewrites, rewrite_report
from .roles import ROLE_IDS, list_presets
from .skills_db import (
    CATEGORIES,
    SkillListError,
    add_custom_skill,
    custom_path,
    list_custom_skills,
    remove_custom_skill,
)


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

    charts = report.get("charts")
    if charts and charts["skill_categories"]:
        # text version of the first chart (--charts FILE.html for the real ones)
        print("\ncoverage by skill category:")
        for c in charts["skill_categories"]:
            print(f"  {c['label']:<16} {_bar(c['coverage'], 10)}")

    sk = report["skills"]
    print(f"\nskills you have that they want ({len(sk['matched'])}):")
    for r in sk["matched"]:
        flag = "  <- different wording" if r.get("synonym") else ""
        print(f"  + {r['skill']} (job {r['job_mentions']}x, you {r['resume_mentions']}x){flag}")
    print(f"\nskills they want that you don't show ({len(sk['missing'])}):")
    for r in sk["missing"]:
        print(f"  - {r['skill']} (job {r['job_mentions']}x)")

    disc = report.get("discovered")
    if disc and disc["job"]:
        print("\nother tools the posting mentions (not in our skill list, not scored):")
        for d in disc["job"]:
            mark = "+" if d["on_resume"] else "?"
            print(f"  {mark} {d['term']}  ({', '.join(d['evidence'])})")
        print("  (add one to your skill list so it gets scored: --add-skill NAME --category CATEGORY)")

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

    b = report.get("bullets")
    if b:
        print_bullets(b, worst=5)

    if report.get("ats"):
        print_ats(report["ats"], only_problems=True)

    if report["sections"]["missing_expected"]:
        print("\nmissing sections:", ", ".join(report["sections"]["missing_expected"]))

    print("\nsuggestions:")
    for tip in report["suggestions"]:
        print(f"  * {tip}")
    print()


def print_skills(r: dict) -> None:
    """--skills mode: what the spaCy NER found in one file."""
    print(f"\nengine: {r['engine']}")
    print(f"\nknown skills ({len(r['skills'])}):")
    for s in r["skills"]:
        wording = f"  as: {', '.join(s['variants'])}" if s["variants"] != [s["skill"]] else ""
        print(f"  + {s['skill']} [{s['category']}] {s['count']}x{wording}")
    print(f"\nlooks like a skill, but not in our list ({len(r['discovered'])}):")
    for d in r["discovered"]:
        print(f"  ? {d['term']} {d['mentions']}x  ({', '.join(d['evidence'])})")
        print(f"      \"{d['context']}\"")
    if not r["discovered"]:
        print("  nothing new")
    else:
        print("\nadd one so it counts from now on: --add-skill NAME --category CATEGORY")
    print()


def print_bullets(b: dict, worst: int | None = None) -> None:
    """Bullet quality section. worst=N only shows the N lowest-scoring bullets (None = all)."""
    print(f"\nbullet quality   {_bar(b['score'])}")
    if not b["total"]:
        print("  no bullets found under Experience / Projects")
        return
    print(f"  {b['total']} bullets, {b['strong_starts']} start with a strong verb, "
          f"{b['with_metrics']} have a number, tense: {b['tense'] or 'n/a'}")
    clf = b.get("classifier")
    if clf and clf["error"]:
        print(f"  classifier skipped, scores are rules only: {clf['error']}")
    elif clf and clf["model"]:
        pct = round(clf["weight"] * 100)
        print(f"  classifier: {clf['strong']} strong, {clf['weak']} weak, {clf['disagreements']} where it "
              f"disagrees with the rules (scores = {100 - pct}% rules + {pct}% classifier)")
    # bullets with issues, plus the ones the classifier flags even though the rules found nothing
    shown = [x for x in b["bullets"]
             if x["issues"] or (x.get("classifier") and not x["classifier"]["agrees_with_rules"])]
    if worst is not None:
        shown = sorted(shown, key=lambda x: x["score"])[:worst]
    for x in shown:
        text = x["text"] if len(x["text"]) <= 80 else x["text"][:77] + "..."
        print(f"  [{x['score']:>3}] {text}")
        v = x.get("classifier")
        if v:
            flag = f"  ! rules say {x['rule_score']}" if not v["agrees_with_rules"] else ""
            print(f"        {v['label']} ({round(v['strong_prob'] * 100)}% strong, {v['confidence']}){flag}")
        for issue in x["issues"]:
            print(f"        - {issue['message']}")
        rw = x.get("rewrite")
        if rw and rw["text"]:
            print(f"        try: {rw['text']}")


def print_classified(r: dict) -> None:
    """--classify mode: the PyTorch classifier's verdict on every bullet, weakest first."""
    m = r["model"]
    print(f"\nbullet classifier ({m['source']}, learned from {m['examples']} labeled bullets)")
    if not r["total"]:
        print("  no bullets found under Experience / Projects")
        return
    print(f"  {r['strong']} strong, {r['weak']} weak, {r['disagreements']} where it disagrees with the rules")
    for b in r["bullets"]:
        text = b["text"] if len(b["text"]) <= 72 else b["text"][:69] + "..."
        # the rules' score next to it, with a ! when the two disagree
        flag = "" if b["agrees_with_rules"] else "  ! rules say " + str(b["rule_score"])
        print(f"  {b['label']:<6} {round(b['strong_prob'] * 100):>3}%  {text}{flag}")


def print_rewrites(r: dict) -> None:
    """--rewrite mode: every weak bullet next to a suggested better version."""
    weak = [b for b in r["bullets"] if b["rewrite"]]
    print(f"\nbullet rewrites ({r['role']}): {r['rewritten']} of {r['total']} bullets")
    llm = r["llm"]
    if llm["requested"]:
        print(f"  llm rewrote {llm['used']}" + (f" ({llm['error']})" if llm["error"] else ""))
    if not weak:
        print("  nothing to rewrite, nice")
        return
    for b in weak:
        rw = b["rewrite"]
        print(f"\n  [{b['score']:>3}] {b['text']}")
        if rw["text"]:
            print(f"    -> {rw['text']}")
            print(f"       (~{rw['score_after']} once the [brackets] are filled in, {rw['source']})")
        for c in rw["changes"]:
            print(f"       - {c}")
        if rw["alt_verbs"]:
            print(f"       or start with: {', '.join(rw['alt_verbs'])}")
    print("\n  [brackets] = fill in the real info, or drop that part. never guess a number.")


ATS_MARK = {"pass": "ok", "warn": "!!", "fail": "XX", "skip": "--"}


def print_ats(a: dict, only_problems: bool = False) -> None:
    """ATS format section. only_problems=True hides the passing checks (used in the full report)."""
    pages = f"~{a['pages']}" if a["pages_estimated"] else str(a["pages"])
    plural = "s" if a["pages"] != 1 else ""
    print(f"\nats format       {_bar(a['score'])}  ({a['file_type']}, {pages} page{plural})")
    for c in a["checks"]:
        if only_problems and c["status"] in ("pass", "skip"):
            continue
        print(f"  [{ATS_MARK[c['status']]}] {c['label']}: {c['message']}")


def _custom_skills_cli(ap: argparse.ArgumentParser, args) -> int:
    """--add-skill / --remove-skill / --my-skills. Returns the exit code (1 = didn't work)."""
    if args.add_skill:
        if not args.category:
            ap.error(f"--add-skill needs --category (one of: {', '.join(CATEGORIES)})")
        try:
            added = add_custom_skill(args.add_skill, args.category, args.alias)
        except SkillListError as e:  # already known, empty name...
            print(f"couldn't add it: {e}", file=sys.stderr)
            return 1
        aka = f" (also: {', '.join(added['aliases'])})" if added["aliases"] else ""
        print(f"added {added['skill']} [{added['category']}]{aka} to {custom_path()}")
    if args.remove_skill:
        if not remove_custom_skill(args.remove_skill):
            print(f"{args.remove_skill!r} isn't one of your added skills", file=sys.stderr)
            return 1
        print(f"removed {args.remove_skill}")
    if args.my_skills:
        mine = list_custom_skills()
        if args.json:
            json.dump(mine, sys.stdout, indent=2)
            print()
            return 0
        print(f"your skills ({len(mine)}), saved in {custom_path()}:")
        for s in mine:
            aka = f"  also: {', '.join(s['aliases'])}" if s["aliases"] else ""
            print(f"  + {s['skill']} [{s['category']}]{aka}")
        if not mine:
            print("  none yet, add one with --add-skill NAME --category CATEGORY")
    return 0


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
    ap.add_argument("--bullets", action="store_true",
                    help="only grade the resume bullets (no job file needed); --role picks the metric ideas")
    ap.add_argument("--ats", action="store_true",
                    help="only run the ATS format checks (no job file needed)")
    ap.add_argument("--classify", action="store_true",
                    help="only run the PyTorch strong / weak bullet classifier on the resume (needs torch)")
    ap.add_argument("--no-classify", action="store_true",
                    help="skip the bullet classifier in the report / --bullets (bullet scores = rules only)")
    ap.add_argument("--rewrite", action="store_true",
                    help="suggest rewrites for the weak bullets (no job file needed); --role picks the verbs")
    ap.add_argument("--llm", action="store_true",
                    help="with --rewrite: try the LLM in RESUME_OPTIMIZER_LLM_URL first, then templates")
    ap.add_argument("--skills", action="store_true",
                    help="only run the spaCy skill NER on the first file: known skills + unknown ones")
    ap.add_argument("--charts", metavar="FILE.html",
                    help="also save the Plotly charts (skill categories, keywords, sections) as a web page")
    # your own skill list (custom_skills.json): add tools the report discovered so they get scored
    ap.add_argument("--add-skill", metavar="NAME", help="add a skill to your own list (needs --category)")
    ap.add_argument("--category", choices=CATEGORIES, help="category for --add-skill")
    ap.add_argument("--alias", action="append", default=[], metavar="ALIAS",
                    help="another way people write the skill you're adding (repeat for more)")
    ap.add_argument("--remove-skill", metavar="NAME", help="remove a skill you added")
    ap.add_argument("--my-skills", action="store_true", help="list the skills you added")
    args = ap.parse_args(argv)

    if args.add_skill or args.remove_skill or args.my_skills:
        return _custom_skills_cli(ap, args)

    if args.list_roles:
        for p in list_presets():
            print(f"{p['id']:<10} {p['label']:<14} {p['description']}")
        return 0
    if args.bullets:
        if not args.resume:
            ap.error("need a resume file")
        role = "general" if args.role == "auto" else args.role  # nothing to detect a role from
        report = bullet_report(extract_text(Path(args.resume)), role=role)
        if not args.no_classify:
            report = add_classifier(report)  # never fails, no torch = rules only + a note
        report = add_rewrites(report, role=role)  # a "try:" line under each weak bullet
        if args.json:
            json.dump(report, sys.stdout, indent=2)
            print()
        else:
            print_bullets(report)
            print("\ntips:")
            for tip in report["tips"]:
                print(f"  * {tip}")
            print()
        return 0
    if args.rewrite:
        if not args.resume:
            ap.error("need a resume file")
        role = "general" if args.role == "auto" else args.role
        report = rewrite_report(extract_text(Path(args.resume)), role=role, use_llm=args.llm)
        if args.json:
            json.dump(report, sys.stdout, indent=2)
            print()
        else:
            print_rewrites(report)
            print()
        return 0
    if args.classify:
        if not args.resume:
            ap.error("need a resume file")
        try:
            report = classifier_report(extract_text(Path(args.resume)))
        except ImportError as e:  # no torch
            print(f"couldn't run the classifier: {e}", file=sys.stderr)
            return 1
        if args.json:
            json.dump(report, sys.stdout, indent=2)
            print()
        else:
            print_classified(report)
            print()
        return 0
    if args.skills:
        if not args.resume:
            ap.error("need a file (a resume or a job posting)")
        report = skills_extract(extract_text(Path(args.resume)))
        if args.json:
            json.dump(report, sys.stdout, indent=2)
            print()
        else:
            print_skills(report)
        return 0
    if args.ats:
        if not args.resume:
            ap.error("need a resume file")
        report = ats_report(extract_text(Path(args.resume)), inspect_file(Path(args.resume)))
        if args.json:
            json.dump(report, sys.stdout, indent=2)
            print()
        else:
            print_ats(report)
            print()
        return 0
    if not args.resume or not args.job:
        ap.error("need a resume file and a job file "
                 "(or --list-roles / --bullets / --rewrite / --ats / --classify / --skills)")

    resume_text = extract_text(Path(args.resume))
    job_text = extract_text(Path(args.job))
    report = analyze(resume_text, job_text, top_k=args.top, semantic=args.semantic, role=args.role,
                     layout=inspect_file(Path(args.resume)), classify=not args.no_classify)

    if args.json:
        json.dump(report, sys.stdout, indent=2)
        print()
    else:
        print_report(report)
    if args.charts:
        Path(args.charts).write_text(charts_html(report["charts"]), encoding="utf-8")
        # stderr so it doesn't end up inside --json output
        print(f"charts saved to {args.charts} (open it in a browser)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
