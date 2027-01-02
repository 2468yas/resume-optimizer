"""LLM vs template rewrites, scored on the labeled bullets (eval/samples/bullets_labeled.csv).

Is the LLM actually better than the templates, or just different? This takes every weak
bullet in the labeled set, rewrites it both ways, and scores the results:

- rule score after: the bullets.py checks on the rewrite, with the [placeholders] filled in
  (so "cutting latency by [X]%" counts as having a number, same as in the web app)
- P(strong) after: what the PyTorch classifier thinks of the rewrite (skipped without torch).
  heads up: the classifier learned from these same bullets, so it has seen the ORIGINALS.
  the rewrites are new text, but take this column as a rough signal, not a benchmark
- kept facts: rewrites that drop a skill / tool the original named ("dropped skills"),
  or name one it didn't ("added skills" = the LLM making stuff up)
- the guard: how often the LLM's answer got thrown out, and why (made-up number, too long...)
- head to head: per bullet, which version scores higher

No LLM set up? It still runs the template side, so you get a baseline to compare against later.

Run it:
    python -m backend.app.rewrite_eval                     # uses RESUME_OPTIMIZER_LLM_URL if set
    python -m backend.app.rewrite_eval --limit 30 --role ml
    python -m backend.app.rewrite_eval --out eval/rewrite_eval.md   # save the table as markdown
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Callable

from .classifier import load_dataset
from .rewrite import GUARD_REASONS, ROLE_METRIC, _filled, compare_rewrite, llm_from_env
from .skills import extract_skills_regex

METHODS = ("template", "llm")


def _skills(text: str) -> set[str]:
    # the plain regex extractor: fast and the same every run (the spaCy one is overkill here)
    return set(extract_skills_regex(text))


def _pick(rows: list[dict], role: str | None, limit: int | None, labels: tuple[str, ...]) -> list[dict]:
    rows = [r for r in rows if r["label"] in labels and (role is None or r["role"] == role)]
    if limit:
        # take bullets from every role in turn, so --limit 30 isn't 30 backend bullets
        by_role: dict[str, list[dict]] = {}
        for r in rows:
            by_role.setdefault(r["role"], []).append(r)
        mixed = []
        while len(mixed) < len(rows):
            for group in by_role.values():
                if group:
                    mixed.append(group.pop(0))
        rows = mixed[:limit]
    return rows


def _classifier_probs(texts: list[str]) -> list[float] | None:
    try:
        from .classifier import get_classifier

        return get_classifier().predict_proba(texts)
    except Exception:  # no torch (or anything else) -> just skip that column
        return None


def run_eval(llm: Callable[[str], str] | None = None, role: str | None = None, limit: int | None = None,
             labels: tuple[str, ...] = ("weak",), classify: bool = True, rows: list[dict] | None = None,
             use_llm: bool = True) -> dict:
    """Rewrite every picked bullet both ways and score them. llm=None -> llm_from_env()
    (and if that's None too, or use_llm=False, only the template side runs)."""
    hook = (llm or llm_from_env()) if use_llm else None
    picked = _pick(rows if rows is not None else load_dataset(), role, limit, labels)

    results = []
    for r in picked:
        r_role = r["role"] if r["role"] in ROLE_METRIC else "general"
        start = time.perf_counter()
        # compare_rewrite wants an LLM, so give it a dummy one when there isn't a real one
        cmp = compare_rewrite(r["text"], role=r_role, tense="past", llm=hook or (lambda p: ""))
        seconds = time.perf_counter() - start
        row = {"text": r["text"], "role": r_role, "label": r["label"], "score_before": cmp["score"],
               "skills": sorted(_skills(r["text"])), "llm_seconds": round(seconds, 3) if hook else None}
        for method in METHODS:
            rw = cmp[method] if (method == "template" or hook) else None
            text = rw["text"] if rw and rw["text"] else None
            row[method] = text
            # no rewrite = you keep the original, so that's the score you end up with
            row[f"{method}_score"] = rw["score_after"] if text else cmp["score"]
        if hook and cmp["llm"] is None:
            # which guard reason (or a plain error) threw the LLM answer out
            row["llm_reason"] = next((k for k, v in GUARD_REASONS.items() if v == cmp["error"]), "error")
        results.append(row)

    # P(strong) for everything in one batch: originals + both rewrites (placeholders filled in)
    probs = None
    if classify and results:
        texts = [row["text"] for row in results]
        for method in METHODS:
            texts += [_filled(row[method] or row["text"]) for row in results]
        probs = _classifier_probs(texts)
    if probs is not None:
        n = len(results)
        for i, row in enumerate(results):
            row["prob_before"] = round(probs[i], 3)
            for m, method in enumerate(METHODS, start=1):
                row[f"{method}_prob"] = round(probs[m * n + i], 3)

    return {"llm": hook is not None, "total": len(results), "summary": summarize(results, hook is not None),
            "bullets": results}


def _avg(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 1) if values else None


def _method_stats(results: list[dict], method: str) -> dict:
    done = [r for r in results if r[method]]
    dropped = added = 0
    for r in done:
        after = _skills(r[method])
        dropped += bool(set(r["skills"]) - after)
        added += bool(after - set(r["skills"]))
    probs = [r[f"{method}_prob"] for r in results if f"{method}_prob" in r]
    return {
        "rewritten": len(done),
        "rule_score_after": _avg([r[f"{method}_score"] for r in results]),
        "strong_prob_after": _avg([p * 100 for p in probs]),  # as a %, None without torch
        "placeholders": _avg([r[method].count("[") for r in done]),  # per rewritten bullet
        "words": _avg([len(r[method].split()) for r in done]),
        "dropped_skills": dropped,  # rewrites that lost a tool the original named
        "added_skills": added,  # rewrites that name a tool the original didn't
    }


def _head_to_head(results: list[dict], key: str) -> dict | None:
    if not results or f"llm_{key}" not in results[0]:
        return None
    wins = Counter()
    for r in results:
        a, b = r[f"llm_{key}"], r[f"template_{key}"]
        # classifier probs wobble in the 3rd decimal, so call anything within 2 points a tie
        margin = 0.02 if key == "prob" else 0
        wins["llm" if a - b > margin else "template" if b - a > margin else "tie"] += 1
    return {"llm": wins["llm"], "template": wins["template"], "tie": wins["tie"]}


def summarize(results: list[dict], has_llm: bool) -> dict:
    out = {
        "rule_score_before": _avg([r["score_before"] for r in results]),
        "strong_prob_before": _avg([r["prob_before"] * 100 for r in results if "prob_before" in r]),
        "template": _method_stats(results, "template"),
        "llm": None, "rejected": {}, "head_to_head": None, "by_role": {},
    }
    if has_llm:
        out["llm"] = _method_stats(results, "llm")
        out["llm"]["seconds_per_bullet"] = _avg([r["llm_seconds"] for r in results])
        out["rejected"] = dict(Counter(r["llm_reason"] for r in results if "llm_reason" in r))
        out["head_to_head"] = {"rule_score": _head_to_head(results, "score"),
                               "strong_prob": _head_to_head(results, "prob")}
    # per role: average rule score before -> after, so you can see where each one struggles
    for role in sorted({r["role"] for r in results}):
        group = [r for r in results if r["role"] == role]
        out["by_role"][role] = {"n": len(group), "before": _avg([r["score_before"] for r in group]),
                                "template": _avg([r["template_score"] for r in group]),
                                "llm": _avg([r["llm_score"] for r in group]) if has_llm else None}
    return out


# ---------- printing ----------

def _fmt(v) -> str:
    return "-" if v is None else str(v)


def to_markdown(report: dict) -> str:
    s = report["summary"]
    t, m = s["template"], s["llm"] or {}
    lines = [f"## LLM vs template rewrites ({report['total']} weak bullets)", ""]
    if not report["llm"]:
        lines += ["No LLM set up (RESUME_OPTIMIZER_LLM_URL), so this is the template baseline only.", ""]
    lines += [
        "| | original | template | LLM |",
        "|---|---|---|---|",
        f"| rewritten | - | {t['rewritten']} | {_fmt(m.get('rewritten'))} |",
        f"| rule score after (avg) | {_fmt(s['rule_score_before'])} | {_fmt(t['rule_score_after'])} | "
        f"{_fmt(m.get('rule_score_after'))} |",
        f"| classifier P(strong) % (avg) | {_fmt(s['strong_prob_before'])} | "
        f"{_fmt(t['strong_prob_after'])} | {_fmt(m.get('strong_prob_after'))} |",
        f"| [placeholders] per rewrite | - | {_fmt(t['placeholders'])} | {_fmt(m.get('placeholders'))} |",
        f"| words per rewrite | - | {_fmt(t['words'])} | {_fmt(m.get('words'))} |",
        f"| dropped a skill | - | {t['dropped_skills']} | {_fmt(m.get('dropped_skills'))} |",
        f"| added a skill (made up) | - | {t['added_skills']} | {_fmt(m.get('added_skills'))} |",
    ]
    if report["llm"]:
        lines += ["", f"LLM: ~{_fmt(m.get('seconds_per_bullet'))} s per bullet."]
        if s["rejected"]:
            why = ", ".join(f"{GUARD_REASONS.get(k, 'the LLM call failed')} ({v})"
                            for k, v in s["rejected"].items())
            lines.append(f"Thrown out by the guard / failed: {why}")
        for key, label in (("rule_score", "rule score"), ("strong_prob", "classifier")):
            h = s["head_to_head"][key]
            if h:
                lines.append(f"Head to head ({label}): LLM better {h['llm']}, "
                             f"template better {h['template']}, tie {h['tie']}")
    lines += ["", "| role | n | before | template | LLM |", "|---|---|---|---|---|"]
    for role, r in s["by_role"].items():
        lines.append(f"| {role} | {r['n']} | {_fmt(r['before'])} | {_fmt(r['template'])} | "
                     f"{_fmt(r['llm'])} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score LLM vs template bullet rewrites on the labeled bullets")
    ap.add_argument("--role", choices=sorted(ROLE_METRIC), help="only bullets labeled with this role")
    ap.add_argument("--limit", type=int, help="only the first N bullets (mixed across roles)")
    ap.add_argument("--all", action="store_true",
                    help="include the strong bullets too, not just the weak ones")
    ap.add_argument("--no-classify", action="store_true", help="skip the classifier column (no torch needed)")
    ap.add_argument("--no-llm", action="store_true", help="template baseline only, even if an LLM is set up")
    ap.add_argument("--json", action="store_true", help="print every bullet's results as JSON")
    ap.add_argument("--out", metavar="FILE.md", help="also save the summary table as markdown")
    args = ap.parse_args(argv)

    if not args.no_llm and llm_from_env() is None:
        print("no LLM set up (RESUME_OPTIMIZER_LLM_URL), running the template baseline only", file=sys.stderr)
    labels = ("weak", "strong") if args.all else ("weak",)
    report = run_eval(role=args.role, limit=args.limit, labels=labels, classify=not args.no_classify,
                      use_llm=not args.no_llm)
    if args.json:
        json.dump(report, sys.stdout, indent=2)
        print()
    else:
        print(to_markdown(report))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(to_markdown(report))
        print(f"saved to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
