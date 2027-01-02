"""Bullet rewrite suggestions: don't just say a bullet is weak, show a better version.

bullets.py says WHAT is wrong with a bullet ("responsible for" is weak, no number...).
This takes the same bullet and rewrites it with plain templates, no ML needed:

- weak openers become a real verb:
    "Responsible for the development of a REST API" -> "Developed a REST API"
    "Helped with training models"                   -> "Trained models"
    "Used Python to build a scraper"                -> "Built a scraper with Python"
- "I" / "we" / "successfully" get dropped, "various" / "many" become [N]
- tense gets fixed (past roles = past tense, current roles = whatever the role mostly uses)
- long bullets lose their trailing "which ..." clause
- no number? a role-specific result gets added as a placeholder, e.g.
  ", cutting p99 latency by [X]%" (backend) or ", reaching a [X]x speedup on [N] cores" (HPC)

Placeholders are always in [brackets]. The template never makes up a number, that's
the whole point: you fill in the real one (or drop the clause if you don't have one).

Optional LLM hook: rewrite_report(..., llm=fn) where fn(prompt) -> str. llm_from_env()
builds one for any OpenAI-compatible chat API (Ollama, llama.cpp server, vLLM, OpenAI...)
if RESUME_OPTIMIZER_LLM_URL is set. Whatever the LLM says goes through a guard: if it
adds a number that wasn't in your bullet, or rambles, we throw it out and keep the template.
compare_rewrite() does one bullet, template and LLM side by side (the web app's "ask the LLM"
button), and rewrite_eval.py scores both on the labeled bullets.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Callable

from .bullets import (
    _CURRENT_RE,
    MAX_WORDS,
    MIN_WORDS,
    PAST_TO_BASE,
    STRENGTH,
    _past,
    _score,
    bullet_report,
    check_bullet,
    classify_verb,
)

# ---------- verbs ----------

# good verbs per role, offered as "or start with..." ideas. all of them are in bullets.STRONG_VERBS
ROLE_VERBS = {
    "backend": ["build", "design", "scale", "migrate", "optimize", "harden"],
    "frontend": ["build", "redesign", "ship", "optimize", "prototype", "standardize"],
    "fullstack": ["build", "ship", "launch", "integrate", "design", "deploy"],
    "ml": ["train", "fine-tune", "evaluate", "deploy", "benchmark", "build"],
    "data": ["build", "automate", "model", "ingest", "visualize", "optimize"],
    "systems": ["parallelize", "profile", "optimize", "vectorize", "benchmark", "port"],
    "general": ["build", "lead", "launch", "improve", "automate", "design"],
}
ALT_VERBS_SHOWN = 3

# "the development of X" -> "Developed X". noun -> verb
NOUN_TO_VERB = {
    "development": "develop", "implementation": "implement", "design": "design", "redesign": "redesign",
    "migration": "migrate", "optimization": "optimize", "optimisation": "optimize",
    "integration": "integrate", "deployment": "deploy", "automation": "automate",
    "maintenance": "maintain", "analysis": "analyze", "testing": "test", "documentation": "document",
    "refactor": "refactor", "refactoring": "refactor", "evaluation": "evaluate",
    "management": "manage", "construction": "build", "launch": "launch", "training": "train",
    "tuning": "tune", "visualization": "visualize", "monitoring": "monitor", "debugging": "debug",
    "profiling": "profile", "benchmarking": "benchmark", "parallelization": "parallelize",
    "modernization": "modernize", "creation": "create", "rewrite": "rewrite",
}

# no verb to work with ("Responsible for various dashboards")? guess one from what the bullet is about.
# first match wins, so the specific ones go first
KEYWORD_VERBS = [
    (r"\bdbt\b", "build"),  # "dbt models" aren't ML models
    (r"\b(?:bugs?|issues?|incidents?|outages?|regressions?)\b", "fix"),
    (r"\b(?:tests?|test suites?|unit tests)\b", "write"),
    (r"\b(?:docs|documentation|runbooks?|tutorials?)\b", "write"),
    (r"\b(?:models?|classifiers?|neural nets?|networks?|llms?)\b", "train"),
    (r"\b(?:performance|latency|quer(?:y|ies)|speed)\b", "optimize"),
    (r"\b(?:interns?|students?|new hires?|juniors?)\b", "mentor"),
    (r"\b(?:team|squad|club|chapter)\b", "lead"),
    (r"\b(?:dashboards?|tools?|apps?|apis?|services?|pipelines?|websites?|sites?|pages?|features?|"
     r"components?|scrapers?|bots?|cli|librar(?:y|ies)|systems?|platforms?|endpoints?|kernels?)\b", "build"),
]
# when nothing matches: "responsible for X" -> "Owned X". the others ("worked on X") get
# "Contributed to X", which doesn't overclaim what you did (see _verb_for)

# ---------- the weak openers ----------
# (regex, the kind of opener). the verb that replaces it comes from what follows
_OPENERS = [
    (r"(?:(?:was|were|am)\s+)?(?:responsible for|in charge of|tasked with|duties included)", "owner"),
    (r"(?:helped|assisted)(?:\s+(?:to|with|in))?", "helper"),
    (r"worked (?:on|with)", "helper"),
    (r"(?:(?:was|were|am)\s+)?(?:involved in|part of)|participated in|took part in", "helper"),
]
_OPENER_RES = [(re.compile(rf"^(?:{pat})\s+", re.I), kind) for pat, kind in _OPENERS]
_USED_TO_RE = re.compile(r"^(?:used|utilized|utilised|leveraged)\s+(.+?)\s+to\s+([a-z\-]+)\s+(.+)$", re.I)
_USED_RE = re.compile(r"^(?:used|utilized|utilised|leveraged|familiar with|exposure to|knowledge of|"
                      r"basic understanding of)\s+(.+)$", re.I)
_PRONOUN_OPENER_RE = re.compile(r"^(?:I|We|My team and I|Our team|The team and I)\s+", re.I)
_DET_RE = re.compile(r"^(?:the|a|an)\s+", re.I)

# ---------- results (the number placeholders) ----------
# picked by what the bullet is about first, then by role. first match wins
METRIC_TEMPLATES = [
    (r"\b(?:ci|cd|ci/cd|github actions|jenkins|deploys?|releases?)\b",
     "cutting build / deploy time from [X] to [Y] minutes"),
    (r"\btests?\b|testing|coverage", "raising test coverage from [X]% to [Y]%"),
    (r"\b(?:models?|classifiers?|bert|llms?|train|trained|fine-tun\w*|neural|pytorch|tensorflow|"
     r"embeddings?)\b", "improving [accuracy / F1] from [X] to [Y]"),
    (r"\b(?:parallel\w*|openmp|mpi|cuda|kernels?|simd|avx\w*|cache|gpus?|hpc|compilers?)\b",
     "reaching a [X]x speedup on [N] cores"),
    (r"\b(?:dashboards?|reports?)\b", "used by [N] people each week"),
    (r"\b(?:pipelines?|etl|airflow|dbt|warehouse|snowflake|spark|ingest\w*)\b", "processing [N] GB a day"),
    (r"\b(?:ui|pages?|websites?|site|frontend|react|components?|css|bundle)\b",
     "cutting page load time by [X]%"),
    (r"\b(?:apis?|endpoints?|services?|servers?|databases?|quer(?:y|ies)|backend|latency|microservices?)\b",
     "cutting p99 latency by [X]%"),
]
ROLE_METRIC = {
    "backend": "handling [N] requests/sec",
    "frontend": "cutting page load time by [X]%",
    "fullstack": "used by [N] users",
    "ml": "improving [accuracy / F1] from [X] to [Y]",
    "data": "processing [N] GB a day",
    "systems": "reaching a [X]x speedup on [N] cores",
    "general": "saving [X] hours a week",
}
HOW_PLACEHOLDER = "[how / with what]"
_PLACEHOLDER_RE = re.compile(r"\[[^\[\]]+\]")

# ---------- filler ----------
_VAGUE_RE = re.compile(r"\b(?:various|several|many|numerous)\b", re.I)
_A_LOT_RE = re.compile(r"\b(?:a lot of|lots of|a bunch of)\s+", re.I)  # just dropped, "[N]" reads badly there
_ETC_RE = re.compile(r",?\s*(?:\betc\b\.?|and more\b|and so on\b)", re.I)
_SUCCESS_RE = re.compile(r"\bsuccessfully\s+", re.I)
_MID_PRONOUN_RE = re.compile(r"\b(?:my|our)\b", re.I)
# ways to cut a long bullet, tried in order: trailing "which..." clause, after a semicolon, (asides)
_TRIMS = [re.compile(r",?\s+which\s+.*$", re.I), re.compile(r";\s.*$"), re.compile(r"\s*\([^)]*\)")]


def _present(base: str) -> str:
    # build -> builds, fix -> fixes, apply -> applies
    if re.search(r"(?:s|x|z|ch|sh)$", base):
        return base + "es"
    if base.endswith("y") and base[-2] not in "aeiou":
        return base[:-1] + "ies"
    return base + "s"


def conjugate(base: str, tense: str) -> str:
    """base verb -> how it should open a bullet: ("build", "past") -> "Built"."""
    word = _past(base)[0] if tense == "past" else _present(base)
    return word[:1].upper() + word[1:]


# where the "head" of a noun phrase ends: "dashboard | for the sales team", "the data labeling tool | , ..."
_HEAD_END_RE = re.compile(r"\s+(?:for|in|of|with|to|on|at|that|which|using|across|from|into|by)\s+|,", re.I)


def _head(phrase: str) -> tuple[str, str]:
    """'Dashboard for the sales team' -> ('Dashboard', ' for the sales team')."""
    m = _HEAD_END_RE.search(phrase)
    return (phrase[:m.start()], phrase[m.start():]) if m else (phrase, "")


def _verb_for(phrase: str, kind: str) -> tuple[str, str]:
    """Pick a verb for a noun phrase. Returns (base verb, word to put after it, usually '').
    Looks at the main noun first ("dashboard for the sales TEAM" is about a dashboard),
    then the whole phrase."""
    head_words = _head(phrase)[0].lower().split()
    for text in (head_words[-1] if head_words else "", phrase.lower()):
        for pat, verb in KEYWORD_VERBS:
            if re.search(pat, text):
                return verb, ""
    return ("own", "") if kind == "owner" else ("contribute", "to")


def _verb_from_noun(word: str) -> str | None:
    # "migration" -> "migrate", "cleaning" -> "clean", anything else -> None
    w = word.lower()
    if w in NOUN_TO_VERB:
        return NOUN_TO_VERB[w]
    if w.endswith("ing"):
        base = classify_verb(w)[0]
        if base in STRENGTH and STRENGTH[base] != "weak":  # not "machine learning" -> "Learned the machine"
            return base
    return None


def _lower_first(phrase: str) -> str:
    # "Dashboards for sales" -> "dashboards for sales", but leave "React", "AWS", "iOS" alone
    word = phrase.split(" ", 1)[0]
    if word[:1].isupper() and word[1:].islower() and word.lower() not in _proper_nouns():
        return phrase[:1].lower() + phrase[1:]
    return phrase


def _proper_nouns() -> set[str]:
    # every skill name + alias we know, lowercased ("python", "react", "kubernetes"...)
    from .skills_db import all_skills

    names = set()
    for canon, (_, aliases) in all_skills().items():
        names.update(n.lower() for n in (canon, *aliases))
    return names


def _verb_phrase(rest: str, kind: str, tense: str) -> tuple[str, str]:
    """What comes after a weak opener -> a bullet that starts with a verb.
    Returns (new text, the verb it now starts with)."""
    first = rest.split(" ", 1)[0]
    tail = rest[len(first):].strip()
    base, _, _ = classify_verb(first)
    # "building X" / "build X" (after "helped")
    if base in STRENGTH and (first.lower().endswith("ing") or first.lower() == base):
        verb = conjugate(base, tense)
        # "writing X and attending Y" -> "Wrote X and attended Y"
        return f"{verb} {_and_verbs(tail, tense)}".strip(), verb
    # "the development of a REST API" -> "Developed a REST API"
    m = re.match(r"^(?:the|a|an)?\s*(\w+)\s+of\s+(.+)$", rest, re.I)
    if m and m.group(1).lower() in NOUN_TO_VERB:
        verb = conjugate(NOUN_TO_VERB[m.group(1).lower()], tense)
        return f"{verb} {m.group(2)}", verb
    # "a website redesign" -> "Redesigned the website", "data cleaning for X" -> "Cleaned the data for X"
    head, tail = _head(rest)
    words = _DET_RE.sub("", head).split()
    noun_verb = _verb_from_noun(words[-1]) if 2 <= len(words) <= 4 else None
    if noun_verb:
        verb = conjugate(noun_verb, tense)
        return f"{verb} the {' '.join(words[:-1])}{tail}", verb
    # plain noun phrase: guess the verb from what it's about
    base, particle = _verb_for(rest, kind)
    verb = conjugate(base, tense)
    phrase = _lower_first(rest)
    words = head.split()
    if (not particle and phrase[:1].islower() and len(words) == 1
            and not words[0].lower().endswith("s") and not _DET_RE.match(phrase)):
        phrase = "a " + phrase  # "Built dashboard for..." -> "Built a dashboard for..."
    return f"{verb} {particle} {phrase}".replace("  ", " "), verb


def _and_verbs(text: str, tense: str) -> str:
    """'... and cut runtime' -> '... and cuts runtime' when the bullet moves to present tense
    (and the other way round). Only touches words right after 'and' that are clearly verb forms
    (cut, built, writing, builds), not bare words like "model" or "test" that are usually nouns."""
    def fix(m):
        word = m.group(2)
        base = classify_verb(word)[0]
        clearly_verb = word in PAST_TO_BASE or word.endswith("ing") or (word.endswith("s") and word != base)
        if base not in STRENGTH or not clearly_verb:
            return m.group()
        return m.group(1) + conjugate(base, tense).lower()
    return re.sub(r"(\band\s+)([a-z][a-z\-]*)", fix, text)


def _metric_for(text: str, role: str) -> str:
    low = text.lower()
    for pat, phrase in METRIC_TEMPLATES:
        if re.search(pat, low):
            return phrase
    return ROLE_METRIC.get(role, ROLE_METRIC["general"])


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,;.])", r"\1", text)  # "tool ," -> "tool,"
    text = re.sub(r",\s*,", ",", text)
    text = text.strip(" ,;")
    return text[:1].upper() + text[1:]


NUMBER_SLOTS = {"[X]", "[Y]", "[N]"}


def _filled(text: str) -> str:
    # placeholders filled in, so we can score the bullet as if you did it:
    # number slots get a number, the "[how / with what]" kind get a word (they're not a metric)
    return _PLACEHOLDER_RE.sub(lambda m: "10" if m.group() in NUMBER_SLOTS else "something", text)


def rewrite_bullet(text: str, role: str = "general", tense: str = "past",
                   overused: dict[str, int] | None = None) -> dict:
    """Template rewrite of one bullet.

    tense: what the bullet SHOULD be in (past for old roles, see _target_tenses).
    overused: {base verb: how many bullets start with it}, for the "mix up your verbs" note.

    Returns {text (None if the templates had nothing to change), changes, placeholders,
    alt_verbs, score_after, source, tense}.
    """
    if role not in ROLE_METRIC:
        role = "general"
    changes: list[str] = []
    s = text.strip().rstrip(".")
    original_check = check_bullet(s, role=role)
    issue_codes = {i["code"] for i in original_check["issues"]}

    # long bullets first: cut trailing clauses while it's still over the limit
    if len(s.split()) > MAX_WORDS:
        for trim in _TRIMS:
            shorter = _tidy(trim.sub("", s))
            if shorter != s and len(shorter.split()) >= MIN_WORDS:
                s = shorter
                if len(s.split()) <= MAX_WORDS:
                    break
        if len(s.split()) <= MAX_WORDS:
            changes.append(f"cut the extra clause to get it under {MAX_WORDS} words")
        else:
            changes.append("still long - think about splitting it into two bullets")

    # "I built" / "We built" -> "Built". "my team and I" hides your part, so say so
    m = _PRONOUN_OPENER_RE.match(s)
    if m:
        s = s[m.end():]
        changes.append('dropped the pronoun - resumes skip "I" / "we"')
        if "team" in m.group().lower():
            changes.append("say what YOUR part was, not the whole team's")
    if _MID_PRONOUN_RE.search(s):
        s = _MID_PRONOUN_RE.sub("the", s)
        if not m:
            changes.append('swapped "my" / "our" for "the"')

    if _SUCCESS_RE.search(s):
        s = _SUCCESS_RE.sub("", s)
        changes.append('dropped "successfully" - the result already says it worked')
    if _ETC_RE.search(s):
        s = _ETC_RE.sub("", s)
        changes.append('dropped "etc." - name the things or leave them out')
    if _VAGUE_RE.search(s):
        s = _VAGUE_RE.sub("[N]", s)
        changes.append("swapped vague words for [N] - put the real count in")
    if _A_LOT_RE.search(s):
        s = _A_LOT_RE.sub("", s)
        changes.append('dropped "a lot of" - give the number instead if you know it')

    # ---------- the opening verb ----------
    verb = None
    for opener_re, kind in _OPENER_RES:
        m = opener_re.match(s)
        if m and s[m.end():].strip():
            phrase = m.group().strip()
            s, verb = _verb_phrase(s[m.end():].strip(), kind, tense)
            changes.append(f'led with "{verb}" instead of "{phrase.lower()}"')
            if kind == "helper":
                changes.append(f'double-check "{verb}" matches your part - '
                               "if you did one piece, name that piece")
            break
    else:
        m_to = _USED_TO_RE.match(s)
        m_used = _USED_RE.match(s)
        to_base = classify_verb(m_to.group(2))[0] if m_to else None
        if m_to and to_base in STRENGTH:
            # "Used Python to build a scraper" -> "Built a scraper with Python"
            verb = conjugate(to_base, tense)
            s = f"{verb} {m_to.group(3)} with {m_to.group(1)}"
            changes.append(f'led with what you did ("{verb}"), the tool goes after it')
        elif m_used:
            # "Utilized TypeScript and Tailwind" -> "Built [what] with TypeScript and Tailwind"
            base, _ = _verb_for(m_used.group(1), "owner")
            verb = conjugate("build" if base == "own" else base, tense)
            s = f"{verb} [what] with {m_used.group(1)}"
            changes.append(f'show the tool in use: "{verb} [what] with ..." beats listing it')
        else:
            first = s.split(" ", 1)[0] if s else ""
            base, strength, t = classify_verb(first) if first else (None, "none", None)
            if strength == "none" and s:
                # no verb at all ("Dashboard for the sales team") -> put one in front
                s, verb = _verb_phrase(s, "owner", tense)
                changes.append(f'started with a verb ("{verb}")')
            elif base in STRENGTH and t and t != tense:
                # right verb, wrong tense. also "... and cut X" -> "... and cuts X" so it still reads right
                verb = conjugate(base, tense)
                s = verb + _and_verbs(s[len(first):], tense)
                changes.append(f"switched to {tense} tense ({verb})")
            else:
                verb = conjugate(base, tense) if base in STRENGTH else first
                if strength == "weak":
                    # "Learned React", "Did code reviews": no template for these, the alt verbs below help
                    changes.append(f'"{first}" is still weak - lead with what you did with it')

    # ---------- too short / no number ----------
    words_now = len(_PLACEHOLDER_RE.sub("x", s).split())
    if words_now < MIN_WORDS - 2 and "[what]" not in s:
        s = f"{s} {HOW_PLACEHOLDER}"
        changes.append(f"added {HOW_PLACEHOLDER} - say how you did it")
    if not check_bullet(_filled(s), role=role)["has_metric"]:
        s = f"{s}, {_metric_for(s, role)}"
        changes.append("added a result with placeholders - fill in the real numbers (or drop it)")

    s = _tidy(s)
    base = classify_verb(s.split(" ", 1)[0])[0] if s else None
    if overused and base in overused:
        verb = conjugate(base, tense)
        changes.append(f'"{verb}" starts {overused[base]} of your bullets - try another verb')
    alts = [conjugate(v, tense) for v in ROLE_VERBS[role] if v != base][:ALT_VERBS_SHOWN]

    changed = s != _tidy(text.strip().rstrip("."))
    # rules-only score of the new version, as if the [placeholders] were filled in
    after = check_bullet(_filled(s), role=role)
    return {
        "text": s if changed else None,
        "changes": changes,
        "placeholders": list(dict.fromkeys(_PLACEHOLDER_RE.findall(s))) if changed else [],
        "alt_verbs": alts,
        "score_after": _score(after) if changed else None,
        "source": "template",
        "tense": tense,  # what tense the rewrite is in, the "ask the LLM" button sends it back
        "_issues": sorted(issue_codes),  # internal, for the LLM prompt
    }


# ---------- which tense each bullet should be in ----------

def _target_tenses(bullets: list[dict]) -> list[str]:
    """Past roles -> past. Current roles -> whatever most of that role's bullets use
    (ties go to past), same rule the tense check in bullets.py uses."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for b in bullets:
        groups.setdefault((b.get("section", ""), b.get("entry", "")), []).append(b)
    main = {}
    for key, group in groups.items():
        counts = Counter(b.get("tense") for b in group if b.get("tense"))
        current = bool(_CURRENT_RE.search(key[1] or ""))
        main[key] = "present" if current and counts["present"] > counts["past"] else "past"
    return [main[(b.get("section", ""), b.get("entry", ""))] for b in bullets]


def _overused(bullets: list[dict], report: dict | None) -> dict[str, int]:
    if not report:
        return {}
    out = {}
    for o in report.get("overused_verbs", []):
        base = classify_verb(o["verb"])[0]
        if base:
            out[base] = o["count"]
    return out


def add_rewrites(report: dict, role: str = "general") -> dict:
    """Give every bullet with a problem a `rewrite` suggestion (templates only, fast).
    Bullets with no issues get rewrite=None. Changes the bullets report in place + returns it."""
    bullets = report["bullets"]
    overused = _overused(bullets, report)
    for b, tense in zip(bullets, _target_tenses(bullets)):
        if b["issues"]:
            rw = rewrite_bullet(b["text"], role=role, tense=tense, overused=overused)
            rw.pop("_issues")
            b["rewrite"] = rw
        else:
            b["rewrite"] = None
    return report


# ---------- optional LLM hook ----------

MAX_LLM_BULLETS = 25  # don't fire off 80 LLM calls for one giant resume
LLM_MAX_WORDS = MAX_WORDS + 8  # a little slack, placeholders make bullets longer

PROMPT = """You rewrite one resume bullet for a {label} software engineering role.
Rules:
- start with a strong action verb in {tense} tense
- keep every fact from the original, and do NOT add new facts, tools or results
- never make up numbers. where a number would help, write a placeholder in square brackets,
  like [X]% or [N] users
- no "I", "my" or "we"
- under {max_words} words, one line, no quotes
Problems found in it: {problems}
Original: {original}
A simple template rewrite, improve on it if you can: {template}
Reply with the rewritten bullet only."""

ROLE_LABELS = {"backend": "backend", "frontend": "frontend", "fullstack": "full-stack", "ml": "ML/AI",
               "data": "data", "systems": "systems/HPC", "general": "general"}


def build_prompt(original: str, template: str | None, role: str, tense: str, issues: list[str]) -> str:
    return PROMPT.format(label=ROLE_LABELS.get(role, "general"), tense=tense, max_words=MAX_WORDS,
                         problems=", ".join(issues) or "none", original=original,
                         template=template or original)


# a number not glued to a letter, so "p99", "S3" and "GPT-4" don't count (same idea as bullets.py)
_NUM_RE = re.compile(r"(?<![A-Za-z\d.\-])\d[\d,.]*")


# why the guard threw an LLM answer out. the eval counts these, the web app shows them
GUARD_REASONS = {
    "empty": "the LLM sent back nothing",
    "too_long": f"the LLM's answer was over {LLM_MAX_WORDS} words",
    "made_up_number": "the LLM added a number that isn't in your bullet",
}


def check_llm_output(original: str, output: str) -> tuple[str | None, str | None]:
    """The guard. Returns (cleaned-up bullet, None) or (None, reason code from GUARD_REASONS)."""
    lines = [ln.strip() for ln in (output or "").splitlines() if ln.strip()]
    if not lines:
        return None, "empty"
    s = re.sub(r"^(?:[-*•]\s*|\d+[.)]\s*)", "", lines[0]).strip().strip('"\'`').strip()
    if not s:
        return None, "empty"
    if len(s.split()) > LLM_MAX_WORDS:
        return None, "too_long"
    # every number outside [placeholders] has to already be in the original bullet
    known = {n.rstrip(".,") for n in _NUM_RE.findall(original)}
    for n in _NUM_RE.findall(_PLACEHOLDER_RE.sub("", s)):
        if n.rstrip(".,") not in known:
            return None, "made_up_number"
    return s, None


def clean_llm_output(original: str, output: str) -> str | None:
    """Same guard, just the bullet (None = don't trust it)."""
    return check_llm_output(original, output)[0]


def llm_status() -> dict:
    """Is an LLM set up on this server? The web app only shows the "ask the LLM" button if so.
    Just the model name goes out, never the URL or key."""
    if not os.environ.get("RESUME_OPTIMIZER_LLM_URL", "").strip():
        return {"enabled": False, "model": None}
    return {"enabled": True, "model": os.environ.get("RESUME_OPTIMIZER_LLM_MODEL", "llama3.2")}


def llm_from_env() -> Callable[[str], str] | None:
    """An LLM hook for any OpenAI-compatible chat API, or None if it's not set up.

    RESUME_OPTIMIZER_LLM_URL    base URL, e.g. http://localhost:11434/v1 (Ollama)
    RESUME_OPTIMIZER_LLM_MODEL  model name (default llama3.2)
    RESUME_OPTIMIZER_LLM_KEY    API key, if the server wants one
    """
    url = os.environ.get("RESUME_OPTIMIZER_LLM_URL", "").strip()
    if not url:
        return None
    model = os.environ.get("RESUME_OPTIMIZER_LLM_MODEL", "llama3.2")
    key = os.environ.get("RESUME_OPTIMIZER_LLM_KEY", "")

    def call(prompt: str) -> str:
        import urllib.request

        body = json.dumps({"model": model, "temperature": 0.3,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        return data["choices"][0]["message"]["content"]

    return call


def llm_rewrite(original: str, template: dict, role: str, tense: str,
                llm: Callable[[str], str]) -> tuple[dict | None, str | None, str | None]:
    """Ask the LLM for one bullet. template = rewrite_bullet()'s result (goes in the prompt).
    Returns (rewrite dict shaped like the template one, error message, guard reason code).
    Exactly one of rewrite / error is set."""
    try:
        out = llm(build_prompt(original, template["text"], role, tense, template.get("_issues", [])))
    except Exception as e:  # network down, bad key, timeout... caller keeps the template one
        return None, f"{type(e).__name__}: {e}", None
    clean, reason = check_llm_output(original, out)
    if clean is None:
        return None, GUARD_REASONS[reason], reason
    base = classify_verb(clean.split(" ", 1)[0])[0]
    return {
        "text": clean,
        "changes": ["rewritten by the LLM - check it only says what you actually did"],
        "placeholders": list(dict.fromkeys(_PLACEHOLDER_RE.findall(clean))),
        # same verb ideas as the template, minus the one the LLM already used
        "alt_verbs": [conjugate(v, tense) for v in ROLE_VERBS.get(role, ROLE_VERBS["general"])
                      if v != base][:ALT_VERBS_SHOWN],
        "score_after": _score(check_bullet(_filled(clean), role=role)),
        "source": "llm",
        "tense": tense,
    }, None, None


def _apply_llm(bullets: list[dict], originals: list[str], tenses: list[str], role: str,
               llm: Callable[[str], str]) -> tuple[int, str | None]:
    """Swap template rewrites for LLM ones where the LLM gives something usable.
    Returns (how many it rewrote, last error if any)."""
    used, error, calls = 0, None, 0
    for b, original, tense in zip(bullets, originals, tenses):
        rw = b["rewrite"]
        if rw is None or calls >= MAX_LLM_BULLETS:
            continue
        calls += 1
        new, err, reason = llm_rewrite(original, rw, role, tense, llm)
        if new is None:
            # reason set = the guard threw it out, otherwise the call itself failed
            error = f"the LLM's answer didn't pass the checks ({err}), kept the template" if reason else err
            continue
        new.pop("alt_verbs")  # keep the template's verb ideas, same as before
        rw.update(new)
        used += 1
    return used, error


def compare_rewrite(text: str, role: str = "general", tense: str = "past",
                    llm: Callable[[str], str] | None = None) -> dict:
    """For the web app's "ask the LLM" button: the template rewrite and the LLM's, side by side.

    One bullet at a time on purpose: you click it for the bullet you care about, instead of
    waiting on 25 LLM calls for the whole resume. llm=None -> llm_from_env().
    If the LLM fails (or its answer fails the guard) you still get the template + the reason.
    """
    if role not in ROLE_METRIC:
        role = "general"
    text = text.strip()
    template = rewrite_bullet(text, role=role, tense=tense)
    issues = template["_issues"]
    hook = llm or llm_from_env()
    if hook is None:
        result, error = None, "no LLM set up on this server (set RESUME_OPTIMIZER_LLM_URL)"
    else:
        result, error, _ = llm_rewrite(text, template, role, tense, hook)
    template.pop("_issues")
    return {
        "text": text,
        "role": role,
        "score": _score(check_bullet(text, role=role)),  # rules-only score of the original
        "issues": issues,
        "template": template,
        "llm": result,
        "error": error,
    }


def rewrite_report(resume_text: str | None = None, bullets: list[str] | None = None,
                   role: str = "general", llm: Callable[[str], str] | None = None,
                   use_llm: bool = False) -> dict:
    """For POST /bullets/rewrite and the CLI's --rewrite: rewrite suggestions for every weak bullet.

    Send a resume (bullets get pulled out of Experience / Projects, tense follows each role)
    or a plain list of bullets (treated as past roles). use_llm=True tries the LLM hook
    (llm, or llm_from_env() if none is passed) and falls back to the templates.
    """
    if role not in ROLE_METRIC:
        role = "general"
    if bullets is not None:
        rep = {"bullets": [], "overused_verbs": []}
        for text in bullets:
            c = check_bullet(text, role=role)
            c.update(section=None, entry=None, score=_score(c))
            rep["bullets"].append(c)
    else:
        rep = bullet_report(resume_text or "", role=role)
    checked = rep["bullets"]
    tenses = _target_tenses(checked)
    overused = _overused(checked, rep)
    for b, tense in zip(checked, tenses):
        if b["issues"]:
            b["rewrite"] = rewrite_bullet(b["text"], role=role, tense=tense, overused=overused)
        else:
            b["rewrite"] = None

    llm_info = {"requested": use_llm, "used": 0, "error": None}
    if use_llm:
        hook = llm or llm_from_env()
        if hook is None:
            llm_info["error"] = "no LLM set up (set RESUME_OPTIMIZER_LLM_URL), used the templates"
        else:
            llm_info["used"], llm_info["error"] = _apply_llm(checked, [b["text"] for b in checked], tenses,
                                                             role, hook)
    for b in checked:
        if b["rewrite"]:
            b["rewrite"].pop("_issues", None)

    return {
        "role": role,
        "total": len(checked),
        "rewritten": sum(bool(b["rewrite"] and b["rewrite"]["text"]) for b in checked),
        "llm": llm_info,
        "bullets": [{"text": b["text"], "section": b["section"], "entry": b["entry"], "score": b["score"],
                     "issues": [i["code"] for i in b["issues"]], "rewrite": b["rewrite"]} for b in checked],
    }
