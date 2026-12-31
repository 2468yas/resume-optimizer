"""Bullet quality checker: are your resume bullets actually good bullets?

The gap analysis checks WHAT is on the resume. This checks HOW it's written,
one bullet at a time, the same stuff a recruiter skims for in ~6 seconds:

- starts with a strong action verb ("Built", "Profiled", "Fine-tuned"), not
  "Helped", "Worked on", or "Responsible for"
- has a number in it (users, %, latency, speedup, accuracy...)
- no weak / vague phrases ("various", "etc", "familiar with")
- not too short (says nothing) or too long (nobody reads it)
- tense: past roles in past tense, and no mixing inside one role
- no "I" / "my" / "we" (resumes drop the pronouns)

Every bullet gets a 0-100 score (start at 100, lose points per problem) and
the whole thing gets an average. Doesn't touch the job-match score, it's about
the writing, not the fit.
"""

from __future__ import annotations

import re
from collections import Counter

# ---------- verbs ----------
# base forms. past tense is generated (see _past) except for the irregular ones below.
# covers all the SWE flavors: backend, frontend, full-stack, ML/AI, data, systems/HPC
STRONG_VERBS = """
accelerate achieve adopt aggregate analyze animate annotate architect author automate benchmark
boost build cache clean coach compile consolidate containerize convert curate cut debug decrease
deliver deploy design detect develop diagnose discover document drive earn eliminate embed enable
encrypt engineer establish evaluate expand extract fine-tune fix forecast generate grow
halve harden identify implement improve increase index ingest initiate instrument integrate
introduce invent launch lead mentor migrate model modernize monitor negotiate optimize orchestrate
overhaul own parallelize partition pioneer port predict present profile prototype provision
publish quantify rebuild redesign reduce refactor release render research resolve revamp rewrite
save scale secure shard ship simplify spearhead speed standardize streamline teach test train
transform translate triage troubleshoot tune unblock unify validate vectorize verify visualize win
write
""".split()

# fine verbs that just don't say much on their own. no penalty, just not "strong"
OK_VERBS = """
add apply collaborate communicate conduct configure contribute coordinate create edit gather
handle maintain manage modify organize perform plan prepare query review run set support update
""".split()

# verbs that undersell what you did
WEAK_VERBS = "assist attend be do gain get have help learn participate try use utilize work".split()

IRREGULAR_PAST = {
    "build": ["built"], "rebuild": ["rebuilt"], "write": ["wrote"], "rewrite": ["rewrote"],
    "lead": ["led"], "cut": ["cut"], "drive": ["drove"], "speed": ["sped"], "win": ["won"],
    "teach": ["taught"], "grow": ["grew"], "run": ["ran"], "set": ["set"], "do": ["did"],
    "get": ["got"], "have": ["had"], "be": ["was", "were"], "learn": ["learned", "learnt"],
    # these double the last letter
    "ship": ["shipped"], "plan": ["planned"], "embed": ["embedded"], "debug": ["debugged"],
    # US + UK spelling both show up
    "model": ["modeled", "modelled"],
}


# words ending in -ed that are adjectives, not something you did
NOT_VERBS = set("""
based driven powered focused oriented related backed hosted advanced distributed detailed experienced
skilled talented dedicated motivated interested certified limited
""".split())


def _past(base: str) -> list[str]:
    if base in IRREGULAR_PAST:
        return IRREGULAR_PAST[base]
    if base.endswith("e"):
        return [base + "d"]  # optimize -> optimized
    if base.endswith("y") and base[-2] not in "aeiou":
        return [base[:-1] + "ied"]  # apply -> applied (but deploy -> deployed)
    return [base + "ed"]


STRENGTH = {**{v: "strong" for v in STRONG_VERBS}, **{v: "ok" for v in OK_VERBS},
            **{v: "weak" for v in WEAK_VERBS}}
# past form -> base form, e.g. "optimized" -> "optimize"
PAST_TO_BASE = {p: base for base in STRENGTH for p in _past(base)}


def _base_from_present(word: str) -> str | None:
    """'builds' / 'building' / 'build' -> 'build'. None if it's not a verb we know."""
    candidates = [word]
    if word.endswith("ies"):
        candidates.append(word[:-3] + "y")  # applies -> apply
    if word.endswith("es"):
        candidates.append(word[:-2])  # fixes -> fix
    if word.endswith("s"):
        candidates.append(word[:-1])  # builds -> build
    if word.endswith("ing"):
        stem = word[:-3]
        candidates += [stem, stem + "e", stem[:-1]]  # building, optimizing, shipping
    for c in candidates:
        if c in STRENGTH:
            return c
    return None


def classify_verb(word: str) -> tuple[str | None, str, str | None]:
    """First word of a bullet -> (base verb, strength, tense).

    strength: strong / ok / weak / none (not a verb we recognize)
    tense: past / present / None (can't tell, e.g. "cut" or "set")
    """
    w = word.lower()
    past_base = PAST_TO_BASE.get(w)
    present_base = _base_from_present(w)
    base = past_base or present_base
    if base:
        if past_base and present_base:
            tense = None  # "cut", "set", "found": same word both ways
        else:
            tense = "past" if past_base else "present"
        return base, STRENGTH[base], tense
    last = w.split("-")[-1]  # "re-architected" -> "architected", "docker-based" -> "based"
    if w.endswith("ed") and len(w) > 4 and last not in NOT_VERBS:
        # a past-tense verb we just don't have in the list ("Shortened", "Re-architected")
        return w, "ok", "past"
    return None, "none", None


# ---------- phrases ----------
# (regex, what to say). checked anywhere in the bullet, case-insensitive
WEAK_PHRASES = [
    (r"responsible for|duties included|tasked with|in charge of",
     'says what your job was, not what you did - start with a verb like "Owned", "Led" or "Built"'),
    (r"helped (?:to |with |in )?|assisted (?:with|in)",
     'undersells your part - say what YOU did ("Built", "Implemented", "Fixed")'),
    (r"worked on|worked with",
     'is vague - name the work ("Built", "Shipped", "Optimized", "Trained")'),
    (r"participated in|involved in|was part of|took part in",
     "hides your role - say what you personally did"),
    (r"familiar with|exposure to|knowledge of|basic understanding",
     "reads like a skills list - show it with something you built and what it did"),
    (r"utilized|utilised",
     'can just be "used" (or better, the actual verb)'),
    (r"\bvarious\b|\betc\b\.?|and more\b|a lot of|lots of|\bmany\b|\bseveral\b",
     "is vague - name the things or give a number"),
    (r"successfully",
     'is filler - the result already shows it worked'),
]
_WEAK_PHRASE_RES = [(re.compile(rf"\b(?:{pat})", re.I), msg) for pat, msg in WEAK_PHRASES]

# "I" but not "I/O" (systems people write that a lot)
PRONOUN_RE = re.compile(r"\bI\b(?!/)|\b(?:[Mm]y|[Mm]e|[Ww]e|[Oo]ur)\b")

# what to measure, by role, so the "add a number" tip is actually useful
METRIC_IDEAS = {
    "backend": "requests/sec, p99 latency, uptime, users served, cost saved",
    "frontend": "load time, Lighthouse score, bundle size, conversion or engagement",
    "fullstack": "users, page load time, API latency, features shipped",
    "ml": "accuracy / F1 / AUC, training time, inference latency, dataset size",
    "data": "rows or GB per day, pipeline runtime, query speedup, people using the dashboard",
    "systems": "speedup (e.g. 3.2x), throughput, GFLOPS, memory use, cores / nodes scaled to",
    "general": "users, % faster, time saved, $ saved, team size",
}

# a "real" number: not glued to a letter (S3, EC2, x86, GPT-4 don't count)
_NUMBER_RE = re.compile(r"(?<![A-Za-z\d.\-])\d[\d,.]*")
_NUMBER_WORDS = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|dozens?|hundreds?|thousands?|millions?|"
    r"billions?|doubled|tripled|halved)\b", re.I)


def has_metric(text: str) -> bool:
    if "%" in text or "$" in text or _NUMBER_WORDS.search(text):
        return True
    for m in _NUMBER_RE.finditer(text):
        if not re.fullmatch(r"(19|20)\d\d", m.group()):  # a lone year isn't a metric
            return True
    return False


# ---------- finding the bullets ----------
BULLET_SECTIONS = ["experience", "projects", "leadership"]
_MARKER_RE = re.compile(r"^\s*(?:[•·▪▫◦●○■□►▸‣⁃*\-–—]|\d{1,2}[.)])\s+")
_CURRENT_RE = re.compile(r"\b(?:present|current|now|ongoing)\b", re.I)


def _starts_with_verb(line: str) -> bool:
    words = line.split()
    return bool(words) and (classify_verb(_first_word(line))[0] is not None
                            or any(r.match(line) for r, _ in _WEAK_PHRASE_RES))


def _first_word(text: str) -> str:
    m = re.match(r"[A-Za-z][A-Za-z\-']*", text.strip())
    return m.group() if m else ""


def extract_bullets(resume_text: str) -> list[dict]:
    """Pull bullets out of the experience / projects / leadership sections.

    Each one remembers which entry (job or project line) it sits under, which is
    how tense checking knows whether it's a current role or a past one.
    """
    from .sections import split_sections

    sections = split_sections(resume_text)
    targets = [s for s in BULLET_SECTIONS if s in sections]
    if not targets:  # no headers at all? just scan the whole thing
        sections, targets = {"resume": resume_text}, ["resume"]

    bullets = []
    for sec in targets:
        lines = [line.rstrip() for line in sections[sec].splitlines() if line.strip()]
        # some resumes (or PDF exports) lose the bullet symbols. then a line counts
        # as a bullet if it starts with a verb or a weak phrase like "Responsible for"
        has_markers = any(_MARKER_RE.match(line) for line in lines)
        entry = ""
        for line in lines:
            if has_markers:
                is_bullet = bool(_MARKER_RE.match(line))
            else:
                is_bullet = _starts_with_verb(line.strip())
            text = _MARKER_RE.sub("", line).strip()
            if is_bullet:
                bullets.append({"text": text, "section": sec, "entry": entry,
                                "current": bool(_CURRENT_RE.search(entry))})
            elif (bullets and bullets[-1]["section"] == sec and bullets[-1]["entry"] == entry
                  and text[:1].islower()):
                # PDF line wrap: a lowercase line right after a bullet is the rest of that bullet
                bullets[-1]["text"] += " " + text
            else:
                entry = text  # job title / company / project name line
    return bullets


# ---------- scoring ----------
MIN_WORDS = 8  # shorter than this usually leaves out how or what happened
MAX_WORDS = 32  # longer than this is two bullets, or a paragraph
OVERUSED_AT = 3  # same opening verb 3+ times starts to read like a template

PENALTY = {
    "weak_phrase": 20,
    "weak_verb": 20,
    "no_verb": 15,
    "no_metric": 20,
    "too_short": 15,
    "too_long": 10,
    "tense": 10,
    "pronoun": 10,
}


def check_bullet(text: str, role: str = "general") -> dict:
    """All the checks on one bullet (tense is done later, it needs the other bullets)."""
    issues = []
    first = _first_word(text)
    base, strength, tense = classify_verb(first) if first else (None, "none", None)
    words = len(text.split())

    phrase_hits = [(r.search(text), msg) for r, msg in _WEAK_PHRASE_RES]
    phrase_hits = [(m, msg) for m, msg in phrase_hits if m]
    for m, msg in phrase_hits:
        issues.append({"code": "weak_phrase", "message": f'"{m.group().strip()}" {msg}'})

    opens_with_phrase = any(m.start() == 0 for m, _ in phrase_hits)
    if strength == "weak" and not opens_with_phrase:  # don't say "Helped" is weak twice
        issues.append({"code": "weak_verb",
                       "message": f'"{first}" is a weak opener - lead with what you did '
                                  '("Built", "Designed", "Reduced")'})
    elif strength == "none" and not opens_with_phrase:
        issues.append({"code": "no_verb",
                       "message": "start with an action verb (Built, Designed, Optimized, Trained...)"})

    metric = has_metric(text)
    if not metric:
        ideas = METRIC_IDEAS.get(role, METRIC_IDEAS["general"])
        issues.append({"code": "no_metric", "message": f"no number - add one if you can ({ideas})"})

    if words < MIN_WORDS:
        issues.append({"code": "too_short",
                       "message": f"only {words} words - say what you did, how, and what changed"})
    elif words > MAX_WORDS:
        issues.append({"code": "too_long",
                       "message": f"{words} words - trim it or split it into two bullets"})

    if PRONOUN_RE.search(text):
        issues.append({"code": "pronoun", "message": 'drop "I" / "my" / "we" - resumes skip the pronouns'})

    return {
        "text": text,
        "first_word": first,
        "verb": base,
        "verb_strength": strength,
        "tense": tense,
        "has_metric": metric,
        "words": words,
        "issues": issues,
    }


def _check_tense(checked: list[dict]) -> None:
    """Past roles -> past tense. Current roles can be present tense, just don't mix.
    Adds a 'tense' issue straight onto the bullets that break the rule."""
    by_entry: dict[tuple[str, str], list[dict]] = {}
    for b in checked:
        by_entry.setdefault((b["section"], b["entry"]), []).append(b)

    for group in by_entry.values():
        if not group[0]["current"]:
            for b in group:
                if b["tense"] == "present":
                    b["issues"].append({"code": "tense",
                                        "message": "this role is over - use past tense "
                                                   f'(e.g. "{_shown(b["verb"])}")'})
            continue
        # current role: whichever tense most bullets use wins, flag the others
        counts = Counter(b["tense"] for b in group if b["tense"])
        if len(counts) < 2:
            continue
        main = "present" if counts["present"] > counts["past"] else "past"
        for b in group:
            if b["tense"] and b["tense"] != main:
                msg = f"mixes tenses - the other bullets in this role use {main} tense"
                b["issues"].append({"code": "tense", "message": msg})


def _shown(verb: str) -> str:
    # how to print a verb in a tip: "build" -> "Built". unknown "-ed" verbs are already past tense
    return (_past(verb)[0] if verb in STRENGTH else verb).capitalize()


def _score(bullet: dict) -> int:
    lost = sum(PENALTY[code] for code in {i["code"] for i in bullet["issues"]})  # each kind counts once
    return max(0, 100 - lost)


def bullet_report(resume_text: str, role: str = "general") -> dict:
    """The `bullets` block of the report. role only changes the metric ideas."""
    if role not in METRIC_IDEAS:
        role = "general"
    found = extract_bullets(resume_text)
    checked = []
    for b in found:
        c = check_bullet(b["text"], role=role)
        c.update(section=b["section"], entry=b["entry"], current=b["current"])
        checked.append(c)
    _check_tense(checked)
    for c in checked:
        c["score"] = _score(c)

    verb_counts = Counter(c["verb"] for c in checked if c["verb"])
    overused = [{"verb": _shown(v), "count": n}
                for v, n in verb_counts.most_common() if n >= OVERUSED_AT]

    tenses = {c["tense"] for c in checked if c["tense"]}
    total = len(checked)
    score = round(sum(c["score"] for c in checked) / total) if total else None
    for c in checked:
        # rule_score = what these checks alone say. classifier.add_classifier() can blend the
        # PyTorch net's opinion into "score" later, so keep the rules-only number around too
        c["rule_score"] = c["score"]
        c["classifier"] = None
    return {
        "score": score,
        "rule_score": score,
        "total": total,
        "strong_starts": sum(c["verb_strength"] == "strong" for c in checked),
        "with_metrics": sum(c["has_metric"] for c in checked),
        "tense": ("mixed" if len(tenses) > 1 else next(iter(tenses))) if tenses else None,
        "metric_ideas": METRIC_IDEAS[role],
        "overused_verbs": overused,
        "bullets": [{k: c[k] for k in ("text", "section", "entry", "score", "rule_score", "verb_strength",
                                       "tense", "has_metric", "words", "issues", "classifier")}
                    for c in checked],
        "tips": _tips(checked, overused, role),
        "classifier": None,  # filled in by classifier.add_classifier()
    }


def _bullets(n: int) -> str:
    return f"{n} bullet" if n == 1 else f"{n} bullets"


def _tips(checked: list[dict], overused: list[dict], role: str) -> list[str]:
    """Resume-wide tips, the problem that hits the most bullets first."""
    total = len(checked)
    if not total:
        return ["No bullets found under Experience / Projects - list what you did as bullet points"]

    def count(*codes):
        # how many bullets have at least one of these issues (a bullet only counts once)
        return sum(any(i["code"] in codes for i in c["issues"]) for c in checked)

    tips = []  # (how many bullets it affects, tip)
    if n := count("no_metric"):
        tips.append((n, f"{n} of {total} bullets have no numbers - add metrics like {METRIC_IDEAS[role]}"))
    if n := count("weak_phrase", "weak_verb"):
        tips.append((n, f'{_bullets(n)} with weak or vague wording ("responsible for", "helped with", '
                        '"worked on", "various") - lead with a strong verb and what you actually did'))
    if n := count("no_verb"):
        tips.append((n, f"{_bullets(n)} not starting with an action verb"))
    if n := count("tense"):
        tips.append((n, f"{_bullets(n)} in the wrong tense - past roles in past tense, one tense per role"))
    if n := count("too_long"):
        tips.append((n, f"{_bullets(n)} over {MAX_WORDS} words - keep each one to 1-2 lines"))
    if n := count("too_short"):
        tips.append((n, f"{_bullets(n)} under {MIN_WORDS} words - add how you did it and the result"))
    if n := count("pronoun"):
        tips.append((n, f'{_bullets(n)} using "I" / "my" / "we" - drop the pronouns'))
    for o in overused:
        tips.append((o["count"], f'{o["count"]} bullets start with "{o["verb"]}" - mix up the verbs'))
    tips.sort(key=lambda t: -t[0])  # stable sort, so ties keep the order above
    return [tip for _, tip in tips]
