"""spaCy NER for skills + finding skills the taxonomy doesn't know about yet.

Two parts:

1. EntityRuler. Every skill + alias in skills_db.py becomes a spaCy token pattern,
   so spaCy tags them as SKILL entities (ent.ent_id_ = the canonical name).
   It finds the same skills as the regex extractor in skills.py (a test checks they
   agree on every sample file), but now we have real token spans to work with.

2. Discovery. Postings name tools we've never heard of (Temporal, Dagster, eBPF...).
   We look for things that *look* like skills but the ruler didn't tag:
     - "list": sits in a comma list next to known skills ("Go, Temporal, and Redis")
     - "cue": comes right after "experience with", "using", "such as", ...
     - "shape": looks like a tech name on its own (ClickHouse, vLLM, Socket.IO)
   Candidates are the noun phrases in those spots. If spaCy's small English model
   (en_core_web_sm) is installed we use its real noun chunks + part-of-speech tags
   to drop verbs / places / people; without it a list item trimmed down to its
   capitalized words stands in for the noun phrase. Both are lazy-loaded once.
   Lowercase tool names (gdb, perf, jq, pnpm, wandb) are way harder, since they look
   just like English words ("build", "metrics"). Those only count when they're a whole
   list item or come right after a cue ("tools like gdb and perf"), AND the word itself
   looks like a tool: no vowels / has a digit, or short and not a common English word.

Nothing here changes the match score, it's extra info (a guess, not a fact).
"""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from functools import lru_cache

from .skills import SkillHit
from .skills_db import all_skills, is_case_sensitive, taxonomy_key

LABEL = "SKILL"
# set RESUME_OPTIMIZER_SPACY_MODEL="" to always use the blank (rule-based only) pipeline
MODEL_NAME: str | None = os.environ.get("RESUME_OPTIMIZER_SPACY_MODEL", "en_core_web_sm") or None
MAX_DISCOVERED = 15

# words that split a line into list items ("Python, Go / Rust and C++")
SEPARATORS = {",", ";", "/", "|", "(", ")", "[", "]", "&", "and", "or", "•", "·", "▪", "etc", "etc.",
              "e.g.", "i.e.", "eg", "plus"}
# a clause needs one of these to count as a real list (a "Title - Team (Company)" header line doesn't)
LIST_SEPARATORS = {",", ";", "|", "/", "and", "or"}
DASHES = {"-", "–", "—"}  # only split on these with spaces around them, so "Ray-Tune" stays whole
CLAUSE_ENDS = {".", "!", "?", ":"}
# "experience with X", "using X"... -> X is probably a skill
CUES = [
    ("experience", "with"), ("experience", "in"), ("knowledge", "of"), ("familiarity", "with"),
    ("familiar", "with"), ("proficiency", "in"), ("proficient", "in"), ("using",), ("built", "with"),
    ("such", "as"), ("like",), ("including",), ("expertise", "in"), ("exposure", "to"),
]
# capitalized words that show up in resumes / postings all the time and are never a skill
GENERIC = {
    # job titles + posting boilerplate
    "engineer", "engineers", "engineering", "developer", "developers", "intern", "internship",
    "scientist", "analyst", "manager", "lead", "architect", "senior", "junior", "staff", "principal",
    "team", "teams", "role", "about", "requirements", "responsibilities", "qualifications", "nice",
    "bonus", "preferred", "plus", "remote", "hybrid", "onsite", "experience", "strong", "solid",
    "good", "great", "excellent", "familiarity", "knowledge", "understanding", "background",
    "ability", "years", "year", "we", "you", "our", "your", "i", "a", "an", "the", "this", "it",
    "who", "what", "join", "us", "usa", "u.s.", "eoe", "benefits", "salary",
    # companies, schools, degrees
    "inc", "inc.", "corp", "corp.", "co", "co.", "llc", "ltd", "company", "fictional", "example",
    "university", "college", "school", "institute", "state", "b.s.", "m.s.", "bs", "ms", "ba", "phd",
    "ph.d.", "gpa", "bachelor", "master", "degree", "coursework", "relevant", "expected", "dean",
    "honors", "award", "awards", "hackathon",
    # resume section headers
    "education", "projects", "project", "skills", "technical", "tools", "languages", "frameworks",
    "summary", "objective", "leadership", "certifications", "interests", "activities", "other",
    # contact stuff
    "linkedin", "email", "phone", "github.com", "portfolio", "website",
    # dates
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec", "spring", "summer", "fall", "winter", "present", "current", "now",
    # super common capitalized-at-line-start words in bullets / postings
    "work", "build", "design", "own", "run", "ship", "help", "use", "add", "keep", "take", "write",
    "train", "publish", "model", "comfortable", "publications", "open", "source", "new", "api",
    "apis", "sdk", "ui", "ux", "ai", "qa", "ok", "aa", "aaa",
    # metrics (they're numbers you report, not skills you list)
    "map", "auc", "roc", "rmse", "mae", "f1", "p50", "p95", "p99", "qps", "rps", "kpi", "kpis", "slo",
    "slos", "sla", "slas", "okr", "okrs", "roi", "dau", "mau", "gflops", "tflops",
}
# if a list item has one of these in it, it's a school / company / job title / award, not a tool
# ("Texas State University", "NLP Lab", "Research Assistant", "ACL Student Workshop")
ITEM_KILLERS = {
    "university", "college", "school", "institute", "academy", "lab", "labs", "laboratory", "inc", "inc.",
    "corp", "corp.", "co", "co.", "llc", "ltd", "company", "intern", "internship", "engineer", "developer",
    "assistant", "scientist", "analyst", "manager", "researcher", "workshop", "conference", "symposium",
    "club", "society", "chapter", "department", "president", "award", "scholarship", "honors", "list",
    "team", "gpa",
}
# with the real model: entity types that are never a skill. NOT PERSON / GPE / ORG on purpose:
# the small model calls half of all tool names a person or a place ("Ray", "Prisma", "Zustand")
NOT_SKILL_ENTS = {"DATE", "TIME", "MONEY", "PERCENT", "CARDINAL", "ORDINAL", "QUANTITY"}
JOINERS = {".", "-", "+", "#"}  # glued punctuation inside a name: Socket.IO, Ray-Tune, F#
# lowercase words that show up as list items / after cues in postings and resumes all the time.
# a lowercase tool name has to get past these (plus spaCy's stop words) to count
LOWER_WORDS = {
    # verbs
    "build", "design", "ship", "deploy", "run", "maintain", "test", "write", "read", "debug", "monitor",
    "scale", "tune", "profile", "own", "lead", "mentor", "review", "fix", "launch", "migrate", "train",
    "serve", "evaluate", "analyze", "model", "measure", "operate", "support", "improve", "optimize",
    "automate", "document", "plan", "manage", "create", "develop", "implement", "code", "deliver",
    "collaborate", "partner", "communicate", "learn", "grow", "help", "use", "work", "track", "query",
    # nouns that come up in lists
    "data", "code", "cloud", "web", "mobile", "backend", "frontend", "infra", "infrastructure", "api",
    "apis", "sql", "ui", "ux", "state", "cache", "caching", "storage", "compute", "memory", "latency",
    "throughput", "reliability", "uptime", "security", "privacy", "quality", "performance", "scale",
    "metrics", "logs", "logging", "traces", "tracing", "alerts", "alerting", "dashboards", "tests",
    "testing", "docs", "tools", "tooling", "systems", "services", "pipelines", "tables", "schemas",
    "queries", "models", "features", "products", "users", "customers", "teams", "people", "design",
    "hardware", "software", "firmware", "network", "networks", "servers", "clusters", "nodes", "jobs",
    "batch", "streaming", "realtime", "search", "ranking", "recommendations", "payments", "checkout",
    "auth", "math", "stats", "algebra", "calculus", "theory", "research", "papers", "kernels",
    "threads", "locks", "async", "sync", "bugs", "issues", "tickets", "incidents", "oncall", "ops",
    "devops", "mlops", "etc", "others", "more", "similar", "related", "equivalent", "basics", "stuff",
    "things", "ideas", "fundamentals", "concepts", "patterns", "practices", "hooks", "components",
    "routing", "forms", "animations", "layouts", "pages", "apps", "games", "scripts", "scripting",
    "terminal", "shell", "command", "line", "files", "images", "video", "audio", "text", "documents",
    "english", "spanish", "french", "chinese", "hindi", "arabic", "german", "japanese", "korean",
    "hours", "days", "weeks", "months", "time", "team", "company", "startup", "remote", "office",
    "deep", "fast", "low", "high", "big", "small", "large", "new", "modern", "clean", "simple", "good",
    "context", "content", "props", "events", "fintech", "edtech", "biotech", "adtech", "retail", "gaming",
    "finance", "banking", "health", "teamwork", "grit", "empathy", "curiosity", "ambiguity", "coffee",
}
# English word endings a short lowercase tool name almost never has
ENGLISH_ENDINGS = ("ing", "ed", "tion", "sion", "ment", "ness", "ity", "ance", "ence", "able", "ible",
                   "ful", "less", "ous", "ive", "ics", "ly", "ers", "s", "work", "ware", "ship", "tech",
                   "care", "ism", "ist", "ery", "ory", "ure", "age")


# ---------- part 1: the EntityRuler ----------

def _token_patterns(nlp, term: str) -> list[list[dict]]:
    """Turn one skill term into spaCy token patterns.
    Tokenize it with the same tokenizer as the text, then match each token on its
    lowercase form (or exact casing for the CASE_SENSITIVE ones, same as skills.py)."""
    cased = is_case_sensitive(term)
    words = [t.text for t in nlp.make_doc(cased or term)]
    key = "ORTH" if cased else "LOWER"
    pattern = [{key: w if cased else w.lower()} for w in words]
    out = [pattern]
    if len(words) > 1 and "-" not in words:
        # skills.py lets "ci cd" match "ci-cd" too, so add a hyphenated version
        hyphenated = []
        for i, tok in enumerate(pattern):
            if i:
                hyphenated.append({"ORTH": "-"})
            hyphenated.append(tok)
        out.append(hyphenated)
    return out


def _add_ruler(nlp):
    # before="ner" so the statistical NER (if there is one) keeps our SKILL spans
    cfg = {"overwrite_ents": True} if "ner" not in nlp.pipe_names else {}
    where = {"before": "ner"} if "ner" in nlp.pipe_names else {}
    ruler = nlp.add_pipe("entity_ruler", config=cfg, **where)
    patterns = []
    for canon, (category, aliases) in all_skills().items():
        for term in {canon, *aliases}:
            for p in _token_patterns(nlp, term):
                patterns.append({"label": LABEL, "pattern": p, "id": canon})
    ruler.add_patterns(patterns)
    return nlp


@lru_cache(maxsize=4)
def _load_nlp(model_name: str | None, key: tuple = ()):
    # key = skills_db.taxonomy_key(), so adding your own skill builds a fresh ruler with it in
    import spacy  # lazy: only pay for the import the first time NER is actually used

    nlp = None
    if model_name:
        try:
            # only need the tagger / parser / ner for noun chunks, skip the slow-ish lemmatizer
            nlp = spacy.load(model_name, exclude=["lemmatizer"])
        except (OSError, ImportError):
            nlp = None  # model not installed -> rule-based only, that's fine
    if nlp is None:
        nlp = spacy.blank("en")
    return _add_ruler(nlp)


def get_nlp():
    return _load_nlp(MODEL_NAME, taxonomy_key())


def engine_name(nlp=None) -> str:
    nlp = nlp or get_nlp()
    model = nlp.meta.get("name", "")
    if "parser" in nlp.pipe_names:
        return f"spacy ({nlp.meta.get('lang', 'en')}_{model} noun chunks + EntityRuler)"
    return "spacy (EntityRuler + rule-based noun phrases)"


def parse(text: str, nlp=None):
    return (nlp or get_nlp())(text)


def _skill_hits(doc) -> dict[str, SkillHit]:
    hits: dict[str, SkillHit] = {}
    skills = all_skills()
    for ent in doc.ents:
        if ent.label_ != LABEL:
            continue  # with the real model there are ORG / PERSON / ... entities too, skip those
        canon = ent.ent_id_
        hit = hits.setdefault(canon, SkillHit(canon, skills[canon][0]))
        hit.count += 1
        hit.variants[ent.text] += 1
    return hits


def extract_skills(text: str, nlp=None) -> dict[str, SkillHit]:
    """Same output as skills.extract_skills(), but from spaCy's SKILL entities."""
    return _skill_hits(parse(text, nlp))


# ---------- part 2: discovering skills we don't know ----------

def _clauses(doc):
    """Split the doc into clauses: lines, sentences, and "Label: a, b, c" parts.
    Yields (tokens, after_colon) - after_colon = this clause came right after a "Tools:" style label."""
    cur, after_colon = [], False
    for tok in doc:
        end = tok.is_space and "\n" in tok.text
        # a "." glued to the next word (Socket.IO, Node.js) isn't the end of a sentence
        if tok.text in CLAUSE_ENDS and (tok.whitespace_ or tok.i == len(doc) - 1 or doc[tok.i + 1].is_space):
            end = True
        if end:
            if cur:
                yield cur, after_colon
            cur, after_colon = [], tok.text == ":"
        elif not tok.is_space:
            cur.append(tok)
    if cur:
        yield cur, after_colon


def _is_sep(tok) -> bool:
    if tok.lower_ in SEPARATORS:
        return True
    # " - " / " — " is a separator, "Ray-Tune" isn't
    if tok.text not in DASHES or not tok.whitespace_:
        return False
    return tok.i == 0 or tok.doc[tok.i - 1].is_space or tok.doc[tok.i - 1].whitespace_ != ""


def _items(clause):
    """Split a clause into list items at commas / slashes / "and" / parens."""
    items, cur = [], []
    for tok in clause:
        if _is_sep(tok):
            if cur:
                items.append(cur)
            cur = []
        else:
            cur.append(tok)
    if cur:
        items.append(cur)
    return items


def _cue_starts(clause) -> set[int]:
    """Token indexes right after a cue phrase ("experience with" -> the next token)."""
    lows = [t.lower_ for t in clause]
    starts = set()
    for cue in CUES:
        n = len(cue)
        for i in range(len(lows) - n + 1):
            if tuple(lows[i:i + n]) == cue and i + n < len(clause):
                starts.add(clause[i + n].i)
    return starts


def _strong_shape(text: str) -> bool:
    # ClickHouse, vLLM, eBPF, tRPC (lower then upper), Socket.IO (dot inside a word)
    if re.search(r"[a-z][A-Z]", text) and not re.match(r"(Mc|Mac)[A-Z]", text):
        return True
    # YOLOv8, Llama3, EC2: a name with a version number stuck on the end
    if re.fullmatch(r"[A-Za-z]{2,}v?\d+(\.\d+)?", text) and re.search(r"[A-Z]", text):
        return True
    return bool(re.search(r"[A-Za-z]\.[A-Za-z]{2,}", text)) and not text.lower().endswith((".com", ".org"))


def _name_like(tok) -> bool:
    # a word that could be part of a tool's name: has a capital letter or a digit, isn't junk
    t = tok.text
    if tok.is_punct or tok.like_url or tok.like_email or tok.is_space:
        return False
    if not re.search(r"[A-Z0-9]", t) or not re.search(r"[A-Za-z]", t):
        return False  # all lowercase ("pipelines") or no letters at all ("2026")
    if re.fullmatch(r"\d+(\.\d+)?[kKmMxX%+]?s?", t) or re.fullmatch(r"(19|20)\d\d", t):
        return False  # "2k", "10x", years
    return t.lower() not in GENERIC


def _name_runs(item, parsed: bool):
    """Pull the name-ish part(s) out of one list item, e.g. "Temporal workflows" -> "Temporal".
    Known skills (SKILL entities) break a run, so we never re-discover something we know."""
    if any(tok.lower_ in ITEM_KILLERS for tok in item):
        return []
    runs, cur = [], []
    for k, tok in enumerate(item):
        nxt = item[k + 1] if k + 1 < len(item) else None
        glued = (tok.text in JOINERS and cur and not cur[-1].whitespace_
                 and (nxt is None or not tok.whitespace_ or tok.text in "+#"))
        if tok.ent_type_ != LABEL and (glued or _name_like(tok)):
            cur.append(tok)
            continue
        if cur:
            runs.append(cur)
        cur = []
    if cur:
        runs.append(cur)
    out = []
    for run in runs:
        while run and run[-1].text in JOINERS - {"+", "#"}:
            run = run[:-1]  # trailing "." from "Co." etc
        if not run or len(run) > 3:
            continue  # 4+ capitalized words in a row is a title or a name, not a tool
        if parsed and any(t.ent_type_ in NOT_SKILL_ENTS for t in run):
            continue  # "Q3", "2,000"... the model is good at numbers + dates at least
        out.append(run)
    return out


def _lower_tool_like(word: str) -> bool:
    """Is this plain lowercase word probably a tool (gdb, perf, jq, k6) and not English (build, tests)?"""
    if not re.fullmatch(r"[a-z][a-z0-9]{1,11}", word):
        return False  # one short lowercase word only (no "clang-tidy": "end-to-end" looks the same)
    if word in LOWER_WORDS or word in GENERIC:
        return False
    if re.search(r"\d", word) or not re.search(r"[aeiouy]", word):
        return True  # k6, h5py / gdb, npm, jq, pnpm: English words have vowels and no digits
    # perf, awk, curl, wandb, eslint, tmux... short + no English ending. Only ever checked for
    # list items / words right after a cue, so random words in a sentence never get here
    return len(word) <= 8 and not word.endswith(ENGLISH_ENDINGS)


def _glued_words(item):
    """Split an item into words: runs of tokens with no space between them ("k8s", "Socket.IO")."""
    words, cur = [], []
    for tok in item:
        cur.append(tok)
        if tok.whitespace_:
            words.append(cur)
            cur = []
    if cur:
        words.append(cur)
    return words


def _lower_runs(item, is_list: bool, cue_starts: set[int]):
    """Lowercase tool names in one list item. A word counts if it's the whole item (in a list / after
    a cue: "gdb, valgrind, and Linux") or it comes right after a cue and ends the item ("tools like gdb")."""
    words = _glued_words(item)
    out = []
    for k, word in enumerate(words):
        if len(word) != 1 or word[0].ent_type_ == LABEL:
            continue  # known skills are handled by the ruler, and "a.b" style stuff by _name_runs
        tok = word[0]
        whole_item = len(words) == 1 and (is_list or any(tok.i >= s for s in cue_starts))
        right_after_cue = tok.i in cue_starts and k == len(words) - 1
        # is_stop = spaCy's English stop words ("own", "whatever", "several"...)
        if (whole_item or right_after_cue) and not tok.is_stop and _lower_tool_like(tok.text):
            out.append(word)
    return out


def _span_text(run) -> str:
    doc = run[0].doc
    return doc.text[run[0].idx: run[-1].idx + len(run[-1].text)]


def _noun_chunk_tokens(doc) -> set[int]:
    # token indexes inside a noun chunk (only when the real model parsed the doc)
    return {t.i for chunk in doc.noun_chunks for t in chunk}


def _count(term: str, text: str) -> int:
    # short names ("Ray", "ONNX") must match the casing, longer ones don't have to
    flags = re.IGNORECASE if len(term) > 3 and not term.isupper() else 0
    body = re.escape(term).replace(r"\ ", r"[\s\-]+")
    return len(re.findall(r"(?<![A-Za-z0-9+#.])" + body + r"(?![A-Za-z0-9+#]|\.[A-Za-z0-9])", text, flags))


def discover(text: str, nlp=None, doc=None, limit: int = MAX_DISCOVERED) -> list[dict]:
    """Find skill-looking terms that aren't in the taxonomy.
    Returns [{term, mentions, evidence: [list / cue / shape / noun_phrase], context}], best first.
    Pass doc= to reuse an already-parsed doc (the tests use that to fake a parsed doc)."""
    doc = doc if doc is not None else parse(text, nlp)
    text = doc.text
    parsed = doc.has_annotation("DEP")
    chunk_toks = _noun_chunk_tokens(doc) if parsed else set()

    evidence: dict[str, set[str]] = defaultdict(set)
    surface: dict[str, Counter] = defaultdict(Counter)
    context: dict[str, str] = {}

    for clause, after_colon in _clauses(doc):
        line = doc.text[clause[0].idx: clause[-1].idx + len(clause[-1].text)]
        if any(t.like_email or t.like_url for t in clause) or "@" in line:
            continue  # contact line
        items = _items(clause)
        has_known = any(t.ent_type_ == LABEL for t in clause)
        is_list = has_known and len(items) >= 2 and any(t.lower_ in LIST_SEPARATORS for t in clause)
        cue_starts = _cue_starts(clause)
        # first real word of the clause (skip the "-" / "•" bullet marker)
        first_tok = next((t.i for t in clause if not _is_sep(t) and not t.is_punct), clause[0].i)

        for item in items:
            for run in _name_runs(item, parsed) + _lower_runs(item, is_list, cue_starts):
                # a cue covers everything after it in the clause: "experience with X, Y, or Z"
                after_cue = any(run[0].i >= s for s in cue_starts)
                term = _span_text(run)
                if len(term) < 2:
                    continue
                reasons = set()
                if is_list:
                    reasons.add("list")
                if after_cue:
                    reasons.add("cue")
                if _strong_shape(term):
                    reasons.add("shape")
                if parsed and any(t.i in chunk_toks for t in run):
                    reasons.add("noun_phrase")  # the parser agrees it's (part of) a noun phrase
                if (len(run) == 1 and run[0].i == first_tok and not after_colon
                        and re.fullmatch(r"[A-Z][a-z]+", term) and "shape" not in reasons):
                    # "- Design, build, and own..." / "- Partner with analysts...": a plain capitalized
                    # word starting a bullet is way more likely an English verb than a tool name
                    # (the small spaCy model tags these wrong a lot too, so this runs either way)
                    continue
                if not reasons & {"list", "cue", "shape"}:
                    continue  # nothing points at this being a skill
                key = term.lower()
                evidence[key] |= reasons
                surface[key][term] += 1
                context.setdefault(key, line.strip()[:120])

    out = []
    for key, reasons in evidence.items():
        term = surface[key].most_common(1)[0][0]
        out.append({
            "term": term,
            "mentions": max(_count(term, text), 1),
            "evidence": sorted(reasons),
            "context": context[key],
        })
    # more independent clues + more mentions = more likely a real skill
    out.sort(key=lambda d: (-len(set(d["evidence"]) - {"noun_phrase"}), -d["mentions"], d["term"].lower()))
    return out[:limit]


def discovery_report(resume_text: str, job_text: str, nlp=None) -> dict:
    """Unknown skills in the posting (+ whether the resume has them) and unknown skills on the resume.
    Never takes the main report down: if spaCy is missing you get an error string instead."""
    try:
        nlp = nlp or get_nlp()
        job = discover(job_text, nlp)
        resume = discover(resume_text, nlp)
    except Exception as e:  # spaCy not installed, broken model...
        return {"engine": None, "job": [], "resume": [], "missing": [],
                "error": f"skill discovery unavailable ({type(e).__name__}: {e})"}
    job_rows = []
    for d in job:
        n = _count(d["term"], resume_text)
        job_rows.append({**d, "resume_mentions": n, "on_resume": n > 0})
    job_keys = {d["term"].lower() for d in job}
    return {
        "engine": engine_name(nlp),
        "job": job_rows,
        # unknown skills that only your resume has (the posting's list already shows the shared ones)
        "resume": [d for d in resume if d["term"].lower() not in job_keys],
        "missing": [r["term"] for r in job_rows if not r["on_resume"]],
        "error": None,
    }


def skills_extract(text: str, nlp=None) -> dict:
    """Everything spaCy sees in one piece of text: known skills (SKILL entities) + discovered ones.
    What POST /skills/extract and `cli --skills` return."""
    nlp = nlp or get_nlp()
    doc = parse(text, nlp)
    hits = _skill_hits(doc)
    skills = [
        {"skill": h.name, "category": h.category, "count": h.count,
         "variants": [v for v, _ in h.variants.most_common()]}
        for h in sorted(hits.values(), key=lambda h: (-h.count, h.name))
    ]
    # reuse the same doc so we only run the pipeline once
    return {"engine": engine_name(nlp), "skills": skills, "discovered": discover(text, nlp, doc=doc)}
