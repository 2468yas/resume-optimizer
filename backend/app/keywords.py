"""TF-IDF keyword extraction + "is this keyword on my resume?" checks.

Skills (skills.py) only catch things in our taxonomy. This catches everything
else the job keeps repeating ("low latency", "payments", "observability"...).

How the weighting works: each sentence of the job posting is a mini document.
A term's importance = sum of its TF-IDF across sentences, so words the posting
keeps coming back to float up, and words in literally every line sink.
"""

from __future__ import annotations

import re
from collections import Counter

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# job-posting filler that shows up everywhere and means nothing
JOB_FILLER = {
    "experience", "experiences", "ability", "abilities", "able", "work", "working", "team", "teams",
    "strong", "excellent", "good", "great", "year", "years", "including", "include", "includes",
    "skill", "skills", "knowledge", "understanding", "role", "candidate", "candidates", "job",
    "position", "company", "opportunity", "opportunities", "preferred", "required", "requirement",
    "requirements", "qualification", "qualifications", "plus", "bonus", "nice", "responsibility",
    "responsibilities", "will", "help", "new", "use", "using", "related", "relevant", "equivalent",
    "degree", "pursuing", "currently", "minimum", "basic", "familiarity", "familiar", "proficiency",
    "proficient", "demonstrated", "proven", "etc", "eg", "ie", "well", "across", "within", "like",
    "looking", "join", "us", "our", "we", "you", "your", "intern", "internship", "summer", "apply",
    "benefit", "benefits", "salary", "pay", "hour", "hourly", "range", "location", "based", "day",
    "days", "people", "make", "build", "building", "want", "need", "high", "best", "level", "part",
    "time", "full", "fulltime", "parttime", "one", "two", "three", "every", "also", "e",
    "write", "writing", "written", "engineer", "engineering", "software", "field", "bs", "ba", "ms",
    "phd", "major", "student", "students", "graduate", "graduation", "take", "taking", "get", "way",
}
STOP = ENGLISH_STOP_WORDS | JOB_FILLER

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#./\-]*[a-z0-9+#]|[a-z0-9]")


# words that end in s but aren't plurals (stemming these would wreck them)
NOT_PLURAL = {
    "redis", "kubernetes", "aws", "postgres", "pandas", "jenkins", "analytics", "statistics",
    "graphics", "physics", "logistics", "dynamics", "economics", "series", "news", "ios", "macos",
    "os", "sales", "devops", "mlops", "always", "various", "previous", "cross",
}


def normalize(token: str) -> str:
    # super light stemming: "apis"->"api", "services"->"service", leave "access" alone
    token = token.strip(".-/")
    if token in NOT_PLURAL or len(token) <= 3:
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith(("ss", "us", "sis")):
        return token[:-1]
    return token


_CONTRACTION = re.compile(r"['\u2019](ll|re|ve|s|d|m|t)\b")


def tokenize(text: str) -> list[str]:
    text = _CONTRACTION.sub("", text.lower())  # "you'll" -> "you", not "you" + "ll"
    toks = [normalize(t) for t in _TOKEN.findall(text)]
    return [t for t in toks if t and t not in STOP and not t.isdigit() and len(t) > 1]


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+|•", text)
    return [p.strip() for p in parts if len(p.strip().split()) >= 2]


def top_keywords(job_text: str, k: int = 30) -> list[tuple[str, float]]:
    """Most important single words + 2-word phrases in a job posting."""
    docs = _sentences(job_text) or [job_text]
    vec = TfidfVectorizer(
        tokenizer=tokenize, lowercase=False, token_pattern=None,
        ngram_range=(1, 2), sublinear_tf=True,
    )
    try:
        matrix = vec.fit_transform(docs)
    except ValueError:  # posting was empty / all stopwords
        return []
    weights = matrix.sum(axis=0).A1
    terms = vec.get_feature_names_out()
    ranked = sorted(zip(terms, weights), key=lambda x: -x[1])

    # a 2-word phrase only earns a spot if it actually repeats (otherwise it's noise)
    phrase_counts = Counter(_ngrams(tokenize(job_text), 2))
    picked = []
    for term, w in ranked:
        if " " in term and phrase_counts[term] < 2:
            continue
        picked.append((term, round(float(w), 3)))
        if len(picked) == k * 2:
            break

    # if "low latency" made the list, plain "low" / "latency" with about the same weight is just a dupe
    weights_by_term = dict(picked)
    phrases = [t for t in weights_by_term if " " in t]
    deduped = [
        (t, w) for t, w in picked
        if " " in t or not any(t in p.split() and weights_by_term[p] >= 0.8 * w for p in phrases)
    ]
    return deduped[:k]


def _ngrams(tokens: list[str], n: int) -> list[str]:
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def term_counts(text: str) -> Counter:
    toks = tokenize(text)
    return Counter(toks) + Counter(_ngrams(toks, 2))
