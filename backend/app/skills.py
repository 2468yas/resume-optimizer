"""Find skills in text using the taxonomy in skills_db.py (+ the skills you added yourself).

extract_skills() is what everything else calls. It runs spaCy's EntityRuler (ner.py), which
turns every skill + alias into a token pattern and tags SKILL entities. If spaCy isn't
installed it falls back to extract_skills_regex(), the original version: every skill + alias
becomes a regex, we scan the text and record which skill was found, how many times, and which
exact wording was used (so we can say "they wrote X, you wrote Y"). Both give the same answer
on every sample file (test_ner.py checks that), the spaCy one just gives us real token spans.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from .skills_db import all_skills, is_case_sensitive, taxonomy_key

# a skill can't be glued to letters/digits on either side ("Java" shouldn't hit "JavaScript")
_LEFT = r"(?<![A-Za-z0-9+#.])"
_RIGHT = r"(?![A-Za-z0-9+#&]|\.[A-Za-z0-9])"  # allow a period at end of sentence tho


@dataclass
class SkillHit:
    name: str
    category: str
    count: int = 0
    variants: Counter = field(default_factory=Counter)  # exact wording -> how many times

    @property
    def top_variant(self) -> str:
        return self.variants.most_common(1)[0][0] if self.variants else self.name


def _term_pattern(term: str) -> re.Pattern:
    body = re.escape(term).replace(r"\ ", r"[\s\-]+")  # "ci cd" matches "ci-cd" or "ci  cd"
    # "go" -> "Go", "hip" -> "HIP": find the exact casing we're supposed to require, if any
    cased = is_case_sensitive(term)
    flags = 0 if cased else re.IGNORECASE
    if cased:
        body = re.escape(cased)
    return re.compile(_LEFT + body + _RIGHT, flags)


@lru_cache(maxsize=4)
def _compiled(key: tuple = ()) -> list[tuple[str, str, re.Pattern]]:
    # key = skills_db.taxonomy_key(): adding your own skill changes it, so the patterns get rebuilt
    out = []
    for canon, (category, aliases) in all_skills().items():
        terms = {canon, *aliases}
        # longest first so "React Native" gets eaten before "React" sees it
        for term in sorted(terms, key=len, reverse=True):
            out.append((canon, category, _term_pattern(term)))
    out.sort(key=lambda x: len(x[2].pattern), reverse=True)
    return out


def extract_skills(text: str) -> dict[str, SkillHit]:
    """Return {canonical_skill: SkillHit} for everything found in text.
    spaCy's EntityRuler when it's available, the regex version below when it isn't."""
    try:
        from . import ner  # lazy: ner imports this module too

        return ner.extract_skills(text)
    except ImportError:
        return extract_skills_regex(text)


def skill_engine() -> str:
    """Which extractor extract_skills() is using right now: "spacy" or "regex"."""
    try:
        from . import ner

        ner.get_nlp()
        return "spacy"
    except ImportError:
        return "regex"


def extract_skills_regex(text: str) -> dict[str, SkillHit]:
    """The no-spaCy fallback: one regex per skill / alias, longest first."""
    hits: dict[str, SkillHit] = {}
    taken = [False] * len(text)  # chars already claimed by a longer match

    for canon, category, pattern in _compiled(taxonomy_key()):
        for m in pattern.finditer(text):
            if any(taken[m.start():m.end()]):
                continue  # overlaps a longer skill we already counted
            for i in range(m.start(), m.end()):
                taken[i] = True
            hit = hits.setdefault(canon, SkillHit(canon, category))
            hit.count += 1
            hit.variants[m.group(0)] += 1
    return hits


def skills_by_category(hits: dict[str, SkillHit]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for hit in sorted(hits.values(), key=lambda h: (-h.count, h.name)):
        grouped.setdefault(hit.category, []).append(hit.name)
    return grouped
