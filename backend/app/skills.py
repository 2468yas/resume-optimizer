"""Find skills in text using the taxonomy in skills_db.py.

Basically a rule-based NER: every canonical skill + its aliases becomes a regex,
we scan the text and record which skill was found, how many times, and which
exact wording was used (so we can say "they wrote X, you wrote Y").
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from .skills_db import CASE_SENSITIVE, SKILLS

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
    cased = next((t for t in (term, term.capitalize(), term.upper()) if t in CASE_SENSITIVE), None)
    flags = 0 if cased else re.IGNORECASE
    if cased:
        body = re.escape(cased)
    return re.compile(_LEFT + body + _RIGHT, flags)


@lru_cache(maxsize=1)
def _compiled() -> list[tuple[str, str, re.Pattern]]:
    out = []
    for canon, (category, aliases) in SKILLS.items():
        terms = {canon, *aliases}
        # longest first so "React Native" gets eaten before "React" sees it
        for term in sorted(terms, key=len, reverse=True):
            out.append((canon, category, _term_pattern(term)))
    out.sort(key=lambda x: len(x[2].pattern), reverse=True)
    return out


def extract_skills(text: str) -> dict[str, SkillHit]:
    """Return {canonical_skill: SkillHit} for everything found in text."""
    hits: dict[str, SkillHit] = {}
    taken = [False] * len(text)  # chars already claimed by a longer match

    for canon, category, pattern in _compiled():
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
