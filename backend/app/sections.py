"""Split resume text into sections (education, experience, projects...).

Pretty simple idea: a short line that matches a known header name starts a
new section. Works on most normal resumes.
"""

from __future__ import annotations

import re

# canonical section -> header names people actually use
SECTION_HEADERS = {
    "summary": ["summary", "professional summary", "profile", "objective", "about me"],
    "education": ["education", "academic background", "education and training"],
    "experience": [
        "experience", "work experience", "professional experience", "employment",
        "employment history", "work history", "relevant experience", "internships",
    ],
    "projects": [
        "projects", "personal projects", "academic projects", "technical projects", "selected projects",
    ],
    "skills": [
        "skills", "technical skills", "core skills", "technologies", "tech stack",
        "skills and technologies", "technical proficiencies",
    ],
    "leadership": [
        "leadership", "leadership and professional development", "activities",
        "extracurricular activities", "involvement", "volunteer", "volunteering",
    ],
    "certifications": ["certifications", "certificates", "licenses and certifications"],
    "awards": ["awards", "honors", "honors and awards", "achievements"],
    "publications": ["publications", "research"],
}

# the ones a recruiter / ATS basically expects to see
EXPECTED = ["education", "experience", "skills", "projects"]

_LOOKUP = {name: canon for canon, names in SECTION_HEADERS.items() for name in names}


def _normalize_header(line: str) -> str:
    line = line.strip().lower().replace("&", "and")
    line = re.sub(r"[^a-z ]", "", line)  # drop colons, bullets, numbers
    return re.sub(r"\s+", " ", line).strip()


def header_of(line: str) -> str | None:
    """Return the canonical section name if this line looks like a header."""
    if len(line.split()) > 6:  # headers are short, real sentences aren't headers
        return None
    return _LOOKUP.get(_normalize_header(line))


def split_sections(text: str) -> dict[str, str]:
    """Return {section_name: text}. Stuff before the first header goes in 'header'
    (that's usually name + contact info)."""
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for line in text.splitlines():
        canon = header_of(line)
        if canon:
            current = canon
            sections.setdefault(current, [])
            continue
        sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}


def section_report(sections: dict[str, str]) -> dict:
    found = [s for s in sections if s != "header"]
    missing = [s for s in EXPECTED if s not in sections]
    return {"found": found, "missing_expected": missing}
