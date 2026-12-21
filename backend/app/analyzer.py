"""The main gap analysis: resume vs job posting.

Puts together the skill extractor (taxonomy + synonyms) and the TF-IDF
keyword extractor, and spits out one report dict that the CLI / API / UI use.
"""

from __future__ import annotations

from .keywords import term_counts, tokenize, top_keywords
from .sections import section_report, split_sections
from .skills import extract_skills

SKILL_WEIGHT = 0.6  # skills matter more than random keywords for ATS-style filters
KEYWORD_WEIGHT = 0.4


def _skill_terms() -> set[str]:
    # every normalized word that's part of a known skill, so keywords don't double count them
    from .skills_db import SKILLS

    words = set()
    for canon, (_, aliases) in SKILLS.items():
        for term in (canon, *aliases):
            words.update(tokenize(term))
            words.add(" ".join(tokenize(term)))
    return words


def analyze(resume_text: str, job_text: str, top_k: int = 25) -> dict:
    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_text)

    # ---------- skills ----------
    matched, missing = [], []
    for name, jhit in sorted(job_skills.items(), key=lambda kv: -kv[1].count):
        row = {"skill": name, "category": jhit.category, "job_mentions": jhit.count}
        rhit = resume_skills.get(name)
        if rhit:
            row["resume_mentions"] = rhit.count
            # synonym match = same skill, different wording -> worth copying their wording
            job_word, resume_word = jhit.top_variant, rhit.top_variant
            row["synonym"] = job_word.lower() != resume_word.lower()
            if row["synonym"]:
                row["tip"] = (
                    f'posting says "{job_word}", you wrote "{resume_word}" - consider using their wording'
                )
            matched.append(row)
        else:
            missing.append(row)

    total_skill_weight = sum(h.count for h in job_skills.values())
    skill_cov = (
        sum(r["job_mentions"] for r in matched) / total_skill_weight if total_skill_weight else None
    )

    # ---------- keywords (non-skill stuff the posting repeats) ----------
    skill_words = _skill_terms()
    resume_terms = term_counts(resume_text)
    kw_matched, kw_missing = [], []
    for term, weight in top_keywords(job_text, k=top_k + 15):
        if term in skill_words:
            continue  # already handled in the skills part
        row = {"keyword": term, "importance": weight, "resume_mentions": resume_terms.get(term, 0)}
        (kw_matched if row["resume_mentions"] else kw_missing).append(row)
        if len(kw_matched) + len(kw_missing) == top_k:
            break

    total_kw_weight = sum(r["importance"] for r in kw_matched + kw_missing)
    kw_cov = sum(r["importance"] for r in kw_matched) / total_kw_weight if total_kw_weight else None

    # ---------- overall ----------
    if skill_cov is not None and kw_cov is not None:
        overall = SKILL_WEIGHT * skill_cov + KEYWORD_WEIGHT * kw_cov
    else:
        overall = skill_cov if skill_cov is not None else (kw_cov or 0.0)

    sections = split_sections(resume_text)
    extra = sorted(set(resume_skills) - set(job_skills))

    return {
        "scores": {
            "overall": round(overall * 100),
            "skills_coverage": None if skill_cov is None else round(skill_cov * 100),
            "keyword_coverage": None if kw_cov is None else round(kw_cov * 100),
        },
        "skills": {"matched": matched, "missing": missing, "extra_on_resume": extra},
        "keywords": {"matched": kw_matched, "missing": kw_missing},
        "sections": section_report(sections),
        "suggestions": _suggestions(missing, kw_missing, matched, section_report(sections)),
    }


def _suggestions(missing_skills, missing_kw, matched_skills, sections) -> list[str]:
    tips = []
    for row in missing_skills[:5]:
        tips.append(
            f'Add "{row["skill"]}" if you actually have it (posting mentions it {row["job_mentions"]}x)'
        )
    for row in [m for m in matched_skills if m.get("synonym")][:3]:
        tips.append(row["tip"])
    if missing_kw:
        words = ", ".join(r["keyword"] for r in missing_kw[:5])
        tips.append(f"Posting keeps saying: {words} - work these into bullets where they're true")
    for sec in sections["missing_expected"]:
        tips.append(f'No "{sec}" section found - ATS parsers look for that header')
    return tips
