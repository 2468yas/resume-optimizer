"""The main gap analysis: resume vs job posting.

Puts together the skill extractor (spaCy EntityRuler over the taxonomy + synonyms + any
skills you added yourself, regex fallback without spaCy) and the TF-IDF
keyword extractor, and spits out one report dict that the CLI / API / UI use.
With semantic=True it also runs the embedding matcher (matcher.py) and blends
that into the overall score. It also figures out what kind of role the posting
is (roles.py) and lists skills that role usually expects, grades how well
each resume bullet is written (bullets.py rules + the PyTorch classifier in
classifier.py, blended into one score per bullet) and suggests a rewrite for the
weak ones (rewrite.py), checks the format for stuff that
trips up ATS parsers (ats.py), builds the Plotly chart data (charts.py), and
uses spaCy (ner.py) to spot tools the posting asks for that our skill list doesn't know yet.
"""

from __future__ import annotations

from . import matcher
from .ats import ats_report
from .bullets import bullet_report
from .charts import chart_report
from .classifier import add_classifier
from .keywords import term_counts, tokenize, top_keywords
from .ner import discovery_report
from .rewrite import add_rewrites
from .roles import role_report
from .sections import section_report, split_sections
from .skills import extract_skills, skill_engine

SKILL_WEIGHT = 0.6  # skills matter more than random keywords for ATS-style filters
KEYWORD_WEIGHT = 0.4
# when semantic scoring is on: overall = 70% keyword-based score + 30% semantic score.
# keywords still win because that's what an ATS filter actually looks at,
# semantic is there to reward bullets that say the right thing in different words
SEMANTIC_WEIGHT = 0.3
MAX_WEAK_SPOT_TIPS = 3
MAX_BULLET_TIPS = 2  # the full list is in report["bullets"]["tips"]
MAX_ATS_TIPS = 3  # same idea, full list in report["ats"]["tips"]
MAX_DISCOVERED_TIP = 4  # how many unknown tools to name in the one "posting also mentions" tip


def _skill_terms() -> set[str]:
    # every normalized word that's part of a known skill, so keywords don't double count them
    from .skills_db import all_skills

    words = set()
    for canon, (_, aliases) in all_skills().items():
        for term in (canon, *aliases):
            words.update(tokenize(term))
            words.add(" ".join(tokenize(term)))
    return words


def _semantic(resume_text: str, job_text: str, model=None) -> dict:
    """Run the embedding matcher, but never let it take the whole report down.
    If sentence-transformers isn't installed or the model can't download (offline),
    you still get the normal keyword report plus an error saying why."""
    try:
        res = matcher.match(resume_text, job_text, model=model)
    except Exception as e:
        return {"score": None, "covered": 0, "total": 0, "matches": [], "weak_spots": [],
                "error": f"semantic model unavailable ({type(e).__name__}: {e})"}
    return {
        "score": res["percent"],
        "covered": res["covered"],
        "total": res["total"],
        "matches": res["matches"],
        "weak_spots": res["weak_spots"],
        "error": None,
    }


def analyze(
    resume_text: str, job_text: str, top_k: int = 25, semantic: bool = False, model=None,
    role: str = "auto", layout: dict | None = None, classify: bool = True,
) -> dict:
    """layout = what ats.inspect_file() found in the resume file (columns, tables, pages...).
    None when the resume was pasted as text, then the file-only ATS checks get skipped.
    classify=False skips the PyTorch bullet classifier (bullet scores are rules-only then)."""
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
        keyword_overall = SKILL_WEIGHT * skill_cov + KEYWORD_WEIGHT * kw_cov
    else:
        keyword_overall = skill_cov if skill_cov is not None else (kw_cov or 0.0)

    # ---------- semantic (optional, slow the first time because the model loads) ----------
    sem = _semantic(resume_text, job_text, model=model) if semantic else None
    if sem and sem["score"] is not None:
        overall = (1 - SEMANTIC_WEIGHT) * keyword_overall + SEMANTIC_WEIGHT * sem["score"] / 100
    else:
        overall = keyword_overall  # semantic off or it failed -> same score as before

    sections = split_sections(resume_text)
    extra = sorted(set(resume_skills) - set(job_skills))
    # role preset: auto-detected from the posting unless the caller picked one. doesn't touch the score
    role_info = role_report(job_text, resume_text, role=role)
    # bullet writing quality. the role only picks which metric ideas to suggest. doesn't touch the score
    bullets = bullet_report(resume_text, role=role_info["id"])
    if classify:
        # second opinion from the PyTorch net: strong / weak badge per bullet, blended into its score.
        # first call trains (or loads) the model, ~1 s. never breaks the report if torch is missing
        bullets = add_classifier(bullets)
    # a suggested rewrite for every bullet with a problem (templates, role-specific verbs + result ideas)
    bullets = add_rewrites(bullets, role=role_info["id"])
    # ATS format checks (contact info, headers, columns, tables, pages). doesn't touch the score either
    ats = ats_report(resume_text, layout)
    # chart data + plotly figures (coverage by skill category, keywords, section by section)
    charts = chart_report(sections, matched, missing, kw_matched, kw_missing, bullets["bullets"])
    # tools the posting names that aren't in skills_db.py yet (spaCy NER). doesn't touch the score:
    # it's a guess, and we don't know how much the posting cares about them
    discovered = discovery_report(resume_text, job_text)

    return {
        "scores": {
            "overall": round(overall * 100),
            "keyword_overall": round(keyword_overall * 100),
            "semantic_match": sem["score"] if sem else None,
            "skills_coverage": None if skill_cov is None else round(skill_cov * 100),
            "keyword_coverage": None if kw_cov is None else round(kw_cov * 100),
        },
        "skills": {
            "matched": matched, "missing": missing, "extra_on_resume": extra, "engine": skill_engine(),
        },
        "keywords": {"matched": kw_matched, "missing": kw_missing},
        "sections": section_report(sections),
        "semantic": sem,
        "role": role_info,
        "bullets": bullets,
        "ats": ats,
        "charts": charts,
        "discovered": discovered,
        "suggestions": _suggestions(missing, kw_missing, matched, section_report(sections), sem, role_info,
                                    bullets, ats, discovered),
    }


def _suggestions(
    missing_skills, missing_kw, matched_skills, sections, sem=None, role=None, bullets=None, ats=None,
    discovered=None,
) -> list[str]:
    tips = []
    ats_fails, ats_warns = [], []
    if ats:
        # ats["tips"] is already fails first, then warnings, so split it at the number of fails
        n_fail = sum(c["status"] == "fail" for c in ats["checks"])
        ats_tips = ats["tips"][:MAX_ATS_TIPS]
        ats_fails, ats_warns = ats_tips[:n_fail], ats_tips[n_fail:]
    # hard format fails go first: if the ATS can't read the resume, nothing else matters
    tips.extend(ats_fails)
    for row in missing_skills[:5]:
        tips.append(
            f'Add "{row["skill"]}" if you actually have it (posting mentions it {row["job_mentions"]}x)'
        )
    if discovered and discovered["missing"]:
        names = ", ".join(discovered["missing"][:MAX_DISCOVERED_TIP])
        tips.append(f"Posting also mentions {names} (not in our skill list, so not scored) - "
                    "add them if you've used them")
    for row in [m for m in matched_skills if m.get("synonym")][:3]:
        tips.append(row["tip"])
    if missing_kw:
        words = ", ".join(r["keyword"] for r in missing_kw[:5])
        tips.append(f"Posting keeps saying: {words} - work these into bullets where they're true")
    if sem:
        # weak spots are already sorted worst first
        for m in sem["weak_spots"][:MAX_WEAK_SPOT_TIPS]:
            tips.append(
                f'Nothing on your resume really covers "{m["requirement"]}" - '
                "add a bullet that shows it, if you've done it"
            )
    if role and role["common_skills_missing"]:
        # the posting didn't ask for these, but most postings for this kind of role do
        skills = ", ".join(role["common_skills_missing"][:3])
        tips.append(f"{role['label']} roles usually also want: {skills} - worth showing if you have them")
    if bullets:
        # biggest bullet-writing problems (already sorted by how many bullets they hit)
        tips.extend(bullets["tips"][:MAX_BULLET_TIPS])
    # smaller format warnings (add a phone, rename a header, one column...) after the content stuff
    tips.extend(ats_warns)
    for sec in sections["missing_expected"]:
        tips.append(f'No "{sec}" section found - ATS parsers look for that header')
    return tips
