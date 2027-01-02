"""Request / response models for the API.

These mirror the dict that analyzer.analyze() returns, so FastAPI can
validate it and the docs page (/docs) shows exactly what comes back.
The frontend will build its TypeScript types off this shape too.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AnalyzeTextRequest(BaseModel):
    # JSON version of /analyze for when you already have the resume as text
    resume_text: str = Field(..., min_length=1, description="plain text of the resume")
    job_text: str = Field(..., min_length=1, description="the job posting")
    top_k: int = Field(25, ge=1, le=100, description="how many job keywords to check")
    semantic: bool = Field(False, description="also run the embedding matcher (slower, loads a model once)")
    role: str = Field(
        "auto",
        description="role preset: auto (detect it from the posting), backend, frontend, fullstack, "
        "ml, data, systems",
    )
    classify: bool = Field(True, description="run the PyTorch bullet classifier on every bullet")


class Scores(BaseModel):
    overall: int  # keyword_overall blended with semantic_match when semantic scoring is on
    keyword_overall: int  # skills + keywords only
    semantic_match: int | None = None  # None when semantic scoring is off or failed
    skills_coverage: int | None  # None when the posting names no known skills
    keyword_coverage: int | None


class SkillRow(BaseModel):
    skill: str
    category: str
    job_mentions: int
    resume_mentions: int | None = None  # only set for matched skills
    synonym: bool | None = None  # True = same skill, different wording
    tip: str | None = None


class SkillsReport(BaseModel):
    matched: list[SkillRow]
    missing: list[SkillRow]
    extra_on_resume: list[str]
    engine: str  # which extractor found them: "spacy" (EntityRuler) or "regex" (fallback, no spaCy)


class KeywordRow(BaseModel):
    keyword: str
    importance: float
    resume_mentions: int


class KeywordsReport(BaseModel):
    matched: list[KeywordRow]
    missing: list[KeywordRow]


class SectionsReport(BaseModel):
    found: list[str]
    missing_expected: list[str]


class SemanticMatch(BaseModel):
    requirement: str  # a line from the job posting
    best_bullet: str  # the resume line that means the closest thing
    score: float  # raw cosine similarity, roughly 0..1


class SemanticReport(BaseModel):
    score: int | None  # 0-100, None if there was nothing to compare or the model failed
    covered: int  # requirements with a close enough bullet
    total: int  # requirements found in the posting
    matches: list[SemanticMatch]
    weak_spots: list[SemanticMatch]  # worst first
    error: str | None = None  # set when the model couldn't load (keyword report still works)


class RoleCandidate(BaseModel):
    id: str
    label: str
    score: int  # this role's share of the detection vote, 0-100


class RoleReport(BaseModel):
    id: str  # backend / frontend / fullstack / ml / data / systems, or "general" if unsure
    label: str
    auto_detected: bool  # False when the role was picked by the caller
    confidence: int | None  # 0-100 when auto-detected, None when picked
    candidates: list[RoleCandidate]  # every role, best guess first
    core_skills_on_resume: list[str]  # role skills you already show
    common_skills_missing: list[str]  # role usually wants these, posting didn't say, you don't show


class BulletIssue(BaseModel):
    code: str  # weak_phrase, weak_verb, no_verb, no_metric, too_short, too_long, tense, pronoun
    message: str  # human-readable, says what to do about it


class ClassifierModelInfo(BaseModel):
    source: str  # "saved model" (models/bullet_classifier.pt) or "trained on the fly" (no saved model)
    examples: int  # how many labeled bullets it learned from


class BulletVerdict(BaseModel):
    # what the PyTorch classifier (classifier.py) thinks of one bullet in the full report
    label: str  # strong / weak
    strong_prob: float  # 0-1
    confidence: str  # sure / leaning / unsure
    agrees_with_rules: bool  # False = the net and the rule checks disagree, worth a second look


class BulletRewrite(BaseModel):
    # a suggested better version of one bullet (rewrite.py). [bracketed] bits are for you to fill in
    text: str | None  # the rewrite, None if the templates had nothing to change (see changes / alt_verbs)
    changes: list[str]  # what got changed and why, short
    placeholders: list[str]  # the [X] / [N] / [how / with what] bits to fill in with real info
    alt_verbs: list[str]  # other good verbs to start with, picked for the role
    score_after: int | None  # rules-only score of the rewrite once the placeholders are filled in
    source: str  # "template" or "llm"
    tense: str  # past / present, what tense the rewrite is in (past roles = past)


class BulletCheck(BaseModel):
    text: str
    section: str  # experience / projects / leadership
    entry: str  # the job or project line it sits under
    score: int  # 0-100, rules blended with the classifier when it ran (60/40), else = rule_score
    rule_score: int  # 0-100 from the rule checks alone
    verb_strength: str  # strong / ok / weak / none
    tense: str | None  # past / present, None if the first word doesn't tell us
    has_metric: bool
    words: int
    issues: list[BulletIssue]
    classifier: BulletVerdict | None = None  # None when the classifier didn't run
    rewrite: BulletRewrite | None = None  # None when the bullet has no issues


class OverusedVerb(BaseModel):
    verb: str
    count: int


class BulletClassifierSummary(BaseModel):
    strong: int
    weak: int
    disagreements: int  # bullets where the net and the rules disagree
    weight: float  # how much of each bullet's score comes from the classifier (0.4)
    model: ClassifierModelInfo | None  # None if it didn't run (no bullets, or an error)
    error: str | None = None  # set when it couldn't run (e.g. torch missing), scores are rules-only then


class BulletsReport(BaseModel):
    score: int | None  # average bullet score, None if no bullets were found
    rule_score: int | None  # same average but rules only
    total: int
    strong_starts: int  # bullets that open with a strong action verb
    with_metrics: int  # bullets with at least one number
    tense: str | None  # past / present / mixed
    metric_ideas: str  # what to measure, based on the role
    overused_verbs: list[OverusedVerb]
    bullets: list[BulletCheck]  # in resume order
    tips: list[str]  # resume-wide, biggest problem first
    classifier: BulletClassifierSummary | None = None  # None when the classifier wasn't asked for


class BulletsRequest(BaseModel):
    resume_text: str = Field(..., min_length=1, description="plain text of the resume")
    role: str = Field("general", description="only changes the metric ideas: general, backend, frontend, "
                      "fullstack, ml, data, systems")
    classify: bool = Field(True, description="also run the PyTorch strong / weak classifier and blend it in")


# ---------- bullet rewrites (rewrite.py) ----------

class RewriteRequest(BaseModel):
    # same as /bullets/classify: a whole resume OR a list of bullets
    resume_text: str | None = Field(None, description="plain text of the resume")
    bullets: list[str] | None = Field(None, max_length=200, description="or just the bullets, one per item")
    role: str = Field("general", description="picks the verbs + result placeholders: general, backend, "
                      "frontend, fullstack, ml, data, systems")
    use_llm: bool = Field(False, description="try the server's LLM first, templates as the fallback")


class RewrittenBullet(BaseModel):
    text: str
    section: str | None  # None when you sent loose bullets
    entry: str | None
    score: int  # rules-only score of the original, 0-100
    issues: list[str]  # issue codes from the bullet checker
    rewrite: BulletRewrite | None  # None = nothing wrong with it


class LlmStatus(BaseModel):
    requested: bool  # use_llm was on
    used: int  # how many bullets the LLM rewrote (the rest are templates)
    error: str | None  # why it didn't (no LLM set up, network error, answer failed the checks...)


class RewriteReport(BaseModel):
    role: str
    total: int
    rewritten: int  # bullets that got a rewrite
    llm: LlmStatus
    bullets: list[RewrittenBullet]  # in resume order


class LlmInfo(BaseModel):
    # GET /llm: does this server have an LLM set up? (the web app hides the LLM button if not)
    enabled: bool
    model: str | None  # just the model name, the URL / key never leave the server


class RewriteCompareRequest(BaseModel):
    # one bullet, for the "ask the LLM" button
    bullet: str = Field(..., min_length=1, max_length=1000, description="the bullet to rewrite")
    role: str = Field("general", description="general, backend, frontend, fullstack, ml, data, systems")
    tense: Literal["past", "present"] = Field("past", description="tense the rewrite should be in "
                                              "(the template rewrite's `tense` in the report)")


class RewriteCompare(BaseModel):
    # template vs LLM for one bullet, side by side
    text: str  # the original bullet
    role: str
    score: int  # rules-only score of the original, 0-100
    issues: list[str]  # issue codes from the bullet checker
    template: BulletRewrite  # always there (text can still be None if the templates had nothing)
    llm: BulletRewrite | None  # None = the LLM failed or its answer didn't pass the guard
    error: str | None  # why llm is None


# ---------- PyTorch bullet classifier (classifier.py) ----------

class ClassifyRequest(BaseModel):
    # send a whole resume (bullets get pulled out of Experience / Projects) OR a list of bullets
    resume_text: str | None = Field(None, description="plain text of the resume")
    bullets: list[str] | None = Field(None, max_length=200, description="or just the bullets, one per item")


class ClassifiedBullet(BaseModel):
    text: str
    section: str | None  # experience / projects / leadership, None when you sent loose bullets
    entry: str | None  # the job or project line it sits under
    label: str  # strong / weak
    strong_prob: float  # 0-1, what the net thinks the odds are that it's a strong bullet
    confidence: str  # sure / leaning / unsure
    rule_score: int  # what the rule-based checker (bullets.py) gives it, 0-100
    agrees_with_rules: bool  # False = the net and the rules disagree, worth a second look


class ClassifyReport(BaseModel):
    total: int
    strong: int
    weak: int
    disagreements: int  # bullets where the net and the rules disagree
    model: ClassifierModelInfo
    bullets: list[ClassifiedBullet]  # weakest first


class ContactInfo(BaseModel):
    # each one is None when it wasn't found
    email: str | None
    phone: str | None
    linkedin: str | None
    github: str | None
    website: str | None
    location: str | None


class UnusualHeader(BaseModel):
    header: str  # the header line as written ("WHERE I'VE WORKED")
    suggestion: str  # the standard name an ATS looks for ("Experience")


class FileLayout(BaseModel):
    # what ats.inspect_file() saw in the actual PDF / DOCX
    file_type: str  # pdf / docx
    pages: int | None  # None when the file doesn't say (some DOCX)
    multi_column: bool
    column_pages: list[int]  # PDF pages that look multi-column (1-based)
    tables: int
    images: int
    text_boxes: int  # DOCX only
    scanned: bool  # PDF with no selectable text
    header_footer_contact: bool  # DOCX: contact info only in the page header/footer


class AtsCheck(BaseModel):
    # email, phone, links, headers, pages, columns, tables, readable, header_footer, images, characters
    id: str
    label: str
    status: str  # pass / warn / fail / skip (skip = needs the file, resume was pasted as text)
    message: str


class AtsReport(BaseModel):
    score: int | None  # 0-100 over the checks that ran (pass = 1, warn = 0.5, fail = 0)
    file_type: str  # pdf / docx / text
    pages: int
    pages_estimated: bool  # True = guessed from the word count
    contact: ContactInfo
    unusual_headers: list[UnusualHeader]
    layout: FileLayout | None  # None for pasted text / .txt
    checks: list[AtsCheck]
    tips: list[str]  # fails first, then warnings


class CategoryCoverage(BaseModel):
    category: str  # skills_db category: language, backend, ml, systems...
    label: str  # what the chart calls it ("ML / AI")
    coverage: int  # 0-100, weighted by how often the posting mentions each skill
    job_mentions: int  # total mentions of this category's skills in the posting
    matched_mentions: int  # the part of those your resume covers
    matched: list[str]  # skill names you show
    missing: list[str]  # skill names you don't


class KeywordBar(BaseModel):
    keyword: str
    importance: float
    resume_mentions: int
    on_resume: bool


class SectionBreakdown(BaseModel):
    section: str  # canonical section name (experience, projects, skills...)
    label: str
    words: int
    bullets: int
    bullet_score: int | None  # average bullet score, None if the section has no bullets
    skills: list[str]  # the posting's skills that show up in this section
    keywords: list[str]  # the posting's keywords that show up in this section


class ChartFigure(BaseModel):
    id: str  # skill_categories / keywords / sections
    title: str
    description: str
    figure: dict  # plotly figure JSON: {"data": [...], "layout": {...}}, hand it to Plotly.react()


class ChartsReport(BaseModel):
    skill_categories: list[CategoryCoverage]  # biggest category first
    keywords: list[KeywordBar]  # most important first
    sections: list[SectionBreakdown]  # resume order
    figures: list[ChartFigure]  # only the charts that have something to show


class DiscoveredSkill(BaseModel):
    # something that looks like a skill/tool but isn't in skills_db.py (found by ner.py)
    term: str
    mentions: int  # how many times the text mentions it
    evidence: list[str]  # why we think it's a skill: list / cue / shape / noun_phrase
    context: str  # the line it was found in


class DiscoveredJobSkill(DiscoveredSkill):
    resume_mentions: int
    on_resume: bool


class DiscoveryReport(BaseModel):
    engine: str | None  # which spaCy pipeline ran, None if spaCy couldn't load
    job: list[DiscoveredJobSkill]  # unknown skills in the posting, best guess first
    resume: list[DiscoveredSkill]  # unknown skills only your resume has
    missing: list[str]  # posting's unknown skills that aren't on your resume
    error: str | None  # set when discovery couldn't run (the rest of the report is still fine)


class AnalyzeResponse(BaseModel):
    scores: Scores
    skills: SkillsReport
    keywords: KeywordsReport
    sections: SectionsReport
    semantic: SemanticReport | None = None  # only there when semantic=true was asked for
    role: RoleReport
    bullets: BulletsReport
    ats: AtsReport
    charts: ChartsReport
    discovered: DiscoveryReport
    suggestions: list[str]


class RolePresetInfo(BaseModel):
    id: str
    label: str
    description: str
    skills: list[str]  # most important first
    sample_job: str | None  # file name in eval/samples/jobs/


class DetectRoleRequest(BaseModel):
    job_text: str = Field(..., min_length=1, description="the job posting")


class DetectRoleResponse(BaseModel):
    id: str
    label: str
    confidence: int
    candidates: list[RoleCandidate]


class HealthResponse(BaseModel):
    status: str
    version: str


class SampleJob(BaseModel):
    role: str  # role preset id: backend / frontend / fullstack / ml / data / systems
    label: str
    text: str  # the fake posting


class SamplesResponse(BaseModel):
    resume: str  # the fake demo resume (eval/samples/sample_resume.txt)
    jobs: list[SampleJob]  # one per role preset, same order as GET /roles


class SkillsExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, description="any text: a resume, a job posting, a single bullet")


class ExtractedSkill(BaseModel):
    skill: str  # canonical name from skills_db.py
    category: str
    count: int
    variants: list[str]  # the exact wordings used, most common first


class SkillsExtractResponse(BaseModel):
    engine: str
    skills: list[ExtractedSkill]  # most mentioned first
    discovered: list[DiscoveredSkill]  # skill-looking things we don't know yet


class SkillCategory(BaseModel):
    id: str  # what skills_db.py calls it: language, backend, ml, systems...
    label: str  # what the charts call it: Languages, Backend, ML / AI, Systems / HPC...


class CustomSkill(BaseModel):
    # a skill you added yourself (saved in custom_skills.json, not in skills_db.py)
    skill: str
    category: str
    aliases: list[str]


class CustomSkillsResponse(BaseModel):
    categories: list[SkillCategory]  # what you can pick when adding one
    skills: list[CustomSkill]  # the ones you added, A-Z
    editable: bool  # False when the server turned edits off (RESUME_OPTIMIZER_SKILL_EDITS=off)


class AddSkillRequest(BaseModel):
    skill: str = Field(..., min_length=1, max_length=40, description="the name to add, e.g. Temporal or gdb")
    category: str = Field(..., description="one of the categories from GET /skills/custom")
    aliases: list[str] = Field(default_factory=list, description="other ways people write it")
