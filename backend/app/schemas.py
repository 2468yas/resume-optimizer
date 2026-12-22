"""Request / response models for the API.

These mirror the dict that analyzer.analyze() returns, so FastAPI can
validate it and the docs page (/docs) shows exactly what comes back.
The frontend will build its TypeScript types off this shape too.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class AnalyzeTextRequest(BaseModel):
    # JSON version of /analyze for when you already have the resume as text
    resume_text: str = Field(..., min_length=1, description="plain text of the resume")
    job_text: str = Field(..., min_length=1, description="the job posting")
    top_k: int = Field(25, ge=1, le=100, description="how many job keywords to check")
    semantic: bool = Field(False, description="also run the embedding matcher (slower, loads a model once)")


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


class AnalyzeResponse(BaseModel):
    scores: Scores
    skills: SkillsReport
    keywords: KeywordsReport
    sections: SectionsReport
    semantic: SemanticReport | None = None  # only there when semantic=true was asked for
    suggestions: list[str]


class HealthResponse(BaseModel):
    status: str
    version: str
