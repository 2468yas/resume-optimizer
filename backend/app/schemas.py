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


class Scores(BaseModel):
    overall: int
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


class AnalyzeResponse(BaseModel):
    scores: Scores
    skills: SkillsReport
    keywords: KeywordsReport
    sections: SectionsReport
    suggestions: list[str]


class HealthResponse(BaseModel):
    status: str
    version: str
