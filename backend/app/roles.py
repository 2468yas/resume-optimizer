"""Role presets: backend, frontend, full-stack, ML/AI, data, systems/HPC.

Two jobs here:
1. detect_role(): guess what kind of SWE role a posting is for. It's a simple
   vote: every skill in the posting that belongs to a role's skill list is a
   point for that role, and role phrases ("frontend", "data engineer", "HPC"...)
   count extra, a lot extra if they're in the title (first line).
2. role_report(): once we know the role, list the skills that roles like this
   usually expect but that neither the posting nor your resume mention. Postings
   leave stuff out all the time, so this is "what the next posting will probably ask".

None of this changes the score, it's extra context on top of the gap analysis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .skills import extract_skills

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "eval" / "samples" / "jobs"

TITLE_BONUS = 6  # a role phrase in the title is basically the posting telling us the answer
PHRASE_POINTS = 2  # a role phrase anywhere else in the posting
MAX_SKILL_POINTS = 3  # one skill repeated 10x shouldn't decide the whole thing
MIN_SCORE = 2  # below this we don't trust any guess and fall back to "general"
MAX_COMMON_MISSING = 6


@dataclass
class RolePreset:
    id: str
    label: str
    description: str
    # canonical skill names (must exist in skills_db), most important first:
    # the order decides which "usually expected" skills get shown first
    skills: list[str]
    # lowercase phrases that point at this role
    phrases: list[str] = field(default_factory=list)

    @property
    def sample_path(self) -> Path:
        return SAMPLES_DIR / f"{self.id}.txt"


PRESETS: dict[str, RolePreset] = {
    p.id: p
    for p in [
        RolePreset(
            "backend", "Backend",
            "Server-side services, APIs, databases, and the infrastructure they run on.",
            ["SQL", "REST APIs", "PostgreSQL", "Docker", "Distributed Systems", "System Design",
             "Microservices", "Redis", "Kafka", "Message Queues", "Observability", "Kubernetes",
             "gRPC", "Java", "Go", "Spring Boot", "Node.js", "Django", "Flask", "FastAPI", ".NET",
             "MySQL", "MongoDB", "DynamoDB", "Cassandra", "Nginx", "GraphQL"],
            ["backend", "back-end", "back end", "server-side", "server side", "platform team",
             "api platform", "services team"],
        ),
        RolePreset(
            "frontend", "Frontend",
            "User interfaces in the browser: components, styling, accessibility, web performance.",
            ["JavaScript", "TypeScript", "React", "HTML", "CSS", "Accessibility", "Responsive Design",
             "Unit Testing", "Redux", "Next.js", "Tailwind CSS", "Vite", "Webpack", "Figma", "Sass",
             "Vue", "Angular", "Svelte"],
            ["frontend", "front-end", "front end", "ui engineer", "user interface", "user interfaces",
             "web performance", "design system", "component library", "ui/ux", "web developer",
             "react developer"],
        ),
        RolePreset(
            "fullstack", "Full-Stack",
            "Features end to end: UI, API, and database.",
            # deliberately shorter than frontend + backend combined, the phrase + "both sides" bonus
            # in detect_role() is what really picks full-stack
            ["Full-Stack Development", "JavaScript", "TypeScript", "React", "Node.js", "SQL",
             "REST APIs", "PostgreSQL", "Docker", "Next.js", "Express", "GraphQL", "Git"],
            ["full stack", "full-stack", "fullstack", "end to end", "end-to-end features",
             "frontend and backend", "front-end and back-end"],
        ),
        RolePreset(
            "ml", "ML / AI",
            "Training, evaluating, and shipping machine learning models (incl. LLM apps).",
            ["Python", "Machine Learning", "PyTorch", "Deep Learning", "NumPy", "Pandas",
             "scikit-learn", "Statistics", "TensorFlow", "NLP", "Computer Vision", "LLMs",
             "Hugging Face", "MLOps", "RAG", "Vector Databases", "LangChain", "JAX", "Keras",
             "XGBoost", "Reinforcement Learning", "CUDA"],
            ["machine learning engineer", "ml engineer", "ai engineer", "applied ai", "applied scientist",
             "research engineer", "machine learning", "deep learning", "model training", "ai/ml",
             "ml/ai"],
        ),
        RolePreset(
            "data", "Data",
            "Pipelines, warehouses, and the tables analysts and data scientists rely on.",
            ["SQL", "Python", "ETL", "Spark", "Airflow", "Data Modeling", "Data Warehousing", "dbt",
             "Kafka", "Snowflake", "BigQuery", "Redshift", "Databricks", "Pandas", "Data Visualization",
             "Flink", "Hadoop", "A/B Testing", "Statistics", "Scala"],
            ["data engineer", "data engineering", "analytics engineer", "data platform", "data pipeline",
             "data pipelines", "data infrastructure", "data scientist", "data analyst", "data quality"],
        ),
        RolePreset(
            "systems", "Systems / HPC",
            "Low-level and high performance software: parallelism, OS, hardware, performance.",
            ["C++", "C", "Linux", "Parallel Computing", "Operating Systems", "Performance Optimization",
             "MPI", "OpenMP", "CUDA", "SIMD", "Debugging", "Compilers", "Distributed Systems",
             "Networking", "SLURM", "RDMA", "Rust", "Fortran", "OpenCL", "Embedded Systems",
             "Linux Kernel"],
            ["hpc", "high performance computing", "high-performance computing", "systems software",
             "systems engineer", "low-level", "low level", "embedded", "kernel", "gpu cluster",
             "supercomputer", "performance engineer", "computer architecture"],
        ),
    ]
}

# fallback when nothing points at a specific role: stuff basically every SWE posting wants
GENERAL = RolePreset(
    "general", "General SWE",
    "No strong signal for a specific role, so these are the basics most SWE postings expect.",
    ["Git", "Data Structures", "Algorithms", "Unit Testing", "SQL", "Object-Oriented Programming",
     "Linux", "CI/CD", "Code Review", "System Design"],
)

ROLE_IDS = ["auto", *PRESETS]  # what the API / CLI accept for `role`


def get_preset(role_id: str) -> RolePreset:
    if role_id == GENERAL.id:
        return GENERAL
    return PRESETS[role_id]


def _phrase_count(phrase: str, text: str) -> int:
    # word-ish boundaries so "embedded" doesn't need its own exception list
    return len(re.findall(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text))


def _title(job_text: str) -> str:
    for line in job_text.splitlines():
        if line.strip():
            return line.strip().lower()
    return ""


def role_scores(job_text: str) -> dict[str, float]:
    """Raw score per role for a job posting (higher = more likely)."""
    skills = extract_skills(job_text)
    lower = job_text.lower()
    title = _title(job_text)

    scores: dict[str, float] = {}
    for preset in PRESETS.values():
        score = 0.0
        for name in preset.skills:
            if name in skills:
                score += min(skills[name].count, MAX_SKILL_POINTS)
        for phrase in preset.phrases:
            score += PHRASE_POINTS * _phrase_count(phrase, lower)
            if _phrase_count(phrase, title):
                score += TITLE_BONUS
        scores[preset.id] = score

    # a posting that's heavy on BOTH frontend and backend stuff is full-stack even if it
    # never says "full stack", so give full-stack credit for the weaker of the two sides
    scores["fullstack"] += min(scores["frontend"], scores["backend"])
    return scores


def detect_role(job_text: str) -> dict:
    """Best guess at the role + how sure we are (0-100) + every role's share."""
    scores = role_scores(job_text)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best_id, best = ranked[0]
    total = sum(scores.values())

    # confidence = how much of the total vote the winner got
    candidates = [
        {"id": rid, "label": PRESETS[rid].label, "score": round(100 * s / total) if total else 0}
        for rid, s in ranked
    ]
    if best < MIN_SCORE:
        return {"id": GENERAL.id, "label": GENERAL.label, "confidence": 0, "candidates": candidates}
    return {
        "id": best_id,
        "label": PRESETS[best_id].label,
        "confidence": candidates[0]["score"],
        "candidates": candidates,
    }


def role_report(job_text: str, resume_text: str, role: str = "auto") -> dict:
    """The `role` block of the analysis report.

    role="auto" detects it from the posting, anything else (e.g. "ml") forces that preset.
    """
    detected = detect_role(job_text)
    if role == "auto":
        preset = get_preset(detected["id"])
        confidence = detected["confidence"]
    else:
        preset = get_preset(role)  # KeyError on a bad id, callers validate first
        confidence = None  # you told us, we didn't guess

    on_resume = extract_skills(resume_text)
    in_posting = extract_skills(job_text)
    # skills roles like this usually want that this posting didn't mention and you don't show.
    # (stuff the posting DID mention is already in skills.missing, no need to say it twice)
    common_missing = [s for s in preset.skills if s not in on_resume and s not in in_posting]
    core_on_resume = [s for s in preset.skills if s in on_resume]

    return {
        "id": preset.id,
        "label": preset.label,
        "auto_detected": role == "auto",
        "confidence": confidence,
        "candidates": detected["candidates"],
        "core_skills_on_resume": core_on_resume,
        "common_skills_missing": common_missing[:MAX_COMMON_MISSING],
    }


def list_presets() -> list[dict]:
    """For GET /roles (the frontend's role dropdown)."""
    return [
        {
            "id": p.id,
            "label": p.label,
            "description": p.description,
            "skills": p.skills,
            "sample_job": p.sample_path.name if p.sample_path.exists() else None,
        }
        for p in PRESETS.values()
    ]
