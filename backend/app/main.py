"""FastAPI backend: the same gap analysis as the CLI, but over HTTP.

Run it:
    uvicorn backend.app.main:app --reload

Then open http://localhost:8000/docs for the interactive docs.

Endpoints:
    GET  /health         -> quick "is it up" check
    POST /analyze        -> multipart form: resume file (or resume_text) + job_text
    POST /analyze/text   -> JSON body: resume_text + job_text (handy for scripts / tests)
    GET  /roles          -> the role presets (backend, frontend, full-stack, ML/AI, data, systems/HPC)
    POST /roles/detect   -> just guess the role of a job posting
    POST /bullets        -> just grade the resume bullets (no job posting needed, classifier blended in)
    POST /bullets/classify -> PyTorch classifier: P(strong) for every bullet, weakest first
    POST /bullets/rewrite -> a suggested rewrite for every weak bullet (templates, or an LLM if one's set up)
    POST /bullets/rewrite/llm -> one bullet, template rewrite vs the LLM's side by side ("ask the LLM")
    GET  /llm            -> is an LLM set up on this server (+ the model name)
    POST /ats            -> just the ATS format checks (resume file or text, no job posting needed)
    GET  /samples        -> fake demo resume + a sample posting per role (the web UI's "try a sample")
    POST /skills/extract -> spaCy NER on any text: known skills + skill-looking things we don't know yet
    GET  /skills/custom  -> the skills you added yourself + the categories you can pick from
    POST /skills/custom  -> add one (e.g. a tool the report discovered) so it gets scored from now on
    DELETE /skills/custom/{skill} -> take one back out

Both analyze endpoints take semantic=true to also run the embedding matcher.
The model loads on the first semantic request (a few seconds) and is reused after.
They also take role=... to force a role preset (default "auto" = detect it),
and classify=false to skip the PyTorch bullet classifier (on by default: every
bullet gets a strong / weak verdict and its score is 60% rules + 40% classifier).
When a PDF/DOCX is uploaded, the ATS checks also look at the file's layout
(columns, tables, page count); pasted text only gets the text-based checks.
"""

from __future__ import annotations

import os
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .analyzer import analyze
from .ats import ats_report, inspect_file
from .bullets import bullet_report
from .charts import CATEGORY_LABELS
from .classifier import add_classifier, classifier_report
from .ner import skills_extract
from .parsing import SUPPORTED, UnsupportedFileError, extract_text
from .rewrite import add_rewrites, compare_rewrite, llm_status, rewrite_report
from .roles import GENERAL, PRESETS, ROLE_IDS, detect_role, list_presets
from .samples import load_samples
from .schemas import (
    AddSkillRequest,
    AnalyzeResponse,
    AnalyzeTextRequest,
    AtsReport,
    BulletsReport,
    BulletsRequest,
    ClassifyReport,
    ClassifyRequest,
    CustomSkill,
    CustomSkillsResponse,
    DetectRoleRequest,
    DetectRoleResponse,
    HealthResponse,
    LlmInfo,
    RewriteCompare,
    RewriteCompareRequest,
    RewriteReport,
    RewriteRequest,
    RolePresetInfo,
    SamplesResponse,
    SkillsExtractRequest,
    SkillsExtractResponse,
)
from .skills_db import (
    CATEGORIES,
    SkillExistsError,
    SkillListError,
    add_custom_skill,
    list_custom_skills,
    remove_custom_skill,
)

VERSION = "0.14.0"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB is way more than any real resume needs
MAX_TEXT_CHARS = 100_000  # stops someone pasting a whole novel in as a "job posting"
RESUME_TYPES = ", ".join(sorted(SUPPORTED))

app = FastAPI(
    title="Resume Optimizer API",
    version=VERSION,
    description="Compare a resume against a job posting: missing skills, keywords, wording, sections.",
)

# the Vite dev server runs on 5173, so let it call us from the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


def _check_text(name: str, text: str | None) -> str:
    # blank / whitespace-only text gives a useless report, so reject it up front
    if text is None or not text.strip():
        raise HTTPException(status_code=422, detail=f"{name} is empty")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=413, detail=f"{name} is too long (max {MAX_TEXT_CHARS} chars)")
    return text


def _check_role(role: str) -> str:
    if role not in ROLE_IDS:
        options = ", ".join(ROLE_IDS)
        raise HTTPException(status_code=422, detail=f"unknown role {role!r}, use one of: {options}")
    return role


async def _read_resume_file(upload: UploadFile) -> tuple[str, dict | None]:
    """Returns (text, layout). layout is the PDF/DOCX layout info for the ATS checks
    (None for .txt, or if the layout couldn't be read)."""
    data = await upload.read(MAX_UPLOAD_BYTES + 1)  # read one extra byte to know if it's too big
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="resume file is too big (max 5 MB)")
    if not data:
        raise HTTPException(status_code=422, detail="resume file is empty")
    filename = upload.filename or ""
    try:
        text = extract_text(data, filename=filename)
    except UnsupportedFileError as e:
        raise HTTPException(status_code=415, detail=str(e)) from e
    except Exception as e:  # corrupt PDF/DOCX etc - don't leak a 500 for a bad upload
        raise HTTPException(status_code=422, detail=f"couldn't read that file: {type(e).__name__}") from e
    try:
        layout = inspect_file(data, filename=filename)
    except Exception:  # the text came out fine, so just skip the layout checks instead of failing
        layout = None
    return text, layout


async def _resume_from_form(resume: UploadFile | None, resume_text: str | None) -> tuple[str, dict | None]:
    # a file wins if both are sent, since that's the "real" resume
    if resume is not None and resume.filename:
        text, layout = await _read_resume_file(resume)
    elif resume_text is not None:
        text, layout = resume_text, None
    else:
        raise HTTPException(status_code=422, detail="send a resume file or resume_text")
    return _check_text("resume", text), layout


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=VERSION)


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_upload(
    # Annotated[...] is how FastAPI says "this comes from the form / an uploaded file"
    job_text: Annotated[str, Form(description="the job posting, pasted as text")],
    resume: Annotated[UploadFile | None, File(description=f"resume file ({RESUME_TYPES})")] = None,
    resume_text: Annotated[str | None, Form(description="or paste the resume as text instead")] = None,
    top_k: Annotated[int, Form(ge=1, le=100)] = 25,
    semantic: Annotated[bool, Form(description="also run the embedding matcher (slower)")] = False,
    role: Annotated[str, Form(description="role preset, or auto to detect it")] = "auto",
    classify: Annotated[bool, Form(description="run the PyTorch bullet classifier")] = True,
) -> dict:
    role = _check_role(role)  # before reading the file, no point parsing a PDF for a bad request
    text, layout = await _resume_from_form(resume, resume_text)
    job = _check_text("job_text", job_text)
    return analyze(text, job, top_k=top_k, semantic=semantic, role=role, layout=layout, classify=classify)


@app.post("/analyze/text", response_model=AnalyzeResponse)
def analyze_text(body: AnalyzeTextRequest) -> dict:
    role = _check_role(body.role)
    resume = _check_text("resume_text", body.resume_text)
    job = _check_text("job_text", body.job_text)
    return analyze(resume, job, top_k=body.top_k, semantic=body.semantic, role=role, classify=body.classify)


@app.get("/roles", response_model=list[RolePresetInfo])
def roles() -> list[dict]:
    return list_presets()


@app.post("/roles/detect", response_model=DetectRoleResponse)
def roles_detect(body: DetectRoleRequest) -> dict:
    return detect_role(_check_text("job_text", body.job_text))


@app.post("/bullets", response_model=BulletsReport)
def bullets(body: BulletsRequest) -> dict:
    # no posting here, so there's nothing to auto-detect from: "auto" just means general
    role = GENERAL.id if body.role == "auto" else body.role
    if role != GENERAL.id and role not in PRESETS:
        options = ", ".join([GENERAL.id, *PRESETS])
        raise HTTPException(status_code=422, detail=f"unknown role {body.role!r}, use one of: {options}")
    report = bullet_report(_check_text("resume_text", body.resume_text), role=role)
    # no torch -> add_classifier leaves the scores rules-only + says why, so no 503 needed here
    if body.classify:
        report = add_classifier(report)
    return add_rewrites(report, role=role)


@app.post("/bullets/classify", response_model=ClassifyReport)
def bullets_classify(body: ClassifyRequest) -> dict:
    # the learned second opinion on the bullets. first call trains (or loads) the model, ~1-2 s
    if body.bullets is not None:
        bullets = [b for b in body.bullets if b.strip()]
        if not bullets:
            raise HTTPException(status_code=422, detail="bullets is empty")
        for b in bullets:
            _check_text("bullet", b)
        args = {"bullets": bullets}
    else:
        args = {"resume_text": _check_text("resume_text", body.resume_text)}
    try:
        return classifier_report(**args)
    except ImportError as e:  # torch isn't installed
        raise HTTPException(status_code=503, detail=str(e)) from e


@app.post("/bullets/rewrite", response_model=RewriteReport)
def bullets_rewrite(body: RewriteRequest) -> dict:
    # templates by default (instant). use_llm=true tries the server's LLM (RESUME_OPTIMIZER_LLM_URL)
    # and quietly falls back to the templates for any bullet it can't do, llm.error says why
    role = GENERAL.id if body.role == "auto" else body.role
    if role != GENERAL.id and role not in PRESETS:
        options = ", ".join([GENERAL.id, *PRESETS])
        raise HTTPException(status_code=422, detail=f"unknown role {body.role!r}, use one of: {options}")
    if body.bullets is not None:
        bullets = [b for b in body.bullets if b.strip()]
        if not bullets:
            raise HTTPException(status_code=422, detail="bullets is empty")
        for b in bullets:
            _check_text("bullet", b)
        return rewrite_report(bullets=bullets, role=role, use_llm=body.use_llm)
    return rewrite_report(_check_text("resume_text", body.resume_text), role=role, use_llm=body.use_llm)


@app.get("/llm", response_model=LlmInfo)
def llm() -> dict:
    return llm_status()


@app.post("/bullets/rewrite/llm", response_model=RewriteCompare)
def bullets_rewrite_llm(body: RewriteCompareRequest) -> dict:
    # the "ask the LLM" button: one bullet, template vs LLM. 503 when there's no LLM at all,
    # but an LLM that errors / gets caught by the guard is still a 200 with `error` set,
    # so the web app can show the template next to the reason
    role = GENERAL.id if body.role == "auto" else body.role
    if role != GENERAL.id and role not in PRESETS:
        options = ", ".join([GENERAL.id, *PRESETS])
        raise HTTPException(status_code=422, detail=f"unknown role {body.role!r}, use one of: {options}")
    bullet = _check_text("bullet", body.bullet)
    if not llm_status()["enabled"]:
        raise HTTPException(status_code=503,
                            detail="no LLM set up on this server (set RESUME_OPTIMIZER_LLM_URL)")
    return compare_rewrite(bullet, role=role, tense=body.tense)


@app.post("/ats", response_model=AtsReport)
async def ats(
    resume: Annotated[UploadFile | None, File(description=f"resume file ({RESUME_TYPES})")] = None,
    resume_text: Annotated[str | None, Form(description="or paste the resume as text instead")] = None,
) -> dict:
    # upload the real PDF/DOCX to get the layout checks too (columns, tables, page count)
    text, layout = await _resume_from_form(resume, resume_text)
    return ats_report(text, layout)


@app.get("/samples", response_model=SamplesResponse)
def samples() -> dict:
    # all fake data from eval/samples/, so the frontend can be tried without a real resume
    return load_samples()


@app.post("/skills/extract", response_model=SkillsExtractResponse)
def skills_extract_endpoint(body: SkillsExtractRequest) -> dict:
    # handy for checking what the NER sees in one posting / resume / bullet
    text = _check_text("text", body.text)
    try:
        return skills_extract(text)
    except ImportError as e:  # spaCy isn't installed
        raise HTTPException(status_code=503, detail=f"spaCy isn't available: {e}") from e


# ---------- your own skill list ----------

def _skill_edits_allowed() -> bool:
    # a public demo shouldn't let random visitors edit the skill list, so it can be switched off
    return os.environ.get("RESUME_OPTIMIZER_SKILL_EDITS", "on").lower() not in ("off", "0", "false", "no")


def _require_edits() -> None:
    if not _skill_edits_allowed():
        raise HTTPException(status_code=403, detail="editing the skill list is turned off on this server")


@app.get("/skills/custom", response_model=CustomSkillsResponse)
def custom_skills_list() -> dict:
    return {
        "categories": [{"id": c, "label": CATEGORY_LABELS.get(c, c.title())} for c in CATEGORIES],
        "skills": list_custom_skills(),
        "editable": _skill_edits_allowed(),
    }


@app.post("/skills/custom", response_model=CustomSkill, status_code=201)
def custom_skills_add(body: AddSkillRequest) -> dict:
    # after this, the skill counts everywhere: matched / missing skills, the score, the charts
    _require_edits()
    try:
        return add_custom_skill(body.skill, body.category, body.aliases)
    except SkillExistsError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except SkillListError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


# {skill:path} so names with a slash in them ("Pub/Sub") still work
@app.delete("/skills/custom/{skill:path}", status_code=204)
def custom_skills_remove(skill: str) -> Response:
    _require_edits()
    if not remove_custom_skill(skill):
        raise HTTPException(status_code=404, detail=f"{skill!r} isn't one of your added skills")
    return Response(status_code=204)
