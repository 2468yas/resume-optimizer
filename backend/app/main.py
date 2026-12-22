"""FastAPI backend: the same gap analysis as the CLI, but over HTTP.

Run it:
    uvicorn backend.app.main:app --reload

Then open http://localhost:8000/docs for the interactive docs.

Endpoints:
    GET  /health         -> quick "is it up" check
    POST /analyze        -> multipart form: resume file (or resume_text) + job_text
    POST /analyze/text   -> JSON body: resume_text + job_text (handy for scripts / tests)

Both analyze endpoints take semantic=true to also run the embedding matcher.
The model loads on the first semantic request (a few seconds) and is reused after.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .analyzer import analyze
from .parsing import SUPPORTED, UnsupportedFileError, extract_text
from .schemas import AnalyzeResponse, AnalyzeTextRequest, HealthResponse

VERSION = "0.4.0"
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
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _check_text(name: str, text: str | None) -> str:
    # blank / whitespace-only text gives a useless report, so reject it up front
    if text is None or not text.strip():
        raise HTTPException(status_code=422, detail=f"{name} is empty")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=413, detail=f"{name} is too long (max {MAX_TEXT_CHARS} chars)")
    return text


async def _read_resume_file(upload: UploadFile) -> str:
    data = await upload.read(MAX_UPLOAD_BYTES + 1)  # read one extra byte to know if it's too big
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="resume file is too big (max 5 MB)")
    if not data:
        raise HTTPException(status_code=422, detail="resume file is empty")
    try:
        return extract_text(data, filename=upload.filename or "")
    except UnsupportedFileError as e:
        raise HTTPException(status_code=415, detail=str(e)) from e
    except Exception as e:  # corrupt PDF/DOCX etc - don't leak a 500 for a bad upload
        raise HTTPException(status_code=422, detail=f"couldn't read that file: {type(e).__name__}") from e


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
) -> dict:
    # a file wins if both are sent, since that's the "real" resume
    if resume is not None and resume.filename:
        text = await _read_resume_file(resume)
    elif resume_text is not None:
        text = resume_text
    else:
        raise HTTPException(status_code=422, detail="send a resume file or resume_text")

    text = _check_text("resume", text)
    job = _check_text("job_text", job_text)
    return analyze(text, job, top_k=top_k, semantic=semantic)


@app.post("/analyze/text", response_model=AnalyzeResponse)
def analyze_text(body: AnalyzeTextRequest) -> dict:
    resume = _check_text("resume_text", body.resume_text)
    job = _check_text("job_text", body.job_text)
    return analyze(resume, job, top_k=body.top_k, semantic=body.semantic)
