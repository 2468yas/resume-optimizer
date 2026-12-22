"""Semantic matcher: does the resume actually COVER each job requirement?

Keyword matching only sees exact words. This turns every job requirement and
every resume bullet into a sentence embedding (a list of 384 numbers that
captures meaning), then for each requirement finds the bullet that means the
closest thing. Requirements with no close bullet = weak spots.

The model (sentence-transformers, which pulls in torch) is loaded lazily the
first time someone asks for semantic scoring, so importing this file, running
the API, or running the tests stays fast.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .sections import header_of

MODEL_NAME = "all-MiniLM-L6-v2"  # small + fast, ~90 MB, downloads once then it's cached
WEAK_THRESHOLD = 0.35  # best match below this = nothing on the resume really covers it

# raw cosine scores from MiniLM almost never go below ~0.15 for unrelated sentences
# or above ~0.65 for "same idea, different words", so stretch that range to 0-100
# to get a score that reads like the other coverage numbers
SCORE_FLOOR = 0.15
SCORE_CEIL = 0.65


@lru_cache(maxsize=2)
def get_model(name: str = MODEL_NAME):
    # import in here, not at the top: importing torch alone takes a few seconds,
    # so only pay for it when semantic scoring is actually used. lru_cache = load once, reuse after
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def split_lines(text: str) -> list[str]:
    # chop a big text into clean lines, strip bullet symbols, skip blank/tiny junk lines
    # and section headers ("EXPERIENCE", "What you'll do") since those aren't real content
    lines = [line.strip(" -•*\t") for line in text.splitlines()]
    return [line for line in lines if len(line) > 15 and len(line.split()) >= 3 and not header_of(line)]


def _embed(model, lines: list[str]) -> np.ndarray:
    emb = np.asarray(model.encode(lines, normalize_embeddings=True), dtype=float)
    # make every vector length 1 so a plain dot product = cosine similarity
    # (done here too in case a model ignores normalize_embeddings)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.where(norms == 0, 1, norms)


def to_percent(cos: float) -> int:
    # map raw cosine -> 0..100 using the floor/ceiling above, clamped at both ends
    pct = (cos - SCORE_FLOOR) / (SCORE_CEIL - SCORE_FLOOR)
    return round(min(max(pct, 0.0), 1.0) * 100)


def match(resume_text: str, job_text: str, weak_threshold: float = WEAK_THRESHOLD, model=None) -> dict:
    bullets = split_lines(resume_text)
    reqs = split_lines(job_text)
    if not bullets or not reqs:
        # nothing to compare, and no reason to load a whole model for that
        return {"overall": None, "percent": None, "covered": 0, "total": len(reqs),
                "matches": [], "weak_spots": []}

    model = model or get_model()
    # rows = requirements, columns = bullets, each cell = how close in meaning they are
    grid = _embed(model, reqs) @ _embed(model, bullets).T

    matches = []
    for i, req in enumerate(reqs):
        best = int(grid[i].argmax())  # which bullet scored highest for this requirement
        matches.append({
            "requirement": req,
            "best_bullet": bullets[best],
            "score": round(float(grid[i][best]), 3),
        })

    overall = round(sum(m["score"] for m in matches) / len(matches), 3)  # average of best matches
    weak = sorted((m for m in matches if m["score"] < weak_threshold), key=lambda m: m["score"])
    return {
        "overall": overall,  # raw average cosine
        "percent": to_percent(overall),  # same thing on a 0-100 scale
        "covered": len(matches) - len(weak),
        "total": len(matches),
        "matches": matches,
        "weak_spots": weak,  # worst first
    }


if __name__ == "__main__":
    # only runs when you run this file directly (not when another file imports it)
    resume = Path("eval/private/resume.txt").read_text()
    job = Path("eval/private/job.txt").read_text()
    report = match(resume, job)

    print(f"\nOVERALL MATCH: {report['overall']} ({report['percent']}%)\n")
    for m in sorted(report["matches"], key=lambda m: m["score"], reverse=True):
        print(f"[{m['score']}] {m['requirement']}")
        print(f"        -> {m['best_bullet']}\n")

    print("WEAK SPOTS (nothing on your resume covers these):")
    for m in report["weak_spots"]:
        print(f"  - {m['requirement']}")
