"""Checks for the web frontend that don't need node: the /samples endpoint it loads its
demo data from, and that frontend/src/types.ts still matches the API models.

The frontend itself is built + unit tested by `npm run build` / `npm test` (CI's frontend job).
"""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import schemas
from backend.app.main import app
from backend.app.roles import PRESETS

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
client = TestClient(app)


# --- GET /samples ---

def test_samples_has_resume_and_a_job_per_role():
    r = client.get("/samples")
    assert r.status_code == 200
    body = r.json()
    assert "EXPERIENCE" in body["resume"]
    # every SWE role type gets a sample posting, in the same order as /roles
    assert [j["role"] for j in body["jobs"]] == list(PRESETS)
    assert all(j["text"].strip() and j["label"] for j in body["jobs"])


def test_sample_postings_detect_as_their_own_role():
    # if a sample posting got detected as some other role, the "try a sample" buttons would be confusing
    for job in client.get("/samples").json()["jobs"]:
        detected = client.post("/roles/detect", json={"job_text": job["text"]}).json()
        assert detected["id"] == job["role"]


def test_samples_round_trip_through_analyze():
    # the exact flow the UI does: sample resume + a sample posting -> /analyze form post
    samples = client.get("/samples").json()
    job = next(j for j in samples["jobs"] if j["role"] == "data")
    form = {"resume_text": samples["resume"], "job_text": job["text"], "role": "auto"}
    r = client.post("/analyze", data=form)
    assert r.status_code == 200
    assert r.json()["role"]["id"] == "data"


def test_samples_are_fake():
    # the demo data ships in the repo, so it should only ever use placeholder contact info
    samples = client.get("/samples").json()
    emails = re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", samples["resume"])
    assert emails and all(e.endswith("@example.com") for e in emails)


def test_cors_allows_the_vite_dev_server():
    r = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


# --- frontend/src/types.ts vs backend/app/schemas.py ---

def _ts_interfaces() -> dict[str, set[str]]:
    """interface name -> field names, read straight out of types.ts with a regex
    (good enough since that file is just flat interfaces)."""
    src = (FRONTEND / "src" / "types.ts").read_text()
    out = {}
    for name, body in re.findall(r"export interface (\w+) \{(.*?)\n\}", src, re.S):
        out[name] = set(re.findall(r"^\s*(\w+)\??:", body, re.M))
    return out


# every model the frontend reads from the API
FRONTEND_MODELS = [
    schemas.AnalyzeResponse, schemas.Scores, schemas.SkillsReport, schemas.SkillRow,
    schemas.KeywordsReport, schemas.KeywordRow, schemas.SectionsReport, schemas.SemanticReport,
    schemas.SemanticMatch, schemas.RoleReport, schemas.RoleCandidate, schemas.BulletsReport,
    schemas.BulletCheck, schemas.BulletRewrite, schemas.BulletIssue, schemas.OverusedVerb,
    schemas.BulletVerdict,
    schemas.BulletClassifierSummary, schemas.ClassifierModelInfo, schemas.AtsReport, schemas.AtsCheck,
    schemas.ContactInfo, schemas.UnusualHeader, schemas.FileLayout, schemas.RolePresetInfo,
    schemas.SamplesResponse, schemas.SampleJob, schemas.HealthResponse, schemas.ChartsReport,
    schemas.CategoryCoverage, schemas.KeywordBar, schemas.SectionBreakdown, schemas.ChartFigure,
    schemas.DiscoveryReport, schemas.DiscoveredSkill, schemas.DiscoveredJobSkill,
    schemas.CustomSkillsResponse, schemas.CustomSkill, schemas.SkillCategory,
    schemas.LlmInfo, schemas.RewriteCompare,
]


@pytest.mark.parametrize("model", FRONTEND_MODELS, ids=lambda m: m.__name__)
def test_ts_types_match_api_models(model):
    interfaces = _ts_interfaces()
    assert model.__name__ in interfaces, f"frontend/src/types.ts is missing interface {model.__name__}"
    assert interfaces[model.__name__] == set(model.model_fields), (
        f"{model.__name__} fields drifted between schemas.py and types.ts"
    )


# --- project setup ---

def test_package_json_scripts():
    pkg = json.loads((FRONTEND / "package.json").read_text())
    assert {"dev", "build", "test"} <= set(pkg["scripts"])
    assert "tsc" in pkg["scripts"]["build"]  # the build type-checks, not just bundles
    for dep in ("react", "vite", "typescript", "tailwindcss"):
        assert dep in pkg.get("dependencies", {}) or dep in pkg.get("devDependencies", {})


def test_lockfile_committed_and_node_modules_ignored():
    assert (FRONTEND / "package-lock.json").exists()  # CI runs `npm ci`, which needs it
    assert "node_modules/" in (ROOT / ".gitignore").read_text()
