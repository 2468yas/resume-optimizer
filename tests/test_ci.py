"""Sanity checks for the CI setup, so a bad edit to the workflow gets caught locally
instead of after a push."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


@pytest.fixture(scope="module")
def workflow():
    return yaml.safe_load(WORKFLOW.read_text())


def _triggers(wf):
    # gotcha: YAML 1.1 reads the bare key `on` as the boolean True
    return wf.get("on", wf.get(True))


def _run_commands(wf):
    steps = [s for job in wf["jobs"].values() for s in job["steps"]]
    return " ".join(s.get("run", "") for s in steps)


def test_workflow_runs_on_push_and_pr(workflow):
    triggers = _triggers(workflow)
    assert "push" in triggers
    assert "pull_request" in triggers


def test_workflow_lints_and_tests(workflow):
    cmds = _run_commands(workflow)
    assert "ruff check" in cmds
    assert "pytest" in cmds
    assert "requirements.txt" in cmds  # installs the real deps, not a hand-picked list


def test_workflow_uses_cpu_torch(workflow):
    # the default torch wheel is CUDA and huge, CI should grab the CPU one
    assert "download.pytorch.org/whl/cpu" in _run_commands(workflow)


def test_dev_tools_in_requirements():
    reqs = (ROOT / "requirements.txt").read_text().lower()
    for tool in ("ruff", "pytest", "pyyaml"):
        assert tool in reqs


def test_readme_has_ci_badge():
    readme = (ROOT / "README.md").read_text()
    assert "actions/workflows/ci.yml/badge.svg" in readme


def test_workflow_builds_frontend(workflow):
    # the frontend job type-checks + builds the React app and runs its unit tests
    job = workflow["jobs"]["frontend"]
    assert job["defaults"]["run"]["working-directory"] == "frontend"
    cmds = " ".join(s.get("run", "") for s in job["steps"])
    assert "npm ci" in cmds
    assert "npm run build" in cmds
    assert "npm test" in cmds
