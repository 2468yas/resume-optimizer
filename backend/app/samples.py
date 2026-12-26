"""Fake demo data for the frontend's "try a sample" buttons.

Everything here is read straight out of eval/samples/ (all made-up people and
companies), so the web UI can be tried without pasting in a real resume.
One sample posting per role preset: backend, frontend, full-stack, ML/AI, data, systems/HPC.
"""

from __future__ import annotations

from pathlib import Path

from .roles import PRESETS

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "eval" / "samples"
SAMPLE_RESUME = SAMPLES_DIR / "sample_resume.txt"


def load_samples() -> dict:
    """The demo resume + every role's sample posting, in the same order as the role presets."""
    jobs = []
    for preset in PRESETS.values():
        # a missing file just means that role has no demo posting yet, skip it instead of crashing
        if preset.sample_path.exists():
            jobs.append({"role": preset.id, "label": preset.label, "text": preset.sample_path.read_text()})
    return {
        "resume": SAMPLE_RESUME.read_text() if SAMPLE_RESUME.exists() else "",
        "jobs": jobs,
    }
