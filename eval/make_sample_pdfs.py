"""Build the fake sample PDFs in eval/samples/ (so the ATS layout checks have something to chew on).

    python eval/make_sample_pdfs.py

- two_column_resume.pdf: a sidebar + main column layout, the kind of "pretty template"
  that ATS parsers mangle. all fake data.

Needs fpdf2 (it's in requirements.txt, the tests use it too).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).resolve().parent / "samples"

SIDEBAR = [
    "CONTACT", "riley@example.com", "(555) 010-2030", "github.com/example", "",
    "SKILLS", "C++", "CUDA", "MPI", "OpenMP", "Rust", "Linux", "Python", "Slurm", "",
    "EDUCATION", "Example Tech", "M.S. Computer Eng.",
]

MAIN = [
    ("h", "Riley Chen"),
    ("p", "Systems / HPC engineer"),
    ("h", "EXPERIENCE"),
    ("p", "Performance Engineer - Example Compute (2023 - Present)"),
    ("b", "Parallelized a CFD solver with MPI + OpenMP, 11x speedup on 256 cores"),
    ("b", "Wrote CUDA kernels for sparse matrix ops, 4.2x faster than cuSPARSE"),
    ("b", "Cut Slurm queue wait 30% with a job packing scheduler plugin"),
    ("p", "Software Engineer Intern - Example Storage (2022)"),
    ("b", "Built a lock-free ring buffer in C++ moving 9 GB/s between threads"),
    ("b", "Profiled the I/O path with perf and fixed 3 cache-miss hotspots"),
    ("h", "PROJECTS"),
    ("p", "tinyblas - a small BLAS in Rust"),
    ("b", "Hand-tuned SIMD GEMM reaching 80% of peak GFLOPS on AVX2"),
]


def two_column() -> FPDF:
    pdf = FPDF(format="Letter")
    pdf.creation_date = datetime(2026, 1, 1, tzinfo=timezone.utc)  # fixed so rebuilds are identical
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    # left sidebar: tighter line spacing than the main column, like most templates
    y = 20
    for line in SIDEBAR:
        pdf.set_font("Helvetica", "B" if line.isupper() else "", 9)
        pdf.text(12, y, line)
        y += 5
    # main column, starts well to the right of the sidebar
    y = 20
    for kind, line in MAIN:
        pdf.set_font("Helvetica", "B" if kind == "h" else "", 12 if kind == "h" else 10)
        pdf.text(70, y, ("- " if kind == "b" else "") + line)
        y += 8 if kind == "h" else 6
    return pdf


if __name__ == "__main__":
    two_column().output(str(OUT / "two_column_resume.pdf"))
    print("wrote", OUT / "two_column_resume.pdf")
