"""Turn a resume file (PDF / DOCX / TXT) into plain text.

Everything downstream just wants a string, so this is the only file that
cares about file formats.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


class UnsupportedFileError(ValueError):
    pass


def _pdf_to_text(data: bytes) -> str:
    import pdfplumber  # lazy import so the rest of the app works w/o it

    pages = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            # x_tolerance keeps words from getting glued together on tight layouts
            pages.append(page.extract_text(x_tolerance=1.5) or "")
    return "\n".join(pages)


def _docx_to_text(data: bytes) -> str:
    import docx  # python-docx

    doc = docx.Document(io.BytesIO(data))
    lines = [p.text for p in doc.paragraphs]
    # some resumes are built with tables (skills grids etc), grab those too
    for table in doc.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(lines)


def clean_text(text: str) -> str:
    # normalize weird bullets / dashes / spaces that PDFs love to spit out
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[\u2022\u25cf\u25aa\u25e6\u2023\u2043\uf0b7]", "•", text)
    text = re.sub(r"[\u2013\u2014]", "-", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)  # squash giant gaps
    return text.strip()


def extract_text(source: str | Path | bytes, filename: str | None = None) -> str:
    """Read a resume from a path or raw bytes (bytes need a filename for the type)."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = filename or path.name
        data = path.read_bytes()
    else:
        data = source
        if not filename:
            raise ValueError("pass filename when giving raw bytes so we know the type")

    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        text = _pdf_to_text(data)
    elif ext == ".docx":
        text = _docx_to_text(data)
    elif ext in {".txt", ".md"}:
        text = data.decode("utf-8", errors="ignore")
    else:
        raise UnsupportedFileError(f"can't read {ext} files yet, try one of {sorted(SUPPORTED)}")

    return clean_text(text)
