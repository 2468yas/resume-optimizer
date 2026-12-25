"""Tests for the ATS format checks (ats.py) + how they show up in the report, API and CLI.

PDFs are built on the fly with fpdf2 and DOCX files with python-docx, so every
layout case (one column, two columns, tables, text boxes, scans...) is tested
against a real file without committing a pile of binaries.
"""

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import cli
from backend.app.analyzer import analyze
from backend.app.ats import (
    ats_report,
    find_contact,
    inspect_file,
    odd_characters,
    unusual_headers,
)
from backend.app.main import app

SAMPLES = Path(__file__).resolve().parents[1] / "eval" / "samples"
client = TestClient(app)


def check(report, id_):
    return next(c for c in report["checks"] if c["id"] == id_)


@pytest.fixture
def resume():
    return (SAMPLES / "sample_resume.txt").read_text()


@pytest.fixture
def bad_resume():
    return (SAMPLES / "ats_problems_resume.txt").read_text()


# ---------- building test files ----------

def _pdf():
    fpdf = pytest.importorskip("fpdf")
    pdf = fpdf.FPDF(format="Letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    return pdf


def _bytes(pdf) -> bytes:
    return bytes(pdf.output())


def single_column_pdf(pages: int = 1) -> bytes:
    """Normal resume: full-width bullets with dates right-aligned on the job title lines."""
    pdf = _pdf()
    for p in range(pages):
        if p:
            pdf.add_page()
        pdf.cell(0, 6, "Jordan Example", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 6, "jordan@example.com | (555) 123-4567 | linkedin.com/in/example",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 6, "EXPERIENCE", new_x="LMARGIN", new_y="NEXT")
        for job in range(3):
            pdf.cell(140, 6, f"Software Engineer - Example Co {job}")
            pdf.cell(0, 6, f"Jun 202{job} - Present", align="R", new_x="LMARGIN", new_y="NEXT")
            for i in range(4):
                # some bullets are short, they shouldn't create a fake "gutter"
                text = "Built a payments API in Go serving 3k requests per second with p99 under 40 ms"
                pdf.cell(0, 6, f"- {text if i % 2 else 'Cut cloud costs 20% with autoscaling'}",
                         new_x="LMARGIN", new_y="NEXT")
    return _bytes(pdf)


def sidebar_pdf(sidebar_right: bool = False) -> bytes:
    """Two-column template: a narrow skills sidebar next to the main column."""
    pdf = _pdf()
    side_x, main_x = (160, 15) if sidebar_right else (12, 70)
    y = 20
    for word in ["SKILLS", "Python", "TypeScript", "React", "Docker", "Kafka", "Postgres", "AWS",
                 "Terraform", "Linux", "Git", "LANGUAGES", "Spanish"]:
        pdf.text(side_x, y, word)
        y += 5  # sidebar lines are tighter than the main column
    y = 20
    for i in range(14):
        pdf.text(main_x, y, f"- Shipped feature {i} for the web app used by many customers")
        y += 6.5
    return _bytes(pdf)


def table_pdf() -> bytes:
    pdf = _pdf()
    pdf.cell(0, 6, "SKILLS", new_x="LMARGIN", new_y="NEXT")
    with pdf.table() as t:
        for r in [("Languages", "Python, Go, C++"), ("Frameworks", "React, FastAPI"), ("Cloud", "AWS, GCP")]:
            row = t.row()
            for c in r:
                row.cell(c)
    return _bytes(pdf)


def blank_pdf(pages: int = 2) -> bytes:
    # what a scanned resume looks like to a parser: pages, but no text
    pdf = _pdf()
    for _ in range(pages - 1):
        pdf.add_page()
    return _bytes(pdf)


def _docx():
    docx = pytest.importorskip("docx")
    return docx.Document()


def _docx_bytes(doc) -> bytes:
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------- contact info ----------

def test_find_contact_everything():
    text = ("Jordan Example\nBrooklyn, NY | +1 (555) 123-4567 | jordan.ex@example.com\n"
            "linkedin.com/in/jordan-example | github.com/jordanex | jordan.dev\nEXPERIENCE\n...")
    c = find_contact(text)
    assert c["email"] == "jordan.ex@example.com"
    assert c["phone"] == "+1 (555) 123-4567"
    assert c["linkedin"] == "linkedin.com/in/jordan-example"
    assert c["github"] == "github.com/jordanex"
    assert c["website"] == "jordan.dev"
    assert c["location"] == "Brooklyn, NY"


@pytest.mark.parametrize("phone", ["555-123-4567", "555.123.4567", "(555) 123 4567", "+44 20 7946 0958"])
def test_phone_formats(phone):
    assert find_contact(f"Name\n{phone}\n")["phone"] == phone


def test_dates_and_zip_codes_are_not_phones():
    text = "Name\nAustin, TX 78701\nEXPERIENCE\nEngineer, 2019 - 2023\nGPA 3.8, 2021-2024"
    assert find_contact(text)["phone"] is None


def test_email_domain_is_not_a_website():
    c = find_contact("Name\nalex@example.com")
    assert c["email"] == "alex@example.com"
    assert c["website"] is None


def test_skill_names_below_the_header_are_not_websites():
    # Socket.io / Node.js in the skills list aren't your personal site, and "Python, JS" isn't a city
    c = find_contact("Name\nalex@example.com\nSKILLS\nPython, JS, Socket.io, Node.js\n")
    assert c["website"] is None
    assert c["location"] is None


def test_project_github_links_still_count():
    c = find_contact("Name\nalex@example.com\nPROJECTS\n• Built a CLI (github.com/alexr/tool)")
    assert c["github"] == "github.com/alexr"


def test_contact_checks(resume):
    r = ats_report(resume)  # sample has email + GitHub, no phone, no LinkedIn
    assert check(r, "email")["status"] == "pass"
    assert check(r, "phone")["status"] == "warn"
    assert check(r, "links")["status"] == "warn"
    assert "LinkedIn" in check(r, "links")["message"]


def test_no_email_is_a_fail():
    r = ats_report("Name\nEXPERIENCE\n• Built things\nSKILLS\nPython")
    assert check(r, "email")["status"] == "fail"
    assert r["tips"][0].startswith("No email")  # fails come first


def test_all_links_pass():
    r = ats_report("Name\na@example.com | linkedin.com/in/a | github.com/a\nSKILLS\nPython")
    assert check(r, "links")["status"] == "pass"


# ---------- section headers ----------

def test_unusual_headers_get_a_standard_name(bad_resume):
    got = {h["header"]: h["suggestion"] for h in unusual_headers(bad_resume)}
    assert got == {
        "WHO I AM": "Summary",
        "WHERE I'VE WORKED": "Experience",
        "My Toolbox:": "Skills",
        "THINGS I'VE BUILT": "Projects",
        "SCHOOLING": "Education",
    }


def test_company_names_and_name_line_are_not_headers(bad_resume):
    headers = {h["header"] for h in unusual_headers(bad_resume)}
    assert "SAM CARTER" not in headers
    assert "DATAWORKS LABS" not in headers


def test_sub_labels_inside_skills_are_fine():
    text = "Name\nTECHNICAL SKILLS\nTools:\nDocker, Git\nLANGUAGES\nPython"
    assert unusual_headers(text) == []


def test_standard_headers_pass(resume):
    assert check(ats_report(resume), "headers")["status"] == "pass"


def test_no_standard_headers_fails_and_says_what_to_rename(bad_resume):
    c = check(ats_report(bad_resume), "headers")
    assert c["status"] == "fail"
    assert '"WHERE I\'VE WORKED" -> "Experience"' in c["message"]


def test_some_unusual_headers_is_a_warning():
    text = "Name\na@example.com\nEXPERIENCE\n• Built a thing\nMY TOOLBOX\nPython, Go"
    c = check(ats_report(text), "headers")
    assert c["status"] == "warn"
    assert "Skills" in c["message"]


# ---------- characters ----------

def test_icons_and_emoji_are_flagged(bad_resume):
    assert set(odd_characters(bad_resume)) == {"✉", "☎"}
    assert check(ats_report(bad_resume), "characters")["status"] == "warn"
    # icon fonts (Font Awesome etc) land in the private-use area
    assert odd_characters("\uf0e0 a@example.com")


def test_normal_bullets_and_dashes_are_fine(resume):
    assert odd_characters(resume) == []


# ---------- length ----------

def test_text_page_count_is_estimated(resume):
    r = ats_report(resume)
    assert r["pages"] == 1 and r["pages_estimated"]
    assert check(r, "pages")["status"] == "pass"


def test_long_text_warns():
    r = ats_report("Name\na@example.com\nEXPERIENCE\n" + "• Built a big system with many parts\n" * 300)
    assert r["pages"] >= 3
    assert check(r, "pages")["status"] == "warn"


# ---------- PDF layout ----------

def test_single_column_pdf():
    layout = inspect_file(single_column_pdf(), "r.pdf")
    assert layout["file_type"] == "pdf"
    assert layout["pages"] == 1
    assert not layout["multi_column"]
    assert layout["tables"] == 0
    assert not layout["scanned"]


@pytest.mark.parametrize("sidebar_right", [False, True])
def test_sidebar_pdf_is_multi_column(sidebar_right):
    layout = inspect_file(sidebar_pdf(sidebar_right), "r.pdf")
    assert layout["multi_column"]
    assert layout["column_pages"] == [1]


def test_table_pdf():
    assert inspect_file(table_pdf(), "r.pdf")["tables"] == 1


def test_scanned_pdf():
    layout = inspect_file(blank_pdf(2), "r.pdf")
    assert layout["scanned"]
    assert layout["pages"] == 2


def test_real_page_count_beats_the_estimate():
    layout = inspect_file(single_column_pdf(pages=3), "r.pdf")
    r = ats_report("Name\na@example.com\nEXPERIENCE\n• Built a thing", layout)
    assert r["pages"] == 3 and not r["pages_estimated"]
    assert check(r, "pages")["status"] == "warn"


def test_sample_two_column_pdf_is_flagged():
    path = SAMPLES / "two_column_resume.pdf"
    r = ats_report("Riley\nriley@example.com\nSKILLS\nC++", inspect_file(path))
    assert check(r, "columns")["status"] == "warn"
    assert "page 1" in check(r, "columns")["message"]


# ---------- DOCX layout ----------

def test_plain_docx():
    d = _docx()
    d.add_paragraph("Name")
    d.add_paragraph("a@example.com | 555-123-4567")
    layout = inspect_file(_docx_bytes(d), "r.docx")
    assert layout["file_type"] == "docx"
    assert not layout["multi_column"] and layout["tables"] == 0 and layout["text_boxes"] == 0
    # python-docx leaves a stale "1 page, 0 words" in docProps, so don't trust it
    assert layout["pages"] is None
    assert not layout["header_footer_contact"]


def test_docx_table_columns_and_text_box():
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls, qn

    d = _docx()
    d.add_paragraph("Name")
    d.add_table(rows=2, cols=2)
    # two-column section: <w:cols w:num="2"/>
    cols = d.sections[0]._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = parse_xml(f"<w:cols {nsdecls('w')}/>")
        d.sections[0]._sectPr.append(cols)
    cols.set(qn("w:num"), "2")
    # a (bare-bones) text box
    box = parse_xml(f'<w:r {nsdecls("w")}><w:pict><w:txbxContent><w:p><w:r><w:t>Python</w:t></w:r></w:p>'
                    "</w:txbxContent></w:pict></w:r>")
    d.paragraphs[0]._p.append(box)

    layout = inspect_file(_docx_bytes(d), "r.docx")
    assert layout["multi_column"]
    assert layout["tables"] == 1
    assert layout["text_boxes"] == 1
    r = ats_report("Name\na@example.com", layout)
    assert check(r, "columns")["status"] == "warn"
    assert "1 table and 1 text box" in check(r, "tables")["message"]


def test_docx_contact_only_in_header():
    d = _docx()
    d.sections[0].header.paragraphs[0].text = "Name | a@example.com | 555-123-4567"
    d.add_paragraph("EXPERIENCE")
    layout = inspect_file(_docx_bytes(d), "r.docx")
    assert layout["header_footer_contact"]
    assert check(ats_report("EXPERIENCE\n• Built a thing", layout), "header_footer")["status"] == "warn"


def test_docx_page_count_from_word():
    import zipfile

    d = _docx()
    d.add_paragraph("Name")
    # pretend Word saved it: rewrite docProps/app.xml with a real page + word count
    src = zipfile.ZipFile(io.BytesIO(_docx_bytes(d)))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for item in src.namelist():
            data = src.read(item)
            if item == "docProps/app.xml":
                data = data.replace(b"<Pages>1</Pages>", b"<Pages>2</Pages>").replace(
                    b"<Words>0</Words>", b"<Words>812</Words>")
            z.writestr(item, data)
    assert inspect_file(out.getvalue(), "r.docx")["pages"] == 2


def test_txt_has_no_layout(tmp_path):
    p = tmp_path / "r.txt"
    p.write_text("Name")
    assert inspect_file(p) is None


# ---------- score + skipped checks ----------

def test_pasted_text_skips_layout_checks(resume):
    r = ats_report(resume)
    assert r["layout"] is None and r["file_type"] == "text"
    for id_ in ("columns", "tables", "readable"):
        assert check(r, id_)["status"] == "skip"


def test_score_ignores_skips():
    # 6 checks run on pasted text, all pass -> 100 even though 3 more were skipped
    text = ("Name\na@example.com | 555-123-4567 | linkedin.com/in/a | github.com/a\n"
            "EXPERIENCE\n• Built a thing\nSKILLS\nPython")
    r = ats_report(text)
    assert r["score"] == 100
    assert r["tips"] == []


def test_scanned_pdf_fails_and_drags_the_score():
    layout = inspect_file(blank_pdf(1), "r.pdf")
    r = ats_report("", layout)
    assert check(r, "readable")["status"] == "fail"
    assert r["score"] < 50


# ---------- report / API / CLI ----------

def test_analyze_includes_ats(resume):
    job = (SAMPLES / "sample_job.txt").read_text()
    report = analyze(resume, job)
    assert report["ats"]["score"] is not None
    assert report["ats"]["file_type"] == "text"
    # warnings land in the suggestions, after the content tips
    assert report["suggestions"][-1].startswith(("No phone", "Found"))


def test_ats_fail_goes_to_the_top_of_suggestions(bad_resume):
    job = (SAMPLES / "jobs" / "ml.txt").read_text()
    report = analyze(bad_resume, job)
    assert report["suggestions"][0].startswith("No standard section headers")


def test_api_analyze_pdf_upload_runs_layout_checks():
    job = (SAMPLES / "sample_job.txt").read_text()
    r = client.post("/analyze", data={"job_text": job},
                    files={"resume": ("r.pdf", single_column_pdf(), "application/pdf")})
    assert r.status_code == 200
    ats = r.json()["ats"]
    assert ats["file_type"] == "pdf"
    assert ats["layout"]["pages"] == 1
    assert {c["id"]: c["status"] for c in ats["checks"]}["columns"] == "pass"


def test_api_ats_endpoint_with_file():
    r = client.post("/ats", files={"resume": ("r.pdf", sidebar_pdf(), "application/pdf")})
    assert r.status_code == 200
    assert check(r.json(), "columns")["status"] == "warn"


def test_api_ats_endpoint_with_text(bad_resume):
    r = client.post("/ats", data={"resume_text": bad_resume})
    assert r.status_code == 200
    body = r.json()
    assert len(body["unusual_headers"]) == 5
    assert body["contact"]["email"] == "sam.carter@example.com"


def test_api_ats_endpoint_needs_a_resume():
    assert client.post("/ats").status_code == 422
    assert client.post("/ats", data={"resume_text": "  "}).status_code == 422


def test_cli_ats_mode(capsys):
    assert cli.main([str(SAMPLES / "two_column_resume.pdf"), "--ats"]) == 0
    out = capsys.readouterr().out
    assert "ats format" in out
    assert "[!!] Single column" in out


def test_cli_ats_json(capsys):
    cli.main([str(SAMPLES / "ats_problems_resume.txt"), "--ats", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["checks"]


def test_cli_full_report_shows_ats_problems(capsys):
    cli.main([str(SAMPLES / "ats_problems_resume.txt"), str(SAMPLES / "jobs" / "ml.txt")])
    out = capsys.readouterr().out
    assert "ats format" in out
    assert "[XX] Section headers" in out
