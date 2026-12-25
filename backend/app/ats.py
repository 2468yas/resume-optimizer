"""ATS format checks: can an applicant tracking system even read this resume?

The other checks are about what's on the resume and how it's written. This one
is about the FORMAT, the boring stuff that gets a good resume thrown out before
a human ever sees it:

- contact info: email, phone, LinkedIn / GitHub / portfolio link
- section headers: cute ones like "Where I've Worked" or "My Toolbox" don't
  get recognized, so the parser can't tell where your experience is
- page count: 1 page is the norm, 2 is fine with real experience, 3+ is too long
- multi-column layouts: ATS parsers read left to right across the whole page,
  so two columns get mashed together line by line
- tables / text boxes: tables get scrambled, text boxes often get skipped entirely
- scanned PDFs: if there's no selectable text, there's nothing to parse
- contact info stuck in the Word header/footer (lots of parsers skip those)
- icons, emoji and fancy symbols that come out as garbage characters
- images (a photo or a logo is just ignored, and photos are a no-go in the US anyway)

The layout checks (columns, tables, pages...) need the actual file, so
inspect_file() looks at the PDF/DOCX itself. For pasted text those checks are
just skipped. Doesn't change the job-match score, it's its own 0-100.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

from .sections import SECTION_HEADERS, header_of, split_sections

# ---------- contact info ----------
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}", re.I)
# (555) 123-4567 / 555.123.4567 / +1 555 123 4567 / +44 20 7946 0958 ...
# we grab anything phone-ish, then count digits so dates and zip codes don't sneak in
PHONE_RE = re.compile(r"(?<![\w.])\+?\(?\d[\d ().-]{7,}\d(?![\w.])")
LINKEDIN_RE = re.compile(r"linkedin\.com/in/[\w-]+", re.I)
GITHUB_RE = re.compile(r"github\.com/[\w-]+", re.I)
URL_RE = re.compile(r"(?:https?://)?(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|io|dev|me|net|org|app|ai|"
                    r"co|tech|site|page|xyz)(?:/[\w./-]*)?", re.I)
# "Austin, TX" / "New York, NY" / "Remote"
LOCATION_RE = re.compile(r"\b[A-Z][a-zA-Z.]+(?: [A-Z][a-zA-Z.]+)*, [A-Z]{2}\b|\bRemote\b")
TOP_LINES = 8  # contact info lives near the top, so location is only looked for here


def _phone(text: str) -> str | None:
    for m in PHONE_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        # 10-15 digits = a real phone number. "2019 - 2023" is 8 digits, so it's out
        if 10 <= len(digits) <= 15 and not re.fullmatch(r"\d{4}\s*-\s*\d{4}.*", m.group().strip()):
            return m.group().strip()
    return None


def _top_lines(text: str) -> list[str]:
    # the part before the first section header (name + contact), capped at a few lines
    lines = []
    for line in text.strip().splitlines():
        if header_of(line) or len(lines) >= TOP_LINES:
            break
        lines.append(line)
    return lines


def find_contact(text: str) -> dict:
    """Pull out email / phone / links / location. Missing ones come back as None."""
    emails = EMAIL_RE.findall(text)
    # an email's domain looks like a website (alex@example.com -> example.com), so blank emails out first
    no_emails = EMAIL_RE.sub(" ", text)
    linkedin = LINKEDIN_RE.search(no_emails)
    github = GITHUB_RE.search(no_emails)
    website = None
    for m in URL_RE.finditer("\n".join(_top_lines(no_emails))):
        url = m.group()
        if not re.search(r"linkedin\.com|github\.com", url, re.I):
            website = url
            break
    # personal website + location only count near the top, otherwise "Socket.io" in the skills
    # list would be your website and "Python, JS" would be a city
    top = "\n".join(_top_lines(no_emails))
    location = LOCATION_RE.search(top)
    return {
        "email": emails[0] if emails else None,
        "phone": _phone(text),
        "linkedin": linkedin.group() if linkedin else None,
        "github": github.group() if github else None,
        "website": website,
        "location": location.group() if location else None,
    }


# ---------- section headers ----------
# words that give away what a non-standard header is supposed to be
HEADER_HINTS = {
    "experience": ["work", "worked", "career", "job", "jobs", "journey", "employment", "positions",
                   "history", "roles", "industry"],
    "skills": ["toolbox", "toolkit", "tools", "stack", "know", "expertise",
               "competencies", "languages", "abilities", "arsenal"],
    "education": ["school", "schooling", "study", "studies", "academic", "academics", "degree",
                  "degrees", "university", "college", "learning", "coursework"],
    "projects": ["project", "built", "build", "made", "making", "portfolio", "side", "hacks", "hackathons",
                 "creations", "things"],
    "summary": ["me", "myself", "who", "intro", "introduction", "bio", "about"],
    "leadership": ["clubs", "community", "giving", "service", "organizations"],
    "awards": ["recognition", "wins", "accomplishments", "prizes"],
}
# the section's own name counts too ("SKILLS & INTERESTS" -> Skills, "EXPERIENCE HIGHLIGHTS" -> Experience)
HINT_WORDS = {canon: {canon, *hints} for canon, hints in HEADER_HINTS.items()}
STANDARD_NAME = {canon: names[0].title() for canon, names in SECTION_HEADERS.items()}
MAX_HEADER_WORDS = 5


def _looks_like_header(line: str) -> bool:
    """Short line, no sentence punctuation, either ALL CAPS or ending with a colon."""
    s = line.strip()
    if not s or len(s.split()) > MAX_HEADER_WORDS or s[0] in "•-*":
        return False
    if re.search(r"[@|,;/\d]|\.(?:com|io|dev)", s):  # contact lines, dates, "Python, Java" lists
        return False
    letters = re.sub(r"[^A-Za-z]", "", s)
    if len(letters) < 3:
        return False
    if letters.isupper():
        return True
    # "Where I've Worked:" - title-ish words ending in a colon (small words like "I've" / "of" are fine)
    words = s[:-1].split()
    return s.endswith(":") and all(w[0].isupper() or len(w) <= 3 for w in words)


def _guess_section(line: str) -> str | None:
    words = set(re.findall(r"[a-z]+", line.lower().replace("'", "")))
    for canon, hints in HINT_WORDS.items():
        if words & hints:
            return canon
    return None


def unusual_headers(text: str) -> list[dict]:
    """Header-looking lines that an ATS won't recognize, with the standard name to use instead.
    Only flags ones we can map to a real section, so ALL-CAPS company names don't show up."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    found = []
    current = None  # the known section we're in right now
    for i, line in enumerate(lines):
        if i == 0:  # first line is your name
            continue
        if known := header_of(line):  # known headers are fine
            current = known
            continue
        if not _looks_like_header(line):
            continue
        canon = _guess_section(line)
        # "Tools:" inside Skills is just a sub-label, not a header the ATS needs to find
        if canon and canon != current:
            found.append({"header": line.strip(), "suggestion": STANDARD_NAME[canon]})
    return found


# ---------- weird characters ----------
# private-use area = icon fonts (Font Awesome phone/mail icons etc), plus emoji and dingbats
ICON_RE = re.compile("[\ue000-\uf8ff\U0001f000-\U0001faff\u2600-\u27bf\u2b50\u2b55\ufffd]")


def odd_characters(text: str) -> list[str]:
    return sorted(set(ICON_RE.findall(text)))


# ---------- looking at the actual file ----------
SCANNED_WORDS_PER_PAGE = 5  # a real resume page has hundreds of words, a scan has ~0
WORDS_PER_PAGE = 550  # rough guess for a typical resume font size, used when we can't count pages


def _empty_layout(file_type: str) -> dict:
    return {"file_type": file_type, "pages": None, "multi_column": False, "column_pages": [],
            "tables": 0, "images": 0, "text_boxes": 0, "scanned": False, "header_footer_contact": False}


# stuff single-column resumes right-align on the same line as a job title: dates, locations, GPA.
# text like this on the right side of a "gutter" doesn't make it a second column
RIGHT_ALIGNED_RE = re.compile(
    r"\b(?:19|20)\d{2}\b|\b(?:present|current|now|remote|jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|"
    r"nov|dec)[a-z]*\b|, ?[A-Z]{2}\b|\d\.\d", re.I)


def _line_gutter(words: list[dict], width: float) -> bool:
    """Does this page have an empty vertical strip down the middle with text on both sides?
    That's what a two-column (or sidebar) layout looks like. Single-column resumes have
    bullet lines running right through the middle, so they don't have one."""
    # group words into lines by their y position
    lines: dict[int, list[dict]] = {}
    for w in words:
        lines.setdefault(round(w["top"] / 3), []).append(w)
    if len(lines) < 8:  # too little text to say anything
        return False

    bins = 100  # split the page width into 100 strips and count how many lines touch each one
    touched = [0] * bins
    for line_words in lines.values():
        hit = set()
        for w in line_words:
            lo = max(0, int(w["x0"] / width * bins))
            hi = min(bins - 1, int(w["x1"] / width * bins))
            hit.update(range(lo, hi + 1))
        for b in hit:
            touched[b] += 1

    n = len(lines)
    # look for an almost-empty strip somewhere in the middle 20%-80% of the page
    for b in range(20, 81):
        if max(touched[b - 1:b + 2]) > 0.05 * n:
            continue
        cut = b / bins * width
        left = sum(1 for ws in lines.values() if any(w["x1"] < cut for w in ws))
        # right side has to be real text, not just the dates / locations lined up on the right margin
        right = 0
        for ws in lines.values():
            right_text = " ".join(w["text"] for w in ws if w["x0"] > cut)
            if right_text and not RIGHT_ALIGNED_RE.search(right_text):
                right += 1
        if left >= 0.25 * n and right >= 0.25 * n:
            return True
    return False


def _inspect_pdf(data: bytes) -> dict:
    import pdfplumber  # lazy, same as parsing.py

    layout = _empty_layout("pdf")
    words_total = 0
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        layout["pages"] = len(pdf.pages)
        for i, page in enumerate(pdf.pages, start=1):
            words = page.extract_words(x_tolerance=1.5)
            words_total += len(words)
            if _line_gutter(words, float(page.width)):
                layout["column_pages"].append(i)
            # only count real grids (2+ rows and 2+ columns), not a single ruled line
            for t in page.find_tables():
                rows = t.extract()
                if len(rows) >= 2 and max((len(r) for r in rows), default=0) >= 2:
                    layout["tables"] += 1
            layout["images"] += len(page.images)
    layout["multi_column"] = bool(layout["column_pages"])
    # pages but (almost) no words = a scanned image of a resume
    layout["scanned"] = layout["pages"] > 0 and words_total < SCANNED_WORDS_PER_PAGE * layout["pages"]
    return layout


W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _inspect_docx(data: bytes) -> dict:
    import docx  # python-docx

    layout = _empty_layout("docx")
    doc = docx.Document(io.BytesIO(data))
    body = doc.element.body
    layout["tables"] = len(doc.tables)
    # text boxes live in w:txbxContent and python-docx (and plenty of ATS parsers) skip them
    layout["text_boxes"] = len(body.findall(f".//{W_NS}txbxContent"))
    # section columns: <w:cols w:num="2"/>
    for sec in doc.sections:
        cols = sec._sectPr.find(f"{W_NS}cols")
        if cols is not None and int(cols.get(f"{W_NS}num", "1")) > 1:
            layout["multi_column"] = True
    layout["images"] = len(doc.inline_shapes)

    # contact info only in the page header/footer = some parsers never see it
    body_text = "\n".join(p.text for p in doc.paragraphs)
    hf_parts = [part for sec in doc.sections for part in (sec.header, sec.footer)]
    hf_text = "\n".join(p.text for part in hf_parts for p in part.paragraphs)
    body_has = EMAIL_RE.search(body_text) or _phone(body_text)
    hf_has = EMAIL_RE.search(hf_text) or _phone(hf_text)
    layout["header_footer_contact"] = bool(hf_has and not body_has)

    # Word saves the page count in docProps/app.xml. other tools often leave a stale template
    # value in there (python-docx says 1 page / 0 words no matter what), so only trust it when
    # the word count was filled in too. otherwise pages stays None and gets estimated later
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if "docProps/app.xml" in z.namelist():
            app = z.read("docProps/app.xml").decode("utf-8", "ignore")
            pages = re.search(r"<Pages>(\d+)</Pages>", app)
            words = re.search(r"<Words>(\d+)</Words>", app)
            if pages and words and int(pages.group(1)) > 0 and int(words.group(1)) > 0:
                layout["pages"] = int(pages.group(1))
    return layout


def inspect_file(source: str | Path | bytes, filename: str | None = None) -> dict | None:
    """Look at the resume FILE (not just its text) for layout stuff. Returns None for
    plain text files, since there's no layout to look at."""
    if isinstance(source, (str, Path)):
        filename = filename or Path(source).name
        data = Path(source).read_bytes()
    else:
        data = source
    ext = Path(filename or "").suffix.lower()
    if ext == ".pdf":
        return _inspect_pdf(data)
    if ext == ".docx":
        return _inspect_docx(data)
    return None


# ---------- the report ----------
STATUS_POINTS = {"pass": 1.0, "warn": 0.5, "fail": 0.0}  # "skip" doesn't count either way
SCANNED_MAX_SCORE = 20


def _check(id_: str, label: str, status: str, message: str) -> dict:
    return {"id": id_, "label": label, "status": status, "message": message}


def ats_report(text: str, layout: dict | None = None) -> dict:
    """The `ats` block of the report. layout comes from inspect_file(); None = pasted text."""
    contact = find_contact(text)
    checks = []

    # --- contact ---
    if contact["email"]:
        checks.append(_check("email", "Email", "pass", f"found {contact['email']}"))
    else:
        checks.append(_check("email", "Email", "fail", "no email address found - recruiters can't reach you"))
    if contact["phone"]:
        checks.append(_check("phone", "Phone", "pass", f"found {contact['phone']}"))
    else:
        checks.append(_check("phone", "Phone", "warn",
                             "no phone number found - most applications expect one"))
    links = [x for x in (contact["linkedin"], contact["github"], contact["website"]) if x]
    if contact["linkedin"] and (contact["github"] or contact["website"]):
        checks.append(_check("links", "Links", "pass", "found " + ", ".join(links)))
    elif links:
        missing = "a GitHub / portfolio link" if contact["linkedin"] else "your LinkedIn"
        checks.append(_check("links", "Links", "warn", f"found {', '.join(links)} - also add {missing}"))
    else:
        checks.append(_check("links", "Links", "warn",
                             "no LinkedIn or GitHub link - SWE recruiters almost always click these"))

    # --- section headers ---
    sections = [s for s in split_sections(text) if s != "header"]
    odd = unusual_headers(text)
    fixes = "; ".join(f'"{h["header"]}" -> "{h["suggestion"]}"' for h in odd)
    if not sections:
        checks.append(_check("headers", "Section headers", "fail",
                             "no standard section headers found (Experience, Education, Skills...) - "
                             "an ATS won't know where anything is" + (f", rename: {fixes}" if odd else "")))
    elif odd:
        checks.append(_check("headers", "Section headers", "warn",
                             f"non-standard headers an ATS may not recognize: {fixes}"))
    else:
        checks.append(_check("headers", "Section headers", "pass",
                             f"{len(sections)} standard sections found"))

    # --- length ---
    words = len(text.split())
    pages = layout["pages"] if layout and layout["pages"] else None
    estimated = pages is None
    if estimated:
        pages = max(1, -(-words // WORDS_PER_PAGE))  # ceil, rough guess from word count
    about = "about " if estimated else ""
    if pages <= 1:
        checks.append(_check("pages", "Length", "pass", f"{about}1 page"))
    elif pages == 2:
        checks.append(_check("pages", "Length", "pass",
                             f"{about}2 pages - fine with a few years of experience, otherwise aim for 1"))
    else:
        checks.append(_check("pages", "Length", "warn",
                             f"{about}{pages} pages - cut it to 1-2, recruiters won't read page 3"))

    # --- layout (only when we have the file) ---
    if layout is None:
        skip = "pasted text, upload the PDF/DOCX to check this"
        checks.append(_check("columns", "Single column", "skip", skip))
        checks.append(_check("tables", "No tables / text boxes", "skip", skip))
        checks.append(_check("readable", "Selectable text", "skip", skip))
    else:
        if layout["multi_column"]:
            where = f" (page {', '.join(map(str, layout['column_pages']))})" if layout["column_pages"] else ""
            checks.append(_check("columns", "Single column", "warn",
                                 f"looks like a multi-column layout{where} - ATS parsers read straight "
                                 "across the page and mix the columns together, use one column"))
        else:
            checks.append(_check("columns", "Single column", "pass", "single-column layout"))

        boxes = []
        if layout["tables"]:
            boxes.append(f"{layout['tables']} table{'s' if layout['tables'] > 1 else ''}")
        if layout["text_boxes"]:
            boxes.append(f"{layout['text_boxes']} text box{'es' if layout['text_boxes'] > 1 else ''}")
        if boxes:
            checks.append(_check("tables", "No tables / text boxes", "warn",
                                 f"found {' and '.join(boxes)} - ATS parsers scramble tables and often skip "
                                 "text boxes, use plain lines instead"))
        else:
            checks.append(_check("tables", "No tables / text boxes", "pass", "no tables or text boxes"))

        if layout["scanned"]:
            checks.append(_check("readable", "Selectable text", "fail",
                                 "this PDF has (almost) no selectable text - it's probably a scanned image, "
                                 "export it straight from Word / Google Docs / LaTeX instead"))
        else:
            checks.append(_check("readable", "Selectable text", "pass", "text can be selected and parsed"))

        if layout["header_footer_contact"]:
            checks.append(_check("header_footer", "Contact info in body", "warn",
                                 "your contact info is only in the Word page header/footer - "
                                 "some ATS skip those, move it into the main text"))
        if layout["images"]:
            n = layout["images"]
            checks.append(_check("images", "Images", "warn",
                                 f"{n} image{'s' if n > 1 else ''} found - ATS ignores images, so no text "
                                 "in pictures (and skip the headshot for US applications)"))

    # --- weird characters ---
    chars = odd_characters(text)
    if chars:
        checks.append(_check("characters", "Plain characters", "warn",
                             f"found icons / emoji / unreadable symbols ({' '.join(chars[:8])}) - they often "
                             "come out as garbage, use plain text like 'Email:'"))
    else:
        checks.append(_check("characters", "Plain characters", "pass", "no icons or odd symbols"))

    scored = [c for c in checks if c["status"] in STATUS_POINTS]
    score = round(100 * sum(STATUS_POINTS[c["status"]] for c in scored) / len(scored)) if scored else None
    if layout and layout["scanned"] and score is not None:
        # no text = the ATS sees a blank page, so the other passing checks don't really count
        score = min(score, SCANNED_MAX_SCORE)
    return {
        "score": score,
        "file_type": layout["file_type"] if layout else "text",
        "pages": pages,
        "pages_estimated": estimated,
        "contact": contact,
        "unusual_headers": odd,
        "layout": layout,
        "checks": checks,
        # fails first, then warnings, in check order
        "tips": [c["message"][0].upper() + c["message"][1:]
                 for status in ("fail", "warn") for c in checks if c["status"] == status],
    }
