"""Chart data + Plotly figures for the report.

Three charts:
  1. skill coverage by category: for each kind of skill the posting asks for
     (languages, backend, ML / AI, systems / HPC...), how much of it your resume shows
  2. keyword coverage: the posting's most important keywords, green if you have them, red if not
  3. section by section: how many of the posting's skills / keywords each resume section
     mentions, plus bullet count + average bullet score on hover

The figures are plain Plotly JSON dicts ({"data": [...], "layout": {...}}), so the backend
doesn't need plotly at all to build them: the React app hands them to plotly.js, and the
CLI's --charts flag turns them into a standalone HTML page (that part lazy-imports plotly).
"""

from __future__ import annotations

from .keywords import term_counts
from .skills import extract_skills

# skills_db category -> what to call it on a chart
CATEGORY_LABELS = {
    "language": "Languages",
    "frontend": "Frontend",
    "backend": "Backend",
    "database": "Databases",
    "cloud": "Cloud",
    "devops": "DevOps",
    "data": "Data",
    "ml": "ML / AI",
    "systems": "Systems / HPC",
    "security": "Security",
    "practices": "Practices",
    "concepts": "Concepts",
    "tools": "Tools",
}
MAX_KEYWORD_BARS = 15  # more than this and the chart turns into a wall of text

# same colors as the web app (tailwind emerald / rose / sky / violet)
GREEN, RED, BLUE, PURPLE = "#10b981", "#f43f5e", "#0ea5e9", "#8b5cf6"
FONT = "Inter, system-ui, sans-serif"


def _label(category: str) -> str:
    return CATEGORY_LABELS.get(category, category.replace("_", " ").title())


# ---------- the numbers behind the charts ----------

def skill_category_coverage(matched: list[dict], missing: list[dict]) -> list[dict]:
    """One row per skill category the posting asks for, biggest category first.
    coverage is weighted by how often the posting mentions each skill, same as skills_coverage."""
    rows: dict[str, dict] = {}
    for skill, have in [(r, True) for r in matched] + [(r, False) for r in missing]:
        cat = rows.setdefault(skill["category"], {
            "category": skill["category"], "label": _label(skill["category"]),
            "job_mentions": 0, "matched_mentions": 0, "matched": [], "missing": [],
        })
        cat["job_mentions"] += skill["job_mentions"]
        if have:
            cat["matched_mentions"] += skill["job_mentions"]
            cat["matched"].append(skill["skill"])
        else:
            cat["missing"].append(skill["skill"])
    for cat in rows.values():
        cat["coverage"] = round(100 * cat["matched_mentions"] / cat["job_mentions"])
    return sorted(rows.values(), key=lambda c: (-c["job_mentions"], c["label"]))


def keyword_coverage(
    kw_matched: list[dict], kw_missing: list[dict], limit: int = MAX_KEYWORD_BARS,
) -> list[dict]:
    """The posting's top keywords (most important first), flagged on_resume or not."""
    rows = [{**r, "on_resume": True} for r in kw_matched] + [{**r, "on_resume": False} for r in kw_missing]
    rows.sort(key=lambda r: -r["importance"])
    return rows[:limit]


def section_breakdown(
    sections: dict[str, str], job_skills: list[str], keywords: list[str], bullets: list[dict],
) -> list[dict]:
    """For each resume section (in resume order): which of the posting's skills and keywords
    show up in it, how long it is, and how good its bullets are.
    Handy for spotting e.g. a skill that's only in the Skills list and never in a bullet."""
    wanted = set(job_skills)
    rows = []
    for name, text in sections.items():
        if name == "header":  # name + contact info, nothing to chart
            continue
        found_skills = sorted(s for s in extract_skills(text) if s in wanted)
        counts = term_counts(text)
        found_kw = [k for k in keywords if counts.get(k)]
        scores = [b["score"] for b in bullets if b["section"] == name]
        rows.append({
            "section": name,
            "label": name.title(),
            "words": len(text.split()),
            "bullets": len(scores),
            "bullet_score": round(sum(scores) / len(scores)) if scores else None,
            "skills": found_skills,
            "keywords": found_kw,
        })
    return rows


# ---------- plotly figures ----------

def _layout(title: str, n_rows: int, **extra) -> dict:
    # height grows with the number of bars so labels never get squished
    # no plotly title: the web app card / HTML page already puts the title above the chart
    layout = {
        "meta": {"title": title},
        "height": 110 + 30 * max(n_rows, 1),
        "margin": {"l": 130, "r": 30, "t": 35, "b": 45},
        "font": {"family": FONT, "size": 12, "color": "#334155"},
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
        # traceorder normal = legend in trace order (plotly flips it for stacked bars otherwise)
        "showlegend": True,
        "legend": {"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "xanchor": "left",
                   "traceorder": "normal"},
        "xaxis": {"gridcolor": "#e2e8f0", "zerolinecolor": "#cbd5e1"},
        # categories top to bottom in the same order as the data
        "yaxis": {"autorange": "reversed", "automargin": True},
    }
    layout.update(extra)
    return layout


def _count_axis(title: str, biggest: int) -> dict:
    # x axis for counts: small counts get whole-number ticks, no "2.5 mentions"
    axis = {"title": {"text": title}, "gridcolor": "#e2e8f0", "rangemode": "tozero"}
    if biggest <= 10:
        axis["dtick"] = 1
    return axis


def _names(items: list[str]) -> str:
    return ", ".join(items) if items else "none"


def skill_category_figure(rows: list[dict]) -> dict:
    # coverage % goes in the axis label ("Backend  83%"), text inside tiny bars gets unreadable
    labels = [f"{r['label']}  {r['coverage']}%" for r in rows]
    biggest = max((r["job_mentions"] for r in rows), default=0)
    xaxis = _count_axis("times the posting mentions these skills", biggest)
    # hover text: coverage % + which skills you have / don't have in that category
    hover = [f"{r['coverage']}% covered<br>have: {_names(r['matched'])}<br>missing: {_names(r['missing'])}"
             for r in rows]
    return {
        "data": [
            {"type": "bar", "orientation": "h", "name": "On your resume", "y": labels,
             "x": [r["matched_mentions"] for r in rows], "marker": {"color": GREEN},
             "hovertext": hover, "hoverinfo": "y+text"},
            {"type": "bar", "orientation": "h", "name": "Missing", "y": labels,
             "x": [r["job_mentions"] - r["matched_mentions"] for r in rows], "marker": {"color": RED},
             "hovertext": hover, "hoverinfo": "y+text"},
        ],
        "layout": _layout("Skill coverage by category", len(rows), barmode="stack", xaxis=xaxis),
    }


def keyword_figure(rows: list[dict]) -> dict:
    order = [r["keyword"] for r in rows]  # most important first
    traces = []
    for on_resume, name, color in [(True, "On your resume", GREEN), (False, "Missing", RED)]:
        part = [r for r in rows if r["on_resume"] == on_resume]
        traces.append({
            "type": "bar", "orientation": "h", "name": name, "y": [r["keyword"] for r in part],
            "x": [r["importance"] for r in part], "marker": {"color": color},
            "hovertext": [f"importance {r['importance']}, on your resume {r['resume_mentions']}x"
                          for r in part],
            "hoverinfo": "y+text",
        })
    return {
        "data": traces,
        "layout": _layout("Top keywords in the posting", len(rows),
                          xaxis={"title": {"text": "importance (TF-IDF weight)"}, "gridcolor": "#e2e8f0"},
                          yaxis={"autorange": "reversed", "automargin": True,
                                 "categoryorder": "array", "categoryarray": order}),
    }


def section_figure(rows: list[dict]) -> dict:
    labels = [r["label"] for r in rows]
    biggest = max((max(len(r["skills"]), len(r["keywords"])) for r in rows), default=0)
    hover = []
    for r in rows:
        bullets = f"{r['bullets']} bullets, avg score {r['bullet_score']}" if r["bullets"] else "no bullets"
        hover.append(f"{r['words']} words, {bullets}<br>skills: {_names(r['skills'])}"
                     f"<br>keywords: {_names(r['keywords'])}")
    return {
        "data": [
            {"type": "bar", "orientation": "h", "name": "Posting skills mentioned", "y": labels,
             "x": [len(r["skills"]) for r in rows], "marker": {"color": BLUE},
             "hovertext": hover, "hoverinfo": "y+text"},
            {"type": "bar", "orientation": "h", "name": "Posting keywords mentioned", "y": labels,
             "x": [len(r["keywords"]) for r in rows], "marker": {"color": PURPLE},
             "hovertext": hover, "hoverinfo": "y+text"},
        ],
        "layout": _layout("Section by section", 2 * len(rows), barmode="group",
                          xaxis=_count_axis("how many of the posting's skills / keywords", biggest)),
    }


def chart_report(
    sections: dict[str, str], matched: list[dict], missing: list[dict],
    kw_matched: list[dict], kw_missing: list[dict], bullets: list[dict],
) -> dict:
    """Everything the charts need: the raw rows (for anyone who wants to draw their own)
    plus ready-to-render Plotly figures. A chart with nothing to show is left out of figures."""
    categories = skill_category_coverage(matched, missing)
    keywords = keyword_coverage(kw_matched, kw_missing)
    job_skills = [r["skill"] for r in matched + missing]
    all_keywords = [r["keyword"] for r in kw_matched + kw_missing]
    per_section = section_breakdown(sections, job_skills, all_keywords, bullets)

    figures = []
    if categories:
        figures.append({"id": "skill_categories", "title": "Skill coverage by category",
                        "description": "Green = skills from the posting your resume shows, red = missing. "
                                       "Longer bar = the posting mentions that kind of skill more.",
                        "figure": skill_category_figure(categories)})
    if keywords:
        figures.append({"id": "keywords", "title": "Keyword coverage",
                        "description": "The posting's most important keywords (that aren't skills), "
                                       "most important at the top.",
                        "figure": keyword_figure(keywords)})
    if per_section:
        figures.append({"id": "sections", "title": "Section by section",
                        "description": "Which resume sections actually mention what the posting wants. "
                                       "Skills only in the Skills list are worth backing up in a bullet.",
                        "figure": section_figure(per_section)})
    return {"skill_categories": categories, "keywords": keywords, "sections": per_section, "figures": figures}


# ---------- standalone HTML (CLI --charts) ----------

def charts_html(charts: dict, title: str = "Resume vs job: charts") -> str:
    """One self-contained HTML page with every figure. Loads plotly.js from the CDN,
    so the file stays small. Needs the plotly python package (it's in requirements.txt)."""
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
    except ImportError as e:  # keep the import lazy so the API never needs plotly
        raise RuntimeError("the HTML export needs plotly: pip install plotly") from e

    parts = []
    for i, fig in enumerate(charts["figures"]):
        # go.Figure() also validates the dict, so a typo'd property fails loudly here
        div = pio.to_html(go.Figure(fig["figure"]), full_html=False,
                          include_plotlyjs="cdn" if i == 0 else False, config={"displayModeBar": False})
        parts.append(f"<section><h2>{fig['title']}</h2><p>{fig['description']}</p>{div}</section>")
    body = "\n".join(parts) or "<p>Nothing to chart: the posting has no skills or keywords we know.</p>"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: {FONT}; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #0f172a; }}
  section {{ margin-bottom: 2.5rem; }}
  h2 {{ margin-bottom: 0.25rem; }}
  p {{ color: #64748b; margin-top: 0; }}
</style>
</head>
<body>
<h1>{title}</h1>
{body}
</body>
</html>
"""
