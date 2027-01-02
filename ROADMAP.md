# Roadmap

One feature at a time, each one tested before it ships. Check marks = done.

- [x] Embedding-based requirement-to-bullet matcher with weak spot detection
- [x] Resume parsing (PDF/DOCX/TXT), section detection, skill taxonomy with synonyms, TF-IDF keyword gap analysis, CLI
- [x] FastAPI backend: `POST /analyze` (resume upload + job text), `GET /health`, request/response models
- [x] GitHub Actions CI: run ruff + pytest on every push, badge in README
- [x] Semantic scoring: plug `matcher.py` into the main report (lazy model load, combined keyword + semantic score)
- [x] Role presets: sample postings + extra skills for backend, frontend, full-stack, ML/AI, data, and systems/HPC roles; auto-detect the role from a posting
- [x] Bullet quality checker: strong action verbs, numbers/metrics, weak phrases ("responsible for", "helped with"), bullet length, tense consistency
- [x] ATS format checks: contact info present, multi-column/table detection in PDFs, page count, unusual section headers
- [x] Web frontend (React + Vite + TypeScript + Tailwind in `frontend/`): upload resume + paste job, call the API, show the report
- [x] Plotly charts: coverage by skill category, keyword coverage, section-by-section breakdown
- [x] spaCy EntityRuler NER for skills + discovering unknown skills from noun phrases
- [x] Make the spaCy NER the main skill extractor + "add to skill list" for discovered skills (save them to a local taxonomy file, pick a category), and catch lowercase tool names (gdb, perf, dbt-style)
- [x] PyTorch bullet classifier (strong vs weak bullets) with a small labeled dataset and training script
- [x] Bullet classifier in the web app + full report: strong / weak badge and "the rules disagree" flag on every bullet, blend P(strong) into the bullet score, grow the labeled set (more borderline bullets per role)
- [x] Role-specific bullet rewrite suggestions (template engine first, optional LLM hook)
- [x] LLM rewrites in the web app: "ask the LLM" button per bullet (only shown when the server has an LLM set up), side-by-side with the template version, plus an eval of LLM vs template rewrites on the labeled set
- [ ] Compare one resume against multiple job postings and rank them
- [ ] Export report as HTML/PDF
- [ ] Eval set + metrics: precision/recall of skill extraction on labeled samples
- [ ] Dockerfile + docker-compose for one-command setup
- [ ] Deploy a live demo + demo GIF in README
