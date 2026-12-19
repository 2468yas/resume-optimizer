# Roadmap

One feature at a time, each one tested before it ships. Check marks = done.

- [x] Embedding-based requirement-to-bullet matcher with weak spot detection
- [x] Resume parsing (PDF/DOCX/TXT), section detection, skill taxonomy with synonyms, TF-IDF keyword gap analysis, CLI
- [ ] FastAPI backend: `POST /analyze` (resume upload + job text), `GET /health`, request/response models
- [ ] GitHub Actions CI: run ruff + pytest on every push, badge in README
- [ ] Semantic scoring: plug `matcher.py` into the main report (lazy model load, combined keyword + semantic score)
- [ ] Bullet quality checker: strong action verbs, numbers/metrics, weak phrases ("responsible for", "helped with"), bullet length, tense consistency
- [ ] ATS format checks: contact info present, multi-column/table detection in PDFs, page count, unusual section headers
- [ ] Web frontend: upload resume + paste job, show the report
- [ ] Plotly charts: coverage by skill category, keyword coverage, section-by-section breakdown
- [ ] spaCy EntityRuler NER for skills + discovering unknown skills from noun phrases
- [ ] PyTorch bullet classifier (strong vs weak bullets) with a small labeled dataset and training script
- [ ] Role-specific bullet rewrite suggestions (template engine first, optional LLM hook)
- [ ] Compare one resume against multiple job postings and rank them
- [ ] Export report as HTML/PDF
- [ ] Eval set + metrics: precision/recall of skill extraction on labeled samples
- [ ] Dockerfile + docker-compose for one-command setup
- [ ] Deploy a live demo + demo GIF in README
