# Resume Optimizer

[![CI](https://github.com/2468yas/resume-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/2468yas/resume-optimizer/actions/workflows/ci.yml)

An NLP tool that compares your resume against a job posting and tells you exactly what's missing: skills, keywords, wording, and sections. Built to beat the "did an ATS even read my resume" problem.

## What it does right now

- **Parses resumes** from PDF, DOCX, or plain text and splits them into sections (education, experience, projects, skills...)
- **Extracts skills** with a rule-based NER over a ~130-skill taxonomy covering backend, frontend, ML/AI, data, and systems/HPC work, with synonym handling (`Postgres` = `PostgreSQL`, `k8s` = `Kubernetes`, `JS` = `JavaScript`) and smart boundaries so `Java` doesn't match `JavaScript` and `Go` doesn't match "go"
- **Finds missing keywords** with TF-IDF over the job posting, so the terms the posting keeps repeating (like "payments" or "low latency") float to the top
- **Flags wording mismatches**: if the posting says "REST APIs" and you wrote "RESTful", it tells you to use their wording
- **Scores coverage** (skills + keywords, weighted by how much the posting cares) and gives concrete suggestions
- **REST API** (FastAPI): upload a resume (PDF/DOCX/TXT) or paste it as text, send the job posting, get the full report back as JSON. Interactive docs at `/docs`
- **Semantic scoring** (opt-in with `--semantic` / `semantic=true`): sentence embeddings match each job requirement to the resume bullet that means the closest thing, so "built payment APIs" still counts for "experience with backend services" even with zero shared keywords. Requirements nothing on your resume covers show up as weak spots (and as suggestions), and the overall score becomes 70% keyword-based + 30% semantic. The model loads lazily on first use and is cached after, and if it can't load (offline, no torch) you still get the normal report plus a note saying why
- **Role presets**: figures out what kind of SWE role a posting is for (backend, frontend, full-stack, ML/AI, data, or systems/HPC) with a confidence %, and lists skills that role usually expects that neither the posting nor your resume mention (postings leave stuff out, the next one probably won't). Auto-detected by default, or force one with `--role ml` / `role=ml`. Falls back to "General SWE" basics when a posting is too vague to tell. Doesn't change the score, it's extra context
- **Bullet quality checker**: grades every bullet under Experience / Projects / Leadership (0-100) the way a recruiter skims them: does it open with a strong action verb (`Built`, `Fine-tuned`, `Parallelized`) or a weak one (`Helped`, `Worked on`, `Responsible for`), does it have a number in it, any vague filler (`various`, `etc`, `familiar with`, `utilized`), is it too short or too long, is the tense right (past roles in past tense, no mixing inside a role, current roles can be present tense), any `I` / `my` / `we`, and are you starting 3+ bullets with the same verb. The "add a number" tip is role-aware (p99 latency for backend, F1 for ML, GFLOPS / speedup for HPC...). Handles PDF line wraps and resumes whose bullet symbols got lost. Shows up in every report, or run it alone with `--bullets` / `POST /bullets` (no job posting needed). Doesn't change the match score
- **ATS format checks**: the stuff that gets a resume tossed before a human sees it. Contact info (email, phone, LinkedIn / GitHub / portfolio), cute section headers an ATS won't recognize (`WHERE I'VE WORKED` -> rename to `Experience`, `My Toolbox:` -> `Skills`), page count, and icons / emoji that come out as garbage. Upload the actual PDF or DOCX and it also looks at the layout: multi-column / sidebar templates (it finds the empty vertical strip between columns, and doesn't get fooled by right-aligned dates), tables, Word text boxes, contact info hidden in the Word page header, images, and scanned PDFs with no selectable text. Each check is pass / warn / fail with a fix, rolled up into a 0-100 ATS score. Shows up in every report (hard fails go to the top of the suggestions), or run it alone with `--ats` / `POST /ats`. Doesn't change the match score
- **Web app** (React + Vite + TypeScript + Tailwind, in `frontend/`): drop in a PDF / DOCX / TXT resume or paste it, paste a job posting, pick a role (or let it auto-detect), optionally turn on semantic matching, and get the whole report on one page: score tiles, detected role + what that role usually wants, suggestions, missing / matched skills (with "reword" flags), missing keywords, every bullet graded (worst first) and the ATS checklist. No resume handy? One click loads the fake sample resume, and there's a sample posting for each role (Backend, Frontend, Full-Stack, ML / AI, Data, Systems / HPC). Shows a warning if the API isn't running
- **CI** (GitHub Actions): every push and PR runs `ruff check` + the pytest suite on Python 3.11, 3.12 and 3.13, plus a frontend job that runs the vitest unit tests and type-checks + builds the React app

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# compare a resume to a job posting
python -m backend.app.cli eval/samples/sample_resume.txt eval/samples/sample_job.txt

# raw JSON report
python -m backend.app.cli my_resume.pdf job.txt --json

# + semantic scoring (downloads all-MiniLM-L6-v2, ~90 MB, the first time)
python -m backend.app.cli my_resume.pdf job.txt --semantic

# try it against a different kind of role (sample postings for all six live in eval/samples/jobs/)
python -m backend.app.cli eval/samples/sample_resume.txt eval/samples/jobs/ml.txt
python -m backend.app.cli my_resume.pdf job.txt --role systems   # force a role instead of detecting it
python -m backend.app.cli --list-roles

# just grade the bullets, no job posting needed (--role only changes the metric ideas)
python -m backend.app.cli eval/samples/weak_bullets_resume.txt --bullets
python -m backend.app.cli my_resume.pdf --bullets --role ml --json

# just the ATS format checks, no job posting needed (use the real PDF/DOCX to get the layout checks)
python -m backend.app.cli eval/samples/two_column_resume.pdf --ats
python -m backend.app.cli eval/samples/ats_problems_resume.txt --ats --json
```

### Run the web app

Two terminals, one for the API and one for the frontend:

```bash
# 1) the API
uvicorn backend.app.main:app --reload

# 2) the frontend (needs Node 20+)
cd frontend
npm install
npm run dev        # http://localhost:5173
```

Then click "Use the sample resume" + one of the sample postings and hit Analyze, or upload your own. The frontend talks to `http://localhost:8000` by default; copy `frontend/.env.example` to `frontend/.env` and change `VITE_API_URL` to point it somewhere else. `npm run build` type-checks and builds a static site into `frontend/dist/`, `npm test` runs the unit tests.

### Run the API

```bash
uvicorn backend.app.main:app --reload
# docs: http://localhost:8000/docs
```

| Method | Path | What it takes |
|---|---|---|
| `GET` | `/health` | nothing, returns `{"status": "ok", "version": ...}` |
| `POST` | `/analyze` | multipart form: `resume` file (or `resume_text`), `job_text`, optional `top_k`, `semantic`, `role` |
| `POST` | `/analyze/text` | JSON: `{"resume_text": ..., "job_text": ..., "top_k": 25, "semantic": false, "role": "auto"}` |
| `GET` | `/roles` | nothing, returns the six role presets (id, label, description, skills, sample posting) |
| `POST` | `/roles/detect` | JSON: `{"job_text": ...}`, returns the best-guess role, confidence and every role's share |
| `POST` | `/bullets` | JSON: `{"resume_text": ..., "role": "general"}`, returns just the bullet quality report |
| `POST` | `/ats` | multipart form: `resume` file (or `resume_text`), returns just the ATS format report |
| `GET` | `/samples` | nothing, returns the fake demo resume + one sample posting per role (`{resume, jobs: [{role, label, text}]}`), what the web app's "try a sample" buttons load |

`role` is `auto` (default, detect it from the posting) or one of `backend`, `frontend`, `fullstack`, `ml`, `data`, `systems`; anything else is a `422`. Every report has a `role` block: `id`, `label`, `auto_detected`, `confidence`, `candidates` (all roles ranked), `core_skills_on_resume`, and `common_skills_missing`.

Every report also has a `bullets` block: `score` (average, 0-100), `total`, `strong_starts`, `with_metrics`, `tense` (`past` / `present` / `mixed`), `metric_ideas`, `overused_verbs`, `tips` (biggest problem first), and `bullets`: each one with its `text`, `section`, `entry` (the job / project it's under), `score`, `verb_strength` (`strong` / `ok` / `weak` / `none`), `tense`, `has_metric`, `words`, and `issues` (`code` + `message`). Issue codes: `weak_phrase`, `weak_verb`, `no_verb`, `no_metric`, `too_short`, `too_long`, `tense`, `pronoun`. On `/bullets`, `role` is `general` (default) or one of the six role ids; `auto` is treated as `general` since there's no posting to detect from.

Every report also has an `ats` block: `score` (0-100, pass = 1, warn = 0.5, fail = 0, skipped checks don't count, capped at 20 for a scanned PDF), `file_type` (`pdf` / `docx` / `text`), `pages` + `pages_estimated` (from the file when it says, otherwise guessed from the word count), `contact` (`email`, `phone`, `linkedin`, `github`, `website`, `location`, each `null` if missing), `unusual_headers` (`header` + the standard `suggestion`), `layout` (what was found in the file: `multi_column`, `column_pages`, `tables`, `text_boxes`, `images`, `scanned`, `header_footer_contact`; `null` for pasted text), `checks` (each with `id`, `label`, `status` = `pass` / `warn` / `fail` / `skip`, and `message`) and `tips` (fails first). Check ids: `email`, `phone`, `links`, `headers`, `pages`, `columns`, `tables`, `readable`, `characters`, plus `header_footer` and `images` when they apply. The layout checks (`columns`, `tables`, `readable`) come back as `skip` when the resume was pasted as text.

```bash
curl -F resume=@eval/samples/two_column_resume.pdf http://localhost:8000/ats
```

```bash
curl -F resume=@eval/samples/sample_resume.txt \
     -F job_text="$(cat eval/samples/sample_job.txt)" \
     http://localhost:8000/analyze
```

With `semantic` on, the response gets a `semantic` block (`score`, `covered`/`total` requirements, every requirement's best-matching bullet, and `weak_spots`), and `scores` shows `keyword_overall`, `semantic_match` and the blended `overall`. It's off by default because the first semantic request has to load the model (a few seconds); after that it's reused.

```bash
curl -s http://localhost:8000/analyze/text -H 'Content-Type: application/json' \
     -d "$(jq -n --rawfile r eval/samples/sample_resume.txt --rawfile j eval/samples/sample_job.txt \
           '{resume_text: $r, job_text: $j, semantic: true}')"
```

Bad uploads get clear errors instead of a crash: unsupported file type -> `415`, file over 5 MB -> `413`, empty/unreadable resume -> `422`. CORS is open for the Vite dev server (`localhost:5173`) so the React frontend can call it.

Sample CLI output:

```
=== RESUME vs JOB ===
overall          [######--------------] 32%
skills coverage  [##########----------] 48%
keyword coverage [##------------------] 8%
role             Backend (detected, 67% sure)
  Backend roles usually also want: System Design, Microservices, Message Queues, gRPC, Spring Boot, Django

skills you have that they want (9):
  + Python (job 2x, you 2x)
  + PostgreSQL (job 1x, you 2x)  <- different wording
  ...
skills they want that you don't show (8):
  - Distributed Systems (job 2x)
  - Observability (job 2x)
  - Kubernetes (job 2x)
  ...
missing keywords (most important first):
  - backend  (weight 0.98)
  - payment  (weight 0.979)
  - low latency  (weight 0.594)
```

## Project layout

```
backend/app/
  parsing.py     PDF / DOCX / TXT -> clean text
  sections.py    split text into resume sections
  skills_db.py   skill taxonomy + aliases (synonyms)
  skills.py      skill extractor (rule-based NER)
  keywords.py    TF-IDF keyword extraction from job postings
  analyzer.py    puts it all together into one report (+ optional semantic blend)
  schemas.py     API request/response models (pydantic)
  main.py        FastAPI app (/health, /analyze, /analyze/text)
  matcher.py     embedding-based requirement <-> bullet matching (lazy model load)
  roles.py       role presets (backend, frontend, full-stack, ML/AI, data, systems/HPC) + role detection
  bullets.py     bullet quality checker (action verbs, metrics, weak phrases, length, tense, pronouns)
  ats.py         ATS format checks (contact info, section headers, pages, columns, tables, text boxes, icons)
  samples.py     fake demo resume + sample postings for GET /samples
  cli.py         terminal interface
.github/workflows/ci.yml   CI: ruff + pytest on every push / PR, plus the frontend build + vitest
frontend/        React + Vite + TypeScript + Tailwind web app
  src/App.tsx              the page: form on the left, report on the right
  src/components/          InputForm (resume upload/paste, job, role, semantic), Report (all the cards), ui bits
  src/api.ts               fetch wrapper for the API (+ builds the /analyze form)
  src/types.ts             TS copies of the API models (tests/test_frontend.py checks they match schemas.py)
  src/format.ts            score colors, input validation and other small helpers (unit tested in format.test.ts)
experiments/     side experiments (TF-IDF vs embeddings)
eval/samples/    fake resumes + job posting for demos/tests (weak_bullets_resume.txt = every bullet mistake,
                 ats_problems_resume.txt = every ATS format mistake, two_column_resume.pdf = sidebar template)
eval/make_sample_pdfs.py   rebuilds the sample PDF (fpdf2)
eval/samples/jobs/  fake postings for each role: backend, frontend, fullstack, ml, data, systems
tests/           pytest suite (conftest.py has a fake embedding model so tests never load torch;
                 test_ats.py builds its PDFs / DOCX files on the fly; test_frontend.py checks /samples
                 and that frontend/src/types.ts still matches schemas.py)
```

Put your own real resume in `eval/private/` (it's gitignored).

## Tests + lint

```bash
ruff check .        # lint (rules pinned in pyproject.toml)
ruff check . --fix  # auto-fix import order etc.
python -m pytest -q

cd frontend && npm test && npm run build   # frontend unit tests + type-check + build
```

CI runs the exact same commands on every push and pull request (see the badge up top). It installs CPU-only torch so the run stays fast, and no test ever downloads the embedding model: the semantic tests swap in a tiny bag-of-words fake (`tests/conftest.py`).

## Roadmap

See [ROADMAP.md](ROADMAP.md). New features land regularly.
