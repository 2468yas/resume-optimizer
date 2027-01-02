# Resume Optimizer

[![CI](https://github.com/2468yas/resume-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/2468yas/resume-optimizer/actions/workflows/ci.yml)

An NLP tool that compares your resume against a job posting and tells you exactly what's missing: skills, keywords, wording, and sections. Built to beat the "did an ATS even read my resume" problem.

## What it does right now

- **Parses resumes** from PDF, DOCX, or plain text and splits them into sections (education, experience, projects, skills...)
- **Extracts skills** with spaCy: every skill in a ~130-skill taxonomy (backend, frontend, ML/AI, data, systems/HPC) plus every skill you added yourself becomes an `EntityRuler` pattern, with synonym handling (`Postgres` = `PostgreSQL`, `k8s` = `Kubernetes`, `JS` = `JavaScript`) and smart boundaries so `Java` doesn't match `JavaScript` and `Go` doesn't match "go". If spaCy isn't installed it falls back to the original regex extractor (same results on every sample, a test checks that); `skills.engine` in the report says which one ran
- **Finds missing keywords** with TF-IDF over the job posting, so the terms the posting keeps repeating (like "payments" or "low latency") float to the top
- **Flags wording mismatches**: if the posting says "REST APIs" and you wrote "RESTful", it tells you to use their wording
- **Scores coverage** (skills + keywords, weighted by how much the posting cares) and gives concrete suggestions
- **REST API** (FastAPI): upload a resume (PDF/DOCX/TXT) or paste it as text, send the job posting, get the full report back as JSON. Interactive docs at `/docs`
- **Semantic scoring** (opt-in with `--semantic` / `semantic=true`): sentence embeddings match each job requirement to the resume bullet that means the closest thing, so "built payment APIs" still counts for "experience with backend services" even with zero shared keywords. Requirements nothing on your resume covers show up as weak spots (and as suggestions), and the overall score becomes 70% keyword-based + 30% semantic. The model loads lazily on first use and is cached after, and if it can't load (offline, no torch) you still get the normal report plus a note saying why
- **Role presets**: figures out what kind of SWE role a posting is for (backend, frontend, full-stack, ML/AI, data, or systems/HPC) with a confidence %, and lists skills that role usually expects that neither the posting nor your resume mention (postings leave stuff out, the next one probably won't). Auto-detected by default, or force one with `--role ml` / `role=ml`. Falls back to "General SWE" basics when a posting is too vague to tell. Doesn't change the score, it's extra context
- **Bullet quality checker**: grades every bullet under Experience / Projects / Leadership (0-100) the way a recruiter skims them: does it open with a strong action verb (`Built`, `Fine-tuned`, `Parallelized`) or a weak one (`Helped`, `Worked on`, `Responsible for`), does it have a number in it, any vague filler (`various`, `etc`, `familiar with`, `utilized`), is it too short or too long, is the tense right (past roles in past tense, no mixing inside a role, current roles can be present tense), any `I` / `my` / `we`, and are you starting 3+ bullets with the same verb. The "add a number" tip is role-aware (p99 latency for backend, F1 for ML, GFLOPS / speedup for HPC...). Handles PDF line wraps and resumes whose bullet symbols got lost. Shows up in every report, or run it alone with `--bullets` / `POST /bullets` (no job posting needed). Each bullet's score is the rule score blended with the PyTorch classifier below (60% rules + 40% classifier). Doesn't change the match score
- **PyTorch bullet classifier**: a second opinion on every bullet, learned instead of hand-written. A tiny net (hashed words + word pairs + a few hints from the rule checker -> `EmbeddingBag` -> 2-layer MLP -> P(strong)) trained on `eval/samples/bullets_labeled.csv`: 320 fake bullets hand-labeled strong / weak, about 50 for each role type (backend, frontend, full-stack, ML/AI, data, systems/HPC) plus general ones (clubs, tutoring, hackathons). The point is the bullets the rules can't catch: `Built 4 microservices in Go and deployed them to Kubernetes` opens with a strong verb and has a number, so the rule checker gives it 100, but it never says what changed, and the classifier calls it weak. The set leans on borderline cases for every role: weak bullets with a strong verb and a number but no result (`Trained 5 CNN models on CIFAR-10 using PyTorch`, `Wrote 30 SQL queries for the marketing team`), and strong bullets whose result is in words instead of a number (`Added idempotency keys to the payments API so client retries can no longer charge a card twice`). On 5-fold cross-validation (every bullet predicted by a model that never saw it) it gets **94.7% accuracy vs 77.5% for the rules**, and it flags the bullets where the two disagree. It trains in about a second on a CPU: `python -m backend.app.train_classifier` prints the cross-validation numbers (overall, per role, the rules' numbers next to it, every mistake) and saves the model to `models/bullet_classifier.pt` (gitignored); without a saved model it just trains one the first time it's needed. Add your own labeled bullets with `--data eval/private/my_bullets.csv`. It's part of every report now: each bullet gets a **strong / weak badge** with P(strong), a **"rules disagree" flag** when the classifier and the rule checker don't see it the same way (with what that usually means), and its bullet score becomes 60% rules + 40% classifier (the rules-only number stays in `rule_score`). If bullets pass every rule but still read weak, that becomes a tip too. Turn it off with `--no-classify` / `classify=false`. Or run it alone with `--classify` / `POST /bullets/classify`. torch loads lazily, so nothing else gets slower; without torch the report just falls back to rules-only bullet scores and says why (`/bullets/classify` gives a clear "pip install torch" `503`). Doesn't change the match score
- **Bullet rewrite suggestions**: every bullet with a problem gets a suggested better version, not just a list of what's wrong. Plain templates, no ML, instant: weak openers turn into a real verb (`Responsible for the development of a REST API` -> `Developed a REST API`, `Helped with training models` -> `Trained models`, `Used Python to build a scraper` -> `Built a scraper with Python`, `I was involved in a website redesign` -> `Redesigned the website`), `I` / `we` / `successfully` / `etc.` get dropped, `various` / `many` become `[N]`, the tense gets fixed (past roles = past tense, current roles follow whatever that role mostly uses, and `... and cut` moves with it), long bullets lose their trailing `which ...` clause, and a bullet with no number gets a result placeholder picked from what it's about, falling back on the role: `cutting p99 latency by [X]%` (APIs / services), `cutting page load time by [X]%` (UI), `improving [accuracy / F1] from [X] to [Y]` (models), `processing [N] GB a day` (pipelines), `used by [N] people each week` (dashboards), `reaching a [X]x speedup on [N] cores` (HPC), `raising test coverage from [X]% to [Y]%` (tests). **It never makes up a number**: everything you need to fill in is a `[placeholder]`, and a test runs every weak bullet in the labeled set through it to check that no new number appears and no rewrite scores lower than the original. It stays honest about your part too: `Worked on X` / `Helped with X` rewrites come with a "double-check this matches your part" note, and vague ones become `Contributed to ...` instead of `Led ...`. Each suggestion also lists what changed, 3 other verbs that fit the role, and the rules-only score once the brackets are filled in (on the labeled set the weak bullets go up 20+ points on average). It's in every report (and `/bullets`), in the web app as a **"Try:" box** under each weak bullet with the placeholders highlighted and a copy button, or run it alone with `--rewrite` / `POST /bullets/rewrite`. **Optional LLM hook**: set `RESUME_OPTIMIZER_LLM_URL` to any OpenAI-compatible chat API (Ollama, llama.cpp server, vLLM, OpenAI...) and `--rewrite --llm` / `use_llm: true` asks it to improve on the template. Whatever comes back goes through the same guard (one line, not too long, no number that wasn't in your bullet); anything that fails it, or any error, falls back to the template. Doesn't change the match score
- **"Ask the LLM" in the web app + an LLM vs template eval**: when the server has an LLM set up, every "Try:" box gets an **ask the LLM** button (hidden otherwise, `GET /llm` tells the app). Click it and the LLM's version shows up **side by side with the template one**, each with its score and a copy button, plus a line saying which one the rule checks like better. One bullet per click (`POST /bullets/rewrite/llm`), so you only wait for the bullets you care about. Same guard as above, and if the LLM's answer gets thrown out you see why ("the LLM added a number that isn't in your bullet") next to the template. Only the model name is ever sent to the browser, never the URL or key. To see if the LLM is actually worth it, `python -m backend.app.rewrite_eval` rewrites every weak bullet in the labeled set both ways and scores them: rule score after (placeholders filled in), the classifier's P(strong), placeholders and words per rewrite, rewrites that **dropped a skill** the original named or **added one it didn't** (= made up), how often the guard threw the LLM out and why, a head-to-head count per bullet and a per-role breakdown. With no LLM set up it still gives the template baseline (172 weak bullets: rule score 67.5 -> 96.9, never adds a skill). `--role`, `--limit`, `--out table.md`, `--json`
- **ATS format checks**: the stuff that gets a resume tossed before a human sees it. Contact info (email, phone, LinkedIn / GitHub / portfolio), cute section headers an ATS won't recognize (`WHERE I'VE WORKED` -> rename to `Experience`, `My Toolbox:` -> `Skills`), page count, and icons / emoji that come out as garbage. Upload the actual PDF or DOCX and it also looks at the layout: multi-column / sidebar templates (it finds the empty vertical strip between columns, and doesn't get fooled by right-aligned dates), tables, Word text boxes, contact info hidden in the Word page header, images, and scanned PDFs with no selectable text. Each check is pass / warn / fail with a fix, rolled up into a 0-100 ATS score. Shows up in every report (hard fails go to the top of the suggestions), or run it alone with `--ats` / `POST /ats`. Doesn't change the match score
- **Charts** (Plotly): three charts in every report. *Skill coverage by category* stacks what the posting asks for per kind of skill (Languages, Backend, Frontend, ML / AI, Data, Systems / HPC, DevOps...) into green = on your resume vs red = missing, weighted by how often the posting mentions each skill, so you see at a glance that e.g. an ML posting is 80% ML skills and you show none of them. *Keyword coverage* is the posting's top 15 non-skill keywords by importance, green if you have them. *Section by section* shows how many of the posting's skills / keywords each resume section mentions (hover for word count, bullet count and average bullet score), which catches skills that only sit in your Skills list and never show up in a bullet. The backend builds plain Plotly JSON, the web app draws it with plotly.js (lazy-loaded, so the page doesn't get slower), and the CLI can save all three as a standalone web page with `--charts charts.html`. The plain terminal report also gets a text version of the category chart. Doesn't change the score
- **Skill NER with spaCy + discovering skills we don't know yet**: every skill and alias in the taxonomy is also loaded into a spaCy `EntityRuler`, so spaCy tags them as `SKILL` entities (it agrees with the regex extractor on every sample, a test checks that). On top of that it looks for tools the taxonomy has never heard of, like `Temporal`, `DuckDB`, `vLLM` or `eBPF`, using three clues: sitting in a list next to known skills (`Go, Temporal, and Redis`), coming right after a cue like "experience with" / "using" / "such as", or just looking like a tool name (`ClickHouse`, `tRPC`, `Socket.IO`, `YOLOv8`). It also catches lowercase tool names like `gdb`, `perf`, `jq`, `pnpm`, `wandb` or `k6`, which look a lot like normal English words, so those only count as a whole list item or right after a cue ("debugging tools like gdb and perf"), and only if the word itself looks like a tool (no vowels or a digit, or short with no English ending, and not on a list of common words like "build", "metrics", "context"). Names, cities, schools, companies, job titles, dates and bullet-starting verbs are filtered out. Every report gets a `discovered` block: the posting's unknown tools (with a check for whether your resume has them, plus why each one looks like a skill) and the ones only your resume has, and the missing ones show up as a suggestion. Works with plain `spacy.blank("en")`; if you also install spaCy's small English model (`python -m spacy download en_core_web_sm`) it adds real noun chunks + filters out dates and numbers. Run it alone on any file with `--skills` / `POST /skills/extract`. Doesn't change the score (it's a smart guess, not a fact)... until you add it:
- **Your own skill list**: hit `+` on any discovered tool in the web app (or `--add-skill gdb --category systems` in the CLI, or `POST /skills/custom`), pick a category (it guesses from the role: a tool in an ML posting starts as ML / AI), and the report re-runs with it as a real skill: it shows up in matched / missing skills, the score and the category chart, and stops showing up as "discovered". Optional aliases work like the built-in synonyms (`--alias memcheck`). Your skills are saved in `custom_skills.json` in the repo folder (gitignored, set `RESUME_OPTIMIZER_CUSTOM_SKILLS` to keep it somewhere else) and the spaCy pipeline rebuilds itself when the list changes. Plain capitalized names like `Temporal` or `Ray` only match with the capital letter, since "temporal" and "ray" are normal words too. Names that are already known (built in or added, any casing, aliases included) are rejected. Set `RESUME_OPTIMIZER_SKILL_EDITS=off` on a shared server to make the list read-only
- **Web app** (React + Vite + TypeScript + Tailwind, in `frontend/`): drop in a PDF / DOCX / TXT resume or paste it, paste a job posting, pick a role (or let it auto-detect), optionally turn on semantic matching, and get the whole report on one page: score tiles, detected role + what that role usually wants, suggestions, the three Plotly charts (tabs to switch, hover for details), missing / matched skills (with "reword" flags), other tools the posting mentions that aren't in the skill list (hover for why, `+` to add one to your skill list and re-run), missing keywords, every bullet graded (worst first, each with a strong / weak classifier badge, a "rules disagree" flag you can filter on, and a "Try:" rewrite with the placeholders highlighted + a copy button) and the ATS checklist, plus an "ask the LLM" button for a side-by-side LLM version when the server has one). No resume handy? One click loads the fake sample resume, and there's a sample posting for each role (Backend, Frontend, Full-Stack, ML / AI, Data, Systems / HPC). Shows a warning if the API isn't running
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

# the full report and --bullets include the classifier's verdict per bullet; skip it with --no-classify
python -m backend.app.cli eval/samples/weak_bullets_resume.txt --bullets --no-classify

# suggested rewrites for every weak bullet ([brackets] = fill in the real info); --role picks verbs + result ideas
python -m backend.app.cli eval/samples/weak_bullets_resume.txt --rewrite --role data
python -m backend.app.cli my_resume.pdf --rewrite --json

# same, but let an LLM improve on the templates (any OpenAI-compatible API, e.g. a local Ollama)
RESUME_OPTIMIZER_LLM_URL=http://localhost:11434/v1 RESUME_OPTIMIZER_LLM_MODEL=llama3.2 \
    python -m backend.app.cli my_resume.pdf --rewrite --llm

# is the LLM better than the templates? scores both on the weak bullets in the labeled set
python -m backend.app.rewrite_eval                          # template baseline if no LLM is set up
RESUME_OPTIMIZER_LLM_URL=http://localhost:11434/v1 python -m backend.app.rewrite_eval --limit 40 --out eval/private/llm_eval.md
python -m backend.app.rewrite_eval --role systems --json    # every bullet, both versions, all the numbers

# just the PyTorch strong / weak verdict on every bullet, weakest first (flags where it disagrees with the rules)
python -m backend.app.cli eval/samples/weak_bullets_resume.txt --classify
python -m backend.app.cli my_resume.pdf --classify --json

# retrain the classifier: cross-validation numbers vs the rule checker, then saves models/bullet_classifier.pt
python -m backend.app.train_classifier
python -m backend.app.train_classifier --folds 10 --no-save                 # just the numbers
python -m backend.app.train_classifier --data eval/samples/bullets_labeled.csv --data eval/private/my_bullets.csv

# just the ATS format checks, no job posting needed (use the real PDF/DOCX to get the layout checks)
python -m backend.app.cli eval/samples/two_column_resume.pdf --ats
python -m backend.app.cli eval/samples/ats_problems_resume.txt --ats --json

# save the Plotly charts (skill categories, keywords, sections) as a web page, then open it in a browser
python -m backend.app.cli eval/samples/sample_resume.txt eval/samples/jobs/systems.txt --charts charts.html

# spaCy skill NER on any one file: the known skills it tagged + tools it thinks are skills but we don't know
python -m backend.app.cli eval/samples/jobs/ml.txt --skills
python -m spacy download en_core_web_sm   # optional: real noun chunks for the discovery part

# add tools it discovered to your own skill list so they get scored from now on
python -m backend.app.cli --add-skill Temporal --category backend
python -m backend.app.cli --add-skill gdb --category systems --alias GDB
python -m backend.app.cli --my-skills          # list them (--json works too)
python -m backend.app.cli --remove-skill Temporal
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

Then click "Use the sample resume" + one of the sample postings and hit Analyze, or upload your own. Want the "ask the LLM" buttons? Start the API with an LLM set up, e.g. `RESUME_OPTIMIZER_LLM_URL=http://localhost:11434/v1 uvicorn backend.app.main:app --reload` for a local Ollama. The frontend talks to `http://localhost:8000` by default; copy `frontend/.env.example` to `frontend/.env` and change `VITE_API_URL` to point it somewhere else. `npm run build` type-checks and builds a static site into `frontend/dist/`, `npm test` runs the unit tests.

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
| `POST` | `/bullets` | JSON: `{"resume_text": ..., "role": "general", "classify": true}`, returns just the bullet quality report (classifier blended in unless `classify` is `false`) |
| `POST` | `/bullets/classify` | JSON: `{"resume_text": ...}` or `{"bullets": ["...", "..."]}` (up to 200), returns the PyTorch classifier's verdict on every bullet, weakest first. `503` if torch isn't installed |
| `POST` | `/bullets/rewrite` | JSON: `{"resume_text": ...}` or `{"bullets": ["...", "..."]}` (up to 200), plus `role` (`general` default, or a role id) and `use_llm` (default `false`). Returns a suggested rewrite for every weak bullet |
| `POST` | `/bullets/rewrite/llm` | JSON: `{"bullet": "...", "role": "general", "tense": "past"}`, returns the template rewrite and the LLM's side by side. `503` if no LLM is set up; an LLM error / guard rejection is still a `200` with `llm: null` + `error` |
| `GET` | `/llm` | nothing, returns `{"enabled": true/false, "model": ...}` (the web app only shows "ask the LLM" when it's on) |
| `POST` | `/ats` | multipart form: `resume` file (or `resume_text`), returns just the ATS format report |
| `POST` | `/skills/extract` | JSON: `{"text": ...}` (any resume / posting / bullet), returns `engine`, the known `skills` spaCy tagged (`skill`, `category`, `count`, `variants`) and `discovered` (skill-looking things not in the taxonomy) |
| `GET` | `/skills/custom` | nothing, returns `categories` (`id` + `label`, what you can file a skill under), `skills` (the ones you added: `skill`, `category`, `aliases`) and `editable` |
| `POST` | `/skills/custom` | JSON: `{"skill": "gdb", "category": "systems", "aliases": []}`, returns `201` + the added skill. Already known (built in or added, any casing) -> `409`, bad name / category -> `422`, edits turned off -> `403` |
| `DELETE` | `/skills/custom/{skill}` | removes one of your added skills (`204`, or `404` if it isn't one) |
| `GET` | `/samples` | nothing, returns the fake demo resume + one sample posting per role (`{resume, jobs: [{role, label, text}]}`), what the web app's "try a sample" buttons load |

`role` is `auto` (default, detect it from the posting) or one of `backend`, `frontend`, `fullstack`, `ml`, `data`, `systems`; anything else is a `422`. Every report has a `role` block: `id`, `label`, `auto_detected`, `confidence`, `candidates` (all roles ranked), `core_skills_on_resume`, and `common_skills_missing`.

The `skills` block also has `engine`: `spacy` (the EntityRuler, normally) or `regex` (spaCy isn't installed).

Every report also has a `bullets` block: `score` (average, 0-100), `rule_score` (same average, rules only), `total`, `strong_starts`, `with_metrics`, `tense` (`past` / `present` / `mixed`), `metric_ideas`, `overused_verbs`, `tips` (biggest problem first), and `bullets`: each one with its `text`, `section`, `entry` (the job / project it's under), `score` (60% rules + 40% classifier), `rule_score` (rules only), `classifier` (`label`, `strong_prob`, `confidence`, `agrees_with_rules`, or `null` if it didn't run), `verb_strength` (`strong` / `ok` / `weak` / `none`), `tense`, `has_metric`, `words`, `issues` (`code` + `message`), and `rewrite` (`null` if the bullet has no issues, else `text` = the suggested version or `null` if the templates had nothing to change, `changes`, `placeholders` like `[X]` / `[N]` / `[how / with what]`, `alt_verbs`, `score_after` = rules-only score once the placeholders are filled in, `source` = `template` / `llm`, and `tense` = `past` / `present`, the tense the rewrite is in). Issue codes: `weak_phrase`, `weak_verb`, `no_verb`, `no_metric`, `too_short`, `too_long`, `tense`, `pronoun`. The block-level `classifier` has `strong`, `weak`, `disagreements`, `weight` (0.4), `model` (`source` + `examples`) and `error` (set when it couldn't run, e.g. no torch; scores are rules-only then). `/analyze`, `/analyze/text` and `/bullets` all take `classify` (default `true`). On `/bullets`, `role` is `general` (default) or one of the six role ids; `auto` is treated as `general` since there's no posting to detect from.

`/bullets/classify` returns `total`, `strong`, `weak`, `disagreements` (bullets where the classifier and the rule checker disagree), `model` (`source` = `saved model` or `trained on the fly`, and how many labeled `examples` it learned from) and `bullets`, weakest first: `text`, `section` + `entry` (`null` when you sent loose bullets), `label` (`strong` / `weak`), `strong_prob` (0-1), `confidence` (`sure` / `leaning` / `unsure`), `rule_score` (what `bullets.py` gives it) and `agrees_with_rules`. The first call trains or loads the model (a second or two), after that it's cached. Set `RESUME_OPTIMIZER_BULLET_MODEL` to load a model from somewhere other than `models/bullet_classifier.pt`.

```bash
curl -s http://localhost:8000/bullets/classify -H 'Content-Type: application/json' \
     -d '{"bullets": ["Built 4 microservices in Go and deployed them to Kubernetes",
                      "Cut p99 latency from 480 ms to 95 ms by batching database reads"]}'
# -> the first one is weak (rules give it 100, agrees_with_rules: false), the second one strong
```

`/bullets/rewrite` returns `role`, `total`, `rewritten`, `llm` (`requested`, `used` = how many bullets the LLM rewrote, `error` = why not, e.g. no LLM set up / network error / its answer failed the checks) and `bullets` in resume order: `text`, `section` + `entry` (`null` for loose bullets, which are treated as past roles), `score` (rules only), `issues` (codes) and `rewrite` (same shape as above). The LLM is set up with env vars: `RESUME_OPTIMIZER_LLM_URL` (base URL, e.g. `http://localhost:11434/v1`), `RESUME_OPTIMIZER_LLM_MODEL` (default `llama3.2`) and `RESUME_OPTIMIZER_LLM_KEY` (if the server wants one). At most 25 bullets per request go to the LLM.

`/bullets/rewrite/llm` returns `text` (the original), `role`, `score` (rules only), `issues`, `template` and `llm` (both the same shape as `rewrite` above; `llm` is `null` when it failed) and `error` (why). Send back the report's `rewrite.tense` as `tense` so the LLM writes in the same tense as the template.

```bash
curl -s http://localhost:8000/bullets/rewrite -H 'Content-Type: application/json' \
     -d '{"role": "backend", "bullets": ["Responsible for the development of a REST API for orders"]}'
# -> "Developed a REST API for orders, cutting p99 latency by [X]%", alt_verbs: Built, Designed, Scaled
```

Every report also has an `ats` block: `score` (0-100, pass = 1, warn = 0.5, fail = 0, skipped checks don't count, capped at 20 for a scanned PDF), `file_type` (`pdf` / `docx` / `text`), `pages` + `pages_estimated` (from the file when it says, otherwise guessed from the word count), `contact` (`email`, `phone`, `linkedin`, `github`, `website`, `location`, each `null` if missing), `unusual_headers` (`header` + the standard `suggestion`), `layout` (what was found in the file: `multi_column`, `column_pages`, `tables`, `text_boxes`, `images`, `scanned`, `header_footer_contact`; `null` for pasted text), `checks` (each with `id`, `label`, `status` = `pass` / `warn` / `fail` / `skip`, and `message`) and `tips` (fails first). Check ids: `email`, `phone`, `links`, `headers`, `pages`, `columns`, `tables`, `readable`, `characters`, plus `header_footer` and `images` when they apply. The layout checks (`columns`, `tables`, `readable`) come back as `skip` when the resume was pasted as text.

Every report also has a `charts` block: `skill_categories` (one row per skill category the posting asks for, biggest first: `category`, `label`, `coverage` 0-100, `job_mentions`, `matched_mentions`, `matched` + `missing` skill names), `keywords` (top 15 by importance: `keyword`, `importance`, `resume_mentions`, `on_resume`), `sections` (resume order: `section`, `label`, `words`, `bullets`, `bullet_score`, and which of the posting's `skills` / `keywords` show up there) and `figures`: ready-to-draw Plotly figures (`id` = `skill_categories` / `keywords` / `sections`, `title`, `description`, `figure` = `{data, layout}`). Pass `figure.data` + `figure.layout` straight to `Plotly.react()`. A chart with nothing to show is left out of `figures`.

Every report also has a `discovered` block (spaCy, see `ner.py`): `engine` (which pipeline ran), `job` (tools the posting mentions that aren't in the taxonomy, best guess first: `term`, `mentions`, `evidence`, `context` = the line it came from, `resume_mentions`, `on_resume`), `resume` (unknown tools only your resume has, same fields minus the resume ones), `missing` (the posting's unknown tools your resume doesn't show) and `error` (set if spaCy couldn't load; the rest of the report still works). Skills you added with `/skills/custom` never show up here, they're real skills now. `evidence` is why it looks like a skill: `list` (in a list next to known skills), `cue` (after "experience with", "using", "such as"...), `shape` (looks like a tool name: CamelCase, dotted, version number) and `noun_phrase` (only with `en_core_web_sm` installed: the parser agrees it's a noun phrase).

```bash
curl -s http://localhost:8000/skills/extract -H 'Content-Type: application/json' \
     -d '{"text": "Experience with Postgres, k8s, and Temporal"}'
# -> skills: PostgreSQL (as "Postgres"), Kubernetes (as "k8s"); discovered: Temporal (cue, list)
```

```bash
curl -s http://localhost:8000/skills/custom -H 'Content-Type: application/json' \
     -d '{"skill": "Temporal", "category": "backend"}'
# -> 201 {"skill": "Temporal", "category": "backend", "aliases": []}, it's scored in every report from now on
```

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

coverage by skill category:
  Languages        [######----] 60%
  DevOps           [##--------] 25%
  Backend          [###-------] 33%
  ...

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
  skills_db.py   skill taxonomy + aliases (synonyms) + your own skill list (custom_skills.json: add / remove / load)
  skills.py      extract_skills(): spaCy first, regex fallback (the original rule-based extractor)
  ner.py         spaCy EntityRuler built from the taxonomy + your skills, discovering unknown skills
                 (lists, cues, noun phrases, lowercase tool names like gdb / perf)
  keywords.py    TF-IDF keyword extraction from job postings
  analyzer.py    puts it all together into one report (+ optional semantic blend)
  schemas.py     API request/response models (pydantic)
  main.py        FastAPI app (/health, /analyze, /roles, /bullets, /bullets/rewrite(/llm), /llm, /ats, /skills/...,
                 /samples)
  matcher.py     embedding-based requirement <-> bullet matching (lazy model load)
  roles.py       role presets (backend, frontend, full-stack, ML/AI, data, systems/HPC) + role detection
  bullets.py     bullet quality checker (action verbs, metrics, weak phrases, length, tense, pronouns)
  classifier.py  PyTorch strong / weak bullet classifier (hashed tokens -> EmbeddingBag -> MLP), lazy torch,
                 trains on the fly if there's no saved model, cross-validation + comparison with the rules,
                 add_classifier() puts its verdict on every bullet of the report + blends it into the score
  rewrite.py     bullet rewrite suggestions: templates (weak opener -> verb, tense, filler, trimming, role-aware
                 [X] result placeholders, never a made-up number) + the optional LLM hook and its guard,
                 compare_rewrite() = one bullet, template vs LLM (the web app's "ask the LLM" button)
  rewrite_eval.py  LLM vs template rewrites on the labeled weak bullets: scores, made-up skills, guard stats
  train_classifier.py  training script: k-fold numbers vs the rules, then saves models/bullet_classifier.pt
  ats.py         ATS format checks (contact info, section headers, pages, columns, tables, text boxes, icons)
  charts.py      chart data + Plotly figure JSON (skill categories, keywords, sections) + HTML export
  samples.py     fake demo resume + sample postings for GET /samples
  cli.py         terminal interface
.github/workflows/ci.yml   CI: ruff + pytest on every push / PR, plus the frontend build + vitest
frontend/        React + Vite + TypeScript + Tailwind web app
  src/App.tsx              the page: form on the left, report on the right
  src/components/          InputForm (resume upload/paste, job, role, semantic), Report (all the cards, incl.
                           the "Try:" box + the template vs LLM columns),
                           Charts (draws the Plotly figures, lazy-loads plotly.js), DiscoveredTools (the
                           tools spaCy found + the "add to skill list" form), ui bits
  src/charts.ts            chart helpers: fit the figure to its card, one-line summary per chart
  src/api.ts               fetch wrapper for the API (+ builds the /analyze form, custom skill calls;
                           api.test.ts fakes fetch to test them)
  src/types.ts             TS copies of the API models (tests/test_frontend.py checks they match schemas.py)
  src/format.ts            score colors, input validation, the classifier badge / "rules disagree" text, the
                           rewrite placeholder highlighting, which of template / LLM scores higher and other
                           small helpers (unit tested in format.test.ts)
experiments/     side experiments (TF-IDF vs embeddings)
eval/samples/    fake resumes + job posting for demos/tests (weak_bullets_resume.txt = every bullet mistake,
                 ats_problems_resume.txt = every ATS format mistake, two_column_resume.pdf = sidebar template)
eval/samples/bullets_labeled.csv   320 fake bullets labeled strong / weak (label,role,text), ~50 per role
                 type, including weak ones the rules miss ("Built 4 microservices..." = strong verb + number, no result)
                 and strong ones with the result in words instead of a number
eval/make_sample_pdfs.py   rebuilds the sample PDF (fpdf2)
models/          your trained bullet classifier (gitignored, made by train_classifier.py)
eval/samples/jobs/  fake postings for each role: backend, frontend, fullstack, ml, data, systems (each one also
                    names 3 tools that aren't in the taxonomy + 1-2 lowercase ones like gdb / jq / pnpm,
                    test_ner.py checks discovery finds exactly those)
tests/           pytest suite (conftest.py has a fake embedding model so tests never load torch;
                 test_ats.py builds its PDFs / DOCX files on the fly; test_frontend.py checks /samples
                 and that frontend/src/types.ts still matches schemas.py; test_charts.py checks every
                 figure with the real plotly package so a typo'd property fails the build; test_ner.py
                 checks the spaCy ruler against the regex extractor and fakes a parsed doc for the
                 noun-chunk path; test_custom_skills.py adds a discovered tool for every role and checks
                 it gets scored, plus the API / CLI for the skill list. every test gets its own empty
                 custom_skills.json in a temp folder; test_classifier.py trains the real (tiny) net, checks
                 it on unseen bullets for every role + that it beats the rules in cross-validation, and
                 fakes it for the API / CLI tests, plus the blend into the full report / API / CLI. conftest.py points
                 every test at a temp model path so a model you trained yourself never sneaks in. the torch
                 tests skip themselves if torch isn't installed. test_rewrite.py runs every weak labeled
                 bullet through the rewrite templates to check they never add a number or lower the score,
                 and fakes the LLM + its HTTP call; test_rewrite_llm.py covers "ask the LLM" + the eval with
                 fake LLMs that behave, make up numbers / tools, or crash)
```

Put your own real resume in `eval/private/` (it's gitignored), and your own labeled bullets too if you want to train the classifier on them. Same for `custom_skills.json` and `models/`, your added skills and trained models stay on your machine.

## Tests + lint

```bash
ruff check .        # lint (rules pinned in pyproject.toml)
ruff check . --fix  # auto-fix import order etc.
python -m pytest -q

cd frontend && npm test && npm run build   # frontend unit tests + type-check + build
```

CI runs the exact same commands on every push and pull request (see the badge up top). It installs CPU-only torch so the run stays fast, and no test ever downloads the embedding model: the semantic tests swap in a tiny bag-of-words fake (`tests/conftest.py`). Same for spaCy: tests always use the blank English pipeline (even if `en_core_web_sm` is installed) so results match everywhere.

## Roadmap

See [ROADMAP.md](ROADMAP.md). New features land regularly.
