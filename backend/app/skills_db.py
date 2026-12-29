"""Skill taxonomy: canonical skill name -> category + all the ways people write it.

This is the "dictionary" half of the skill extractor (like a rule-based NER).
Aliases are what make synonym matching work, e.g. a job says "PostgreSQL",
your resume says "Postgres" -> still counts, but we tell you to use their wording.

Add stuff here whenever a real job posting uses a skill we don't know yet
(or add it to your own list from the web app / `cli --add-skill`, see the bottom of this file).
"""

import json
import os
import re
from pathlib import Path

# canonical: (category, [aliases])  -- canonical name itself is always matched too
SKILLS: dict[str, tuple[str, list[str]]] = {
    # ---------- languages ----------
    "Python": ("language", ["python3", "py"]),
    "Java": ("language", []),
    "JavaScript": ("language", ["js", "es6", "ecmascript"]),
    "TypeScript": ("language", ["ts"]),
    "C": ("language", []),
    "C++": ("language", ["cpp", "c plus plus"]),
    "C#": ("language", ["c sharp", "csharp"]),
    "Go": ("language", ["golang"]),
    "Rust": ("language", []),
    "Kotlin": ("language", []),
    "Swift": ("language", []),
    "Ruby": ("language", []),
    "PHP": ("language", []),
    "Scala": ("language", []),
    "R": ("language", []),
    "SQL": ("language", []),
    "Bash": ("language", ["shell scripting", "zsh"]),
    "HTML": ("language", ["html5"]),
    "CSS": ("language", ["css3"]),
    "MATLAB": ("language", []),
    "CUDA": ("language", []),
    "Fortran": ("language", []),
    # ---------- frontend ----------
    "React": ("frontend", ["react.js", "reactjs"]),
    "Angular": ("frontend", ["angularjs"]),
    "Vue": ("frontend", ["vue.js", "vuejs"]),
    "Next.js": ("frontend", ["nextjs"]),
    "Redux": ("frontend", []),
    "Tailwind CSS": ("frontend", ["tailwind"]),
    "React Native": ("frontend", []),
    "Svelte": ("frontend", ["sveltekit"]),
    "Sass": ("frontend", ["scss"]),
    "Webpack": ("frontend", []),
    "Vite": ("frontend", []),
    "Accessibility": ("frontend", ["a11y", "wcag", "wai-aria", "aria attributes"]),
    "Responsive Design": ("frontend", ["responsive web design", "mobile-first"]),
    "Figma": ("frontend", []),
    # ---------- backend ----------
    "Node.js": ("backend", ["node", "nodejs"]),
    "Express": ("backend", ["express.js", "expressjs"]),
    "Django": ("backend", []),
    "Flask": ("backend", []),
    "FastAPI": ("backend", []),
    "Spring Boot": ("backend", ["spring"]),
    ".NET": ("backend", ["dotnet", "asp.net"]),
    "REST APIs": ("backend", ["restful", "restful apis", "rest api", "restful api", "restful services"]),
    "GraphQL": ("backend", []),
    "gRPC": ("backend", []),
    "Microservices": ("backend", ["microservice", "micro-services"]),
    "Message Queues": (
        "backend", ["message queue", "message broker", "rabbitmq", "amazon sqs", "sqs", "pub/sub"],
    ),
    "Observability": (
        "backend", ["prometheus", "grafana", "datadog", "opentelemetry", "monitoring and alerting"],
    ),
    "Nginx": ("backend", []),
    # ---------- databases ----------
    "PostgreSQL": ("database", ["postgres", "psql"]),
    "MySQL": ("database", []),
    "SQLite": ("database", []),
    "MongoDB": ("database", ["mongo"]),
    "Redis": ("database", []),
    "DynamoDB": ("database", []),
    "Cassandra": ("database", []),
    "Elasticsearch": ("database", ["elastic search"]),
    "NoSQL": ("database", []),
    # ---------- cloud / devops ----------
    "AWS": ("cloud", ["amazon web services", "ec2", "s3", "lambda"]),
    "Azure": ("cloud", ["microsoft azure"]),
    "GCP": ("cloud", ["google cloud", "google cloud platform"]),
    "Docker": ("devops", ["containerization"]),
    "Kubernetes": ("devops", ["k8s"]),
    "Terraform": ("devops", []),
    "CI/CD": ("devops", ["ci cd", "continuous integration", "continuous deployment", "continuous delivery"]),
    "GitHub Actions": ("devops", []),
    "Jenkins": ("devops", []),
    "Linux": ("devops", ["unix", "ubuntu"]),
    "Git": ("tools", ["github", "gitlab", "version control"]),
    "Jira": ("tools", []),
    # ---------- data / ml ----------
    "Machine Learning": ("ml", ["ml"]),
    "Deep Learning": ("ml", []),
    "NLP": ("ml", ["natural language processing"]),
    "Computer Vision": ("ml", []),
    "PyTorch": ("ml", ["torch"]),
    "TensorFlow": ("ml", []),
    "scikit-learn": ("ml", ["sklearn", "scikit learn"]),
    "Pandas": ("data", []),
    "NumPy": ("data", []),
    "LLMs": ("ml", ["llm", "large language models", "large language model", "generative ai", "genai"]),
    "Spark": ("data", ["apache spark", "pyspark"]),
    "Kafka": ("data", ["apache kafka"]),
    "Airflow": ("data", ["apache airflow"]),
    "Data Visualization": ("data", ["matplotlib", "plotly", "tableau", "power bi"]),
    # ml / ai extras (role presets lean on these)
    "Hugging Face": ("ml", ["huggingface", "hugging face transformers"]),
    "JAX": ("ml", []),
    "Keras": ("ml", []),
    "XGBoost": ("ml", ["lightgbm"]),
    "MLOps": ("ml", ["mlflow", "kubeflow", "model deployment", "model serving"]),
    "RAG": ("ml", ["retrieval augmented generation", "retrieval-augmented generation"]),
    "LangChain": ("ml", ["llamaindex"]),
    "Vector Databases": ("ml", ["vector database", "vector db", "pgvector", "pinecone", "faiss"]),
    "Reinforcement Learning": ("ml", ["rlhf"]),
    "Statistics": ("data", ["statistical analysis", "statistical modeling", "probability"]),
    # data engineering extras
    "ETL": ("data", ["elt", "etl pipelines", "data pipelines", "data pipeline"]),
    "dbt": ("data", []),
    "Snowflake": ("data", []),
    "BigQuery": ("data", []),
    "Redshift": ("data", ["amazon redshift"]),
    "Databricks": ("data", []),
    "Flink": ("data", ["apache flink"]),
    "Hadoop": ("data", ["hdfs", "hive"]),
    "Data Warehousing": ("data", ["data warehouse", "data warehouses", "data lake", "lakehouse"]),
    "Data Modeling": ("data", ["dimensional modeling", "star schema"]),
    "A/B Testing": ("data", ["ab testing", "a/b tests", "split testing"]),
    # ---------- hpc / systems ----------
    "MPI": ("systems", ["openmpi"]),
    "OpenMP": ("systems", []),
    "Parallel Computing": (
        "systems",
        ["parallel programming", "high performance computing", "hpc", "concurrency", "multithreading"],
    ),
    "Distributed Systems": ("systems", ["distributed computing"]),
    "Operating Systems": ("systems", []),
    "Networking": ("systems", ["tcp/ip", "computer networks"]),
    "SLURM": ("systems", ["slurm workload manager"]),
    "SIMD": ("systems", ["avx", "avx2", "avx-512", "vectorization", "neon intrinsics"]),
    "RDMA": ("systems", ["infiniband"]),
    "OpenCL": ("systems", ["rocm", "hip", "sycl"]),
    "Compilers": ("systems", ["compiler", "llvm", "mlir"]),
    "Embedded Systems": (
        "systems",
        ["embedded software", "embedded c", "embedded linux", "firmware", "rtos", "microcontroller",
         "microcontrollers"],
    ),
    "Linux Kernel": ("systems", ["kernel development", "device drivers", "kernel modules"]),
    "Performance Optimization": (
        "systems", ["performance tuning", "profiling", "performance optimization", "perf tuning"],
    ),
    # ---------- security ----------
    "Cryptography": ("security", ["encryption", "aes", "aes-256", "argon2", "argon2id"]),
    "Security": ("security", ["computer security", "cybersecurity", "application security", "appsec"]),
    "OAuth": ("security", ["oauth2", "oauth 2.0"]),
    # ---------- practices / concepts ----------
    "Data Structures": ("concepts", ["data structures and algorithms", "dsa"]),
    "Algorithms": ("concepts", []),
    "Object-Oriented Programming": (
        "concepts", ["oop", "object oriented programming", "object oriented design"],
    ),
    "System Design": ("concepts", []),
    "Unit Testing": (
        "practices",
        [
            "unit tests", "unit test", "well-tested", "pytest", "junit", "jest",
            "test-driven development", "tdd",
        ],
    ),
    "Agile": ("practices", ["scrum", "kanban"]),
    "Debugging": ("practices", []),
    "Code Review": ("practices", ["code reviews"]),
    "Full-Stack Development": ("practices", ["full stack", "full-stack", "fullstack"]),
}

# these are real words too ("go to the store", "R&D", "hip", "rag"), so only match them exactly cased
CASE_SENSITIVE = {
    "C", "Go", "R", "Swift", "Rust", "Spring", "Express", "Node", "Lambda", "HIP", "RAG", "ELT", "JAX",
}


# ---------- your own skills (the "add to skill list" button) ----------
# Skills you add yourself live in a small JSON file next to the repo (gitignored), not in this file,
# so you can teach the tool about Temporal / DuckDB / gdb without editing code. Format:
#   {"Temporal": {"category": "backend", "aliases": ["temporal.io"]}, ...}
# Set RESUME_OPTIMIZER_CUSTOM_SKILLS to keep it somewhere else (the tests point it at a temp dir).

DEFAULT_CUSTOM_PATH = Path(__file__).resolve().parents[2] / "custom_skills.json"
CATEGORIES = sorted({cat for cat, _ in SKILLS.values()})
MAX_NAME_LEN = 40
MAX_ALIASES = 10

_cache: dict = {"key": None, "custom": {}}  # (path, mtime, size) -> parsed file, so we don't re-read it


class SkillListError(ValueError):
    """Bad custom skill (empty name, unknown category...). The API turns it into a 422."""


class SkillExistsError(SkillListError):
    """The skill (or one of its aliases) is already known. The API turns it into a 409."""


def custom_path() -> Path:
    return Path(os.environ.get("RESUME_OPTIMIZER_CUSTOM_SKILLS") or DEFAULT_CUSTOM_PATH)


def custom_skills() -> dict[str, tuple[str, list[str]]]:
    """The skills you added, same shape as SKILLS. A missing or broken file = no custom skills."""
    path = custom_path()
    try:
        st = path.stat()
    except OSError:
        return {}
    key = (str(path), st.st_mtime_ns, st.st_size)
    if _cache["key"] != key:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}  # hand-edited into invalid JSON -> ignore it instead of crashing every request
        custom = {}
        for name, info in (raw.items() if isinstance(raw, dict) else []):
            if isinstance(info, dict) and info.get("category") in CATEGORIES and name not in SKILLS:
                aliases = [a for a in info.get("aliases", []) if isinstance(a, str) and a.strip()]
                custom[name] = (info["category"], aliases)
        _cache.update(key=key, custom=custom)
    return _cache["custom"]


def all_skills() -> dict[str, tuple[str, list[str]]]:
    """Built-in taxonomy + your own skills. This is what the extractors actually use."""
    custom = custom_skills()
    return {**SKILLS, **custom} if custom else SKILLS


def taxonomy_key() -> tuple:
    """Hashable snapshot of the custom skills. The extractors cache their compiled patterns /
    spaCy pipeline on this, so adding a skill rebuilds them and nothing else does."""
    return tuple(sorted((name, cat, tuple(aliases)) for name, (cat, aliases) in custom_skills().items()))


def is_case_sensitive(term: str) -> str | None:
    """The exact casing a term has to be matched in, or None = any casing.
    Built-in: the CASE_SENSITIVE list. Your own skills: a plain capitalized word ("Temporal", "Ray",
    "Envoy") is usually a normal English word too, so those only match with the capital letter.
    "ClickHouse", "dbt", "gdb", "ONNX Runtime" don't have that problem."""
    cased = next((t for t in (term, term.capitalize(), term.upper()) if t in CASE_SENSITIVE), None)
    if cased:
        return cased
    for name, (_, aliases) in custom_skills().items():
        for t in (name, *aliases):
            if t.lower() == term.lower() and re.fullmatch(r"[A-Z][a-z]+", t):
                return t
    return None


def find_skill(term: str) -> str | None:
    """Which known skill (built-in or custom) a name / alias belongs to, ignoring case."""
    low = term.strip().lower()
    for name, (_, aliases) in all_skills().items():
        if low == name.lower() or low in (a.lower() for a in aliases):
            return name
    return None


def _clean(term) -> str:
    return re.sub(r"\s+", " ", str(term or "")).strip()


def _save(data: dict) -> None:
    path = custom_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)  # write-then-rename so a crash never leaves half a file
    _cache["key"] = None  # force a re-read even if the mtime didn't move


def _raw_custom() -> dict:
    return {name: {"category": cat, "aliases": aliases} for name, (cat, aliases) in custom_skills().items()}


def add_custom_skill(name: str, category: str, aliases: list[str] | None = None) -> dict:
    """Add a skill to your own list. Returns {skill, category, aliases}.
    Raises SkillListError for bad input, SkillExistsError if any of the names is already known."""
    name = _clean(name)
    if not name:
        raise SkillListError("skill name is empty")
    if len(name) > MAX_NAME_LEN:
        raise SkillListError(f"skill name is too long (max {MAX_NAME_LEN} chars)")
    if category not in CATEGORIES:
        raise SkillListError(f"unknown category {category!r}, use one of: {', '.join(CATEGORIES)}")
    # tidy up the aliases: no blanks, no duplicates, not just the name again
    aliases = [a for a in dict.fromkeys(_clean(a) for a in (aliases or []))
               if a and a.lower() != name.lower()]
    if len(aliases) > MAX_ALIASES:
        raise SkillListError(f"too many aliases (max {MAX_ALIASES})")
    if any(len(a) > MAX_NAME_LEN for a in aliases):
        raise SkillListError(f"alias is too long (max {MAX_NAME_LEN} chars)")
    for term in (name, *aliases):
        known = find_skill(term)
        if known:
            raise SkillExistsError(f'"{term}" is already in the skill list (as {known})')
    data = _raw_custom()
    data[name] = {"category": category, "aliases": aliases}
    _save(data)
    return {"skill": name, "category": category, "aliases": aliases}


def remove_custom_skill(name: str) -> bool:
    """Remove one of your own skills (built-in ones can't be removed). True if it was there."""
    data = _raw_custom()
    match = next((k for k in data if k.lower() == _clean(name).lower()), None)
    if match is None:
        return False
    del data[match]
    _save(data)
    return True


def list_custom_skills() -> list[dict]:
    return [{"skill": name, "category": cat, "aliases": aliases}
            for name, (cat, aliases) in sorted(custom_skills().items(), key=lambda kv: kv[0].lower())]
