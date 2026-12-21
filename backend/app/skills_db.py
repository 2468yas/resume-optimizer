"""Skill taxonomy: canonical skill name -> category + all the ways people write it.

This is the "dictionary" half of the skill extractor (like a rule-based NER).
Aliases are what make synonym matching work, e.g. a job says "PostgreSQL",
your resume says "Postgres" -> still counts, but we tell you to use their wording.

Add stuff here whenever a real job posting uses a skill we don't know yet.
"""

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
    # ---------- frontend ----------
    "React": ("frontend", ["react.js", "reactjs"]),
    "Angular": ("frontend", ["angularjs"]),
    "Vue": ("frontend", ["vue.js", "vuejs"]),
    "Next.js": ("frontend", ["nextjs"]),
    "Redux": ("frontend", []),
    "Tailwind CSS": ("frontend", ["tailwind"]),
    "React Native": ("frontend", []),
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

# these are real words too ("go to the store", "R&D"), so only match them exactly cased
CASE_SENSITIVE = {"C", "Go", "R", "Swift", "Rust", "Spring", "Express", "Node", "Lambda"}
