"""Deterministic skill vocabulary shared by resume parsing and job-description analysis.

Each canonical skill maps to regular expressions that recognise it in free text. Patterns
are matched case-insensitively unless the skill is listed in ``CASE_SENSITIVE`` (short
names such as "Go" that collide with ordinary English words).
"""

import re
from functools import lru_cache

# canonical name -> alias patterns (regex fragments, word-bounded automatically)
SKILL_PATTERNS: dict[str, list[str]] = {
    # Languages
    "Go": [r"Go(?=[\s,/)·.;]|$)", r"Golang"],
    "Python": [r"python"],
    "C++": [r"c\+\+(?:\s?\d{2})?(?:/\d{2})?"],
    "C": [r"(?<![\w+#])C(?=[\s,/)])"],
    "Java": [r"java(?!script)"],
    "Rust": [r"rust"],
    "Scala": [r"scala"],
    "Kotlin": [r"kotlin"],
    "TypeScript": [r"typescript"],
    "JavaScript": [r"javascript", r"node\.?js"],
    "Ruby": [r"ruby"],
    "C#": [r"c#", r"\.net"],
    "SQL": [r"sql(?![\w-])"],
    "Bash": [r"bash", r"shell scripting"],
    # AI / ML infrastructure
    "vLLM": [r"vllm"],
    "LLM Serving": [r"llm (?:serving|inference)", r"model serving", r"inference serving", r"serving (?:llms?|models)"],
    "LLM": [r"llms?", r"large language models?"],
    "PyTorch": [r"pytorch", r"torch"],
    "TensorFlow": [r"tensorflow"],
    "CUDA": [r"cuda"],
    "GPU": [r"gpus?", r"nvidia"],
    "Triton": [r"triton(?: inference server)?"],
    "TensorRT": [r"tensorrt(?:-llm)?"],
    "Ray": [r"ray(?= |,|\.|$)(?!\w)", r"anyscale"],
    "RAG": [r"rag(?![a-z])", r"retrieval[- ]augmented"],
    "Embeddings": [r"embeddings?", r"vector search", r"vector databases?"],
    "MLOps": [r"mlops", r"ml platform", r"machine learning platform", r"ml infrastructure"],
    "Machine Learning": [r"machine learning", r"(?<![a-z])ml(?![a-z])"],
    "Quantization": [r"quantization", r"quantized"],
    "Kubeflow": [r"kubeflow"],
    # Distributed systems
    "Distributed Systems": [r"distributed systems?", r"distributed computing"],
    "Kafka": [r"kafka"],
    "Workflow Orchestration": [r"workflow orchestration", r"cadence", r"temporal(?:\.io)?", r"airflow"],
    "Microservices": [r"micro-?services?"],
    "Event-Driven Architecture": [r"event[- ]driven"],
    "Concurrency": [r"concurrency", r"concurrent", r"multi-?threading"],
    "Consensus": [r"consensus", r"raft", r"paxos", r"master election", r"leader election"],
    "Replication": [r"replication", r"failover", r"high availability"],
    "gRPC": [r"grpc"],
    "Protocol Buffers": [r"protocol buffers", r"protobuf"],
    "REST APIs": [r"rest(?:ful)?(?: apis?)?(?![a-z])"],
    "Message Queues": [r"rabbitmq", r"message queues?", r"pub/?sub", r"nats", r"sqs"],
    # Cloud & infrastructure
    "Kubernetes": [r"kubernetes", r"k8s", r"eks", r"gke", r"aks"],
    "Docker": [r"docker", r"containers?(?:ization)?"],
    "Helm": [r"helm"],
    "Terraform": [r"terraform"],
    "AWS": [r"aws", r"amazon web services"],
    "GCP": [r"gcp", r"google cloud"],
    "Azure": [r"azure"],
    "Linux": [r"linux"],
    "CI/CD": [r"ci/cd", r"continuous (?:integration|delivery|deployment)", r"gitlab ci", r"jenkins", r"github actions"],
    "Cloud Infrastructure": [r"cloud infrastructure", r"cloud platform", r"control planes?"],
    # Data & storage
    "PostgreSQL": [r"postgres(?:ql)?"],
    "MySQL": [r"mysql"],
    "MongoDB": [r"mongo(?:db)?"],
    "Redis": [r"redis"],
    "Elasticsearch": [r"elasticsearch", r"opensearch", r"elk"],
    "Cassandra": [r"cassandra"],
    "Spark": [r"spark"],
    "Object Storage": [r"object storage", r"s3", r"blob storage"],
    "Storage Systems": [r"storage systems?", r"file ?systems?", r"xfs", r"ext4"],
    # Observability / reliability
    "Observability": [r"observability", r"prometheus", r"grafana", r"opentelemetry", r"datadog"],
    "SRE": [r"site reliability", r"(?<![a-z])sre(?![a-z])", r"incident (?:analysis|response|management)", r"on-?call"],
    "Performance Tuning": [r"performance (?:tuning|optimi[sz]ation|engineering)", r"latency", r"throughput", r"profiling", r"pprof", r"perf(?= |,|$)"],
    # Web frameworks
    "FastAPI": [r"fastapi"],
    "Django": [r"django"],
    "Flask": [r"flask"],
    "Spring": [r"spring(?: boot)?"],
}

CASE_SENSITIVE = {"Go", "C"}


@lru_cache(maxsize=1)
def _compiled() -> dict[str, re.Pattern[str]]:
    compiled = {}
    for skill, aliases in SKILL_PATTERNS.items():
        joined = "|".join(f"(?:{alias})" for alias in aliases)
        flags = 0 if skill in CASE_SENSITIVE else re.IGNORECASE
        # Word boundaries on both sides: "scala" must not match "scalable".
        compiled[skill] = re.compile(rf"(?<![\w+#])(?:{joined})(?![A-Za-z0-9])", flags)
    return compiled


def extract_skills(text: str) -> list[str]:
    """Canonical skills mentioned in ``text``, in vocabulary order."""
    if not text:
        return []
    return [skill for skill, pattern in _compiled().items() if pattern.search(text)]


def skill_evidence(text: str, skill: str, width: int = 60) -> str | None:
    """A short excerpt of ``text`` showing where ``skill`` was found."""
    pattern = _compiled().get(skill)
    match = pattern.search(text) if pattern else None
    if not match:
        return None
    start, end = max(0, match.start() - width), min(len(text), match.end() + width)
    return " ".join(text[start:end].split())
