"""Context-aware fit: the job's actual work vs. your resume + your target role context.

Keyword overlap (profile_matching.py) says whether a posting *mentions* your skills. This
module looks at what the job *is*: its responsibilities, the scope of the systems involved,
its real seniority (from the description, not only the title) and its domain, and compares
that with what you said you're looking for (``target_context``) and what your resume shows.

Deterministic and explainable like the rest of scoring: the LLM never sets these numbers.
Independent of any job source or account connection (Naukri, LinkedIn...): it only needs a
title and a description.

Weights of the context fit (0-100):
    domain             30   job's domain(s) vs. the domains in your context (and resume)
    responsibilities   30   how much of the job's day-to-day work your resume already shows
    scope              25   architecture/system scope vs. the focus you asked for
    seniority          15   level from title + description vs. the level you target
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.services.job_matching import level as title_level

CONTEXT_WEIGHTS = {"domain": 30, "responsibilities": 30, "scope": 25, "seniority": 15}
MAX_DESCRIPTION = 30_000

DOMAINS: dict[str, tuple[str, ...]] = {
    "AI/ML infrastructure": (r"ml (platform|infrastructure|ops)", r"mlops", r"model (serving|inference|training|deployment)",
                             r"inference", r"llms?\b", r"gpus?\b", r"training (infrastructure|pipelines?|clusters?)",
                             r"machine learning infrastructure", r"ai (platform|infrastructure)", r"vector (db|database|search)",
                             r"feature store", r"cuda", r"triton", r"vllm"),
    "distributed systems": (r"distributed (systems?|computing|storage|databases?)", r"consensus", r"raft|paxos",
                            r"replication", r"sharding", r"fault[- ]toleran", r"eventual consistency", r"partition"),
    "cloud platform": (r"cloud (platform|infrastructure|native)", r"kubernetes|k8s", r"\baws\b|azure|\bgcp\b",
                       r"infrastructure as code|terraform", r"multi[- ]cloud", r"control plane", r"serverless"),
    "data platform": (r"data (platform|pipelines?|infrastructure|lake|warehouse)", r"\betl\b", r"spark|flink|kafka",
                      r"stream(ing)? processing", r"batch processing", r"lakehouse"),
    "reliability/SRE": (r"\bsre\b|site reliability", r"on[- ]call", r"incident (response|management)", r"\bslos?\b|\bslis?\b",
                        r"observability", r"monitoring|alerting", r"uptime|availability targets"),
    "backend services": (r"backend|back-end", r"\bapis?\b", r"microservices?", r"rest(ful)?|grpc", r"web services"),
    "security": (r"security engineer", r"\biam\b|identity and access", r"threat model", r"vulnerabilit", r"zero trust", r"cryptograph"),
    "frontend/mobile": (r"front[- ]?end", r"react|angular|vue", r"\bios\b|android|mobile app", r"\bui\b|\bux\b", r"css"),
    "payments/fintech": (r"payments?", r"fintech|banking|ledger", r"fraud", r"\bpci\b"),
    "developer tooling": (r"developer (tools|tooling|experience|productivity)", r"\bci/cd\b|build systems?", r"compilers?"),
}

# What "architecture focus" looks like in a posting.
SCOPE_SIGNALS: dict[str, tuple[str, ...]] = {
    "system design/architecture": (r"system design", r"architect(ure|ing)?\b", r"design (and build|scalable|the)", r"technical design"),
    "scale": (r"at scale", r"large[- ]scale", r"high[- ](throughput|traffic|volume)", r"millions of|billions of", r"petabyte|terabyte"),
    "reliability/availability": (r"high availability", r"multi[- ]region", r"disaster recovery", r"fault[- ]toleran", r"resilien"),
    "performance/latency": (r"low[- ]latency", r"performance (tuning|optimi[sz]ation|engineering)", r"latency"),
    "platform ownership": (r"own(ing)? (the|our)? ?(platform|service|system|architecture)", r"end[- ]to[- ]end ownership",
                           r"platform team", r"build (the|our) platform"),
    "technical leadership": (r"technical (direction|leadership|strategy|roadmap)", r"mentor", r"lead (the )?(design|architecture|team|engineers)",
                             r"cross[- ]team|cross[- ]functional", r"influence", r"tech lead"),
}

SENIORITY_HINTS = (
    (5, r"\b(director|head of engineering|vp of)\b"),
    (4, r"\b(staff|principal)\b|technical direction|set(ting)? (the )?technical strategy|org[- ]wide|across teams|tech lead"),
    (3, r"\bsenior\b|mentor (junior|other)|lead (projects|the design)"),
    (1, r"\b(intern|graduate|entry[- ]level|new grad|junior)\b"),
)
LEVEL_WORDS = (
    (5, r"\b(director|head of|vp)\b"),
    (4, r"\b(staff|principal|lead|architect)\b"),
    (3, r"\bsenior\b|\bsr\.?\b"),
    (2, r"\bmid[- ]?level\b"),
    (1, r"\b(junior|entry|graduate)\b"),
)
LEVEL_NAMES = {1: "junior", 2: "mid-level", 3: "senior", 4: "staff/principal/lead", 5: "director"}
STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "or", "the", "to",
    "with", "you", "your", "we", "our", "will", "work", "working", "team", "teams", "role", "company", "help", "new",
    "build", "building", "experience", "ability", "strong", "across", "including", "such", "using", "like", "other",
    "more", "within", "into", "about", "who", "what", "that", "this", "these", "their", "they", "have", "has", "can",
    "all", "also", "well", "make", "us", "its", "both", "use", "years", "year", "engineers", "engineer", "engineering",
}
RESPONSIBILITY_HEADINGS = re.compile(
    r"(responsibilities|what you('| wi)ll do|what you will be doing|the role|your impact|in this role|you will|day[- ]to[- ]day)", re.I)
REQUIREMENT_HEADINGS = re.compile(
    r"(requirements|qualifications|what you('| wi)ll bring|about you|who you are|you have|must have|nice to have|benefits|perks)", re.I)
AVOID_RE = re.compile(r"\b(?:avoid|not interested in|no|exclude|don'?t want)\b\s*[:\-]?\s*([^.\n;]+)", re.I)


@dataclass
class TargetContext:
    text: str
    level: int | None
    domains: list[str]
    focus: list[str]
    avoid_domains: list[str]
    terms: set[str] = field(default_factory=set)


@dataclass
class ContextFit:
    score: int
    components: dict[str, float]
    job_domains: list[str]
    job_scope: list[str]
    job_level: int
    matched_responsibilities: list[str]
    unmatched_responsibilities: list[str]
    reasons: list[str]
    concerns: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _find(patterns: dict[str, tuple[str, ...]], text: str) -> dict[str, int]:
    hits: dict[str, int] = {}
    for name, regexes in patterns.items():
        count = sum(len(re.findall(rx, text, re.I)) for rx in regexes)
        if count:
            hits[name] = count
    return hits


def terms(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z0-9+#/-]{2,}", text.lower())
    return {w.rstrip("s") if len(w) > 4 else w for w in words if w not in STOP}


def parse_context(text: str | None) -> TargetContext | None:
    """Your free-text target ("Staff-level AI infrastructure role, focus on distributed inference
    architecture, no frontend") -> structured signals."""
    text = (text or "").strip()
    if not text:
        return None
    avoid_text = " ".join(m.group(1) for m in AVOID_RE.finditer(text))
    wanted_text = AVOID_RE.sub(" ", text)
    level = next((lvl for lvl, rx in LEVEL_WORDS if re.search(rx, wanted_text, re.I)), None)
    return TargetContext(
        text=text,
        level=level,
        domains=sorted(_find(DOMAINS, wanted_text)),
        focus=sorted(_find(SCOPE_SIGNALS, wanted_text)),
        avoid_domains=sorted(_find(DOMAINS, avoid_text)) if avoid_text else [],
        terms=terms(wanted_text),
    )


def responsibilities(description: str) -> list[str]:
    """The job's day-to-day work: bullets/sentences under a responsibilities heading
    (or, when the posting has no headings, every sentence before the requirements)."""
    text = description[:MAX_DESCRIPTION]
    lines = [l.strip(" \t-•*·–") for l in re.split(r"[\n\r]+|(?<=[.!?])\s+(?=[A-Z])", text) if l.strip()]
    picked: list[str] = []
    section: str | None = None
    for line in lines:
        short = len(line) < 60
        if short and RESPONSIBILITY_HEADINGS.search(line):
            section = "resp"
            continue
        if short and REQUIREMENT_HEADINGS.search(line):
            section = "req"
            continue
        if section == "resp" and len(line) >= 25:
            picked.append(line)
    if not picked:  # no headings: sentences before the requirements, minus boilerplate
        for line in lines:
            if REQUIREMENT_HEADINGS.search(line) and len(line) < 60:
                break
            if 25 <= len(line) <= 400 and re.search(r"\b(you|we|will|build|design|own|lead|develop|operate|scale)\b", line, re.I):
                picked.append(line)
    return picked[:25]


def job_level(title: str, description: str) -> int:
    """Seniority from the title, raised or lowered by what the description actually asks for."""
    by_title = title_level(title)
    text = description[:MAX_DESCRIPTION]
    by_text = next((lvl for lvl, rx in SENIORITY_HINTS if re.search(rx, text, re.I)), None)
    years = [int(y) for y in re.findall(r"(\d{1,2})\+?\s*(?:or more )?years", text, re.I) if int(y) < 30]
    by_years = None
    if years:
        need = max(years)
        by_years = 4 if need >= 8 else 3 if need >= 5 else 2 if need >= 2 else 1
    if by_title == 2 and (by_text or by_years):  # untitled level: trust the description
        return max(v for v in (by_text, by_years) if v)
    if by_title in (3, 4) and by_text == 1:
        return 2
    return by_title


def _resp_coverage(items: list[str], evidence: set[str]) -> tuple[float, list[str], list[str]]:
    matched, unmatched = [], []
    for item in items:
        words = terms(item)
        if not words:
            continue
        overlap = len(words & evidence) / len(words)
        (matched if overlap >= 0.34 else unmatched).append(item)
    total = len(matched) + len(unmatched)
    return (len(matched) / total if total else 0.5), matched, unmatched


def context_fit(title: str, description: str, context: TargetContext, resume_text: str = "") -> ContextFit:
    text = f"{title}\n{description[:MAX_DESCRIPTION]}"
    hits = _find(DOMAINS, text)
    title_domains = set(_find(DOMAINS, title))
    # The job's main domain(s): the title's, or those that dominate the description.
    # Domains only mentioned in passing ("LLM metrics" in a UI role) are secondary.
    top = max(hits.values(), default=0)
    primary = title_domains | {d for d, n in hits.items() if n >= 2 and n >= 0.5 * top}
    secondary = {d for d, n in hits.items() if n >= 2} - primary
    job_domains = sorted(primary)
    job_scope = sorted(_find(SCOPE_SIGNALS, text))
    level_found = job_level(title, description)
    resume_domains = set(_find(DOMAINS, resume_text)) if resume_text else set()
    reasons: list[str] = []
    concerns: list[str] = []

    # domain
    wanted = set(context.domains) or resume_domains
    if wanted and (primary or secondary):
        if wanted & primary:
            domain = 1.0
            reasons.append("Domain matches your target: " + ", ".join(sorted(wanted & primary)))
        elif wanted & secondary:
            domain = 0.4
            concerns.append(f"Your target domain ({', '.join(sorted(wanted & secondary))}) is only a side part of this job "
                            f"({', '.join(job_domains) or 'unclear domain'})")
        else:
            domain = 0.0
            concerns.append(f"Domain ({', '.join(job_domains)}) is not what you're targeting ({', '.join(sorted(wanted))})")
    else:
        domain = 0.5
    avoided = set(context.avoid_domains) & primary
    if avoided:
        concerns.append("You asked to avoid: " + ", ".join(sorted(avoided)))

    # responsibilities
    items = responsibilities(description)
    evidence = terms(resume_text) | context.terms
    coverage, matched, unmatched = _resp_coverage(items, evidence)
    if items:
        reasons.append(f"Your resume/target covers {len(matched)} of {len(matched) + len(unmatched)} listed responsibilities")

    # scope
    if context.focus:
        shared_scope = set(context.focus) & set(job_scope)
        scope = len(shared_scope) / len(context.focus)
        if shared_scope:
            reasons.append("System scope you asked for: " + ", ".join(sorted(shared_scope)))
        missing_scope = sorted(set(context.focus) - set(job_scope))
        if missing_scope:
            concerns.append("Posting doesn't show: " + ", ".join(missing_scope))
    else:
        scope = min(1.0, 0.4 + 0.15 * len(job_scope))

    # seniority
    if context.level:
        gap = level_found - context.level
        seniority = 1.0 if gap == 0 else 0.6 if gap == 1 else 0.5 if gap == -1 else 0.1
        text_level = f"{LEVEL_NAMES[level_found]} work (you target {LEVEL_NAMES[context.level]})"
        (reasons if gap == 0 else concerns).append("Seniority: " + text_level)
    else:
        seniority = 0.7

    components = {"domain": domain, "responsibilities": coverage, "scope": scope, "seniority": seniority}
    score = sum(CONTEXT_WEIGHTS[k] * v for k, v in components.items())
    if avoided:
        score = min(score, 30)
    return ContextFit(
        score=int(round(score)),
        components={k: round(v, 2) for k, v in components.items()},
        job_domains=job_domains, job_scope=job_scope, job_level=level_found,
        matched_responsibilities=matched[:5], unmatched_responsibilities=unmatched[:5],
        reasons=reasons, concerns=concerns,
    )


@lru_cache(maxsize=16)
def _resume_file_text(path: str, mtime: float) -> str:
    from app.services.profile import ResumeParseError, resume_to_text

    try:
        return resume_to_text(Path(path).name, Path(path).read_bytes())
    except (OSError, ResumeParseError):
        return ""


def resume_text(resumes: list[dict[str, Any]]) -> str:
    """All uploaded resumes' text (cached per file version)."""
    parts = []
    for entry in resumes:
        path = Path(entry.get("path", ""))
        if path.is_file():
            parts.append(_resume_file_text(str(path), path.stat().st_mtime))
    return "\n".join(parts)
