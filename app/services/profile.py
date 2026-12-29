"""Candidate profile: resume text extraction and deterministic profile building.

Nothing here invents experience. Every skill, year count and location comes from the
uploaded resume text; the user then confirms or edits the result in the dashboard.
"""

import io
import re
import zipfile
from dataclasses import asdict, dataclass, field
from typing import Any
from xml.etree import ElementTree

from app.services.normalization import detect_country
from app.services.skills import extract_skills

# The three target profile families. Titles are search targets; core skills define the
# family and weight the match. Families are only suggested when the resume supports them.
FAMILIES: dict[str, dict[str, Any]] = {
    "ai_infrastructure": {
        "name": "AI Infrastructure",
        "titles": [
            "AI Infrastructure Engineer", "ML Infrastructure Engineer", "ML Platform Engineer",
            "AI Platform Engineer", "LLM Inference Engineer", "Machine Learning Engineer, Infrastructure",
            "MLOps Engineer",
        ],
        "core_skills": [
            "vLLM", "LLM Serving", "LLM", "GPU", "CUDA", "PyTorch", "MLOps", "Machine Learning",
            "Triton", "TensorRT", "Ray", "RAG", "Embeddings", "Quantization", "Kubernetes",
            "Python", "Go", "Performance Tuning", "Distributed Systems", "Docker",
        ],
        "signal_skills": {"vLLM", "LLM Serving", "LLM", "GPU", "CUDA", "PyTorch", "MLOps", "Machine Learning"},
    },
    "distributed_systems": {
        "name": "Distributed Systems",
        "titles": [
            "Distributed Systems Engineer", "Senior Software Engineer, Distributed Systems",
            "Infrastructure Engineer", "Platform Engineer", "Cloud Infrastructure Engineer",
            "Site Reliability Engineer", "Software Engineer, Infrastructure", "Storage Engineer",
        ],
        "core_skills": [
            "Distributed Systems", "Go", "C++", "Kafka", "Kubernetes", "Consensus", "Replication",
            "Concurrency", "Microservices", "gRPC", "Storage Systems", "Object Storage", "Linux",
            "Cloud Infrastructure", "Workflow Orchestration", "Observability", "SRE", "AWS", "Terraform",
        ],
        "signal_skills": {"Distributed Systems", "Kafka", "Consensus", "Replication", "Storage Systems", "Kubernetes"},
    },
    "senior_backend": {
        "name": "Senior Backend Engineering",
        "titles": [
            "Senior Backend Engineer", "Backend Engineer", "Senior Software Engineer, Backend",
            "Software Engineer, Backend", "Backend Software Engineer", "Senior Software Engineer",
            "Go Engineer", "Python Engineer",
        ],
        "core_skills": [
            "Go", "Python", "Java", "PostgreSQL", "MySQL", "Redis", "MongoDB", "REST APIs", "gRPC",
            "Microservices", "Kafka", "Docker", "Kubernetes", "FastAPI", "SQL", "AWS",
            "Event-Driven Architecture", "Concurrency", "CI/CD", "Elasticsearch",
        ],
        "signal_skills": {"Go", "Python", "Java", "PostgreSQL", "REST APIs", "gRPC", "Microservices"},
    },
}

SUPPORTED_RESUME_TYPES = (".md", ".txt", ".pdf", ".docx")


class ResumeParseError(ValueError):
    pass


def resume_to_text(filename: str, data: bytes) -> str:
    """Plain text from an uploaded resume (.md, .txt, .pdf or .docx)."""
    name = filename.lower()
    if not data:
        raise ResumeParseError("The uploaded file is empty")
    if name.endswith((".md", ".txt")):
        for encoding in ("utf-8", "utf-16", "cp1252"):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise ResumeParseError("Could not decode the text file")
    if name.endswith(".docx"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                xml = archive.read("word/document.xml")
        except (zipfile.BadZipFile, KeyError) as exc:
            raise ResumeParseError(f"Not a valid .docx file: {exc}") from exc
        namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        root = ElementTree.fromstring(xml)
        paragraphs = [
            "".join(node.text or "" for node in paragraph.iter(f"{namespace}t"))
            for paragraph in root.iter(f"{namespace}p")
        ]
        return "\n".join(paragraph for paragraph in paragraphs if paragraph.strip())
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:  # pypdf raises many exception types for damaged files
            raise ResumeParseError(f"Could not read the PDF: {exc}") from exc
        if not text.strip():
            raise ResumeParseError("The PDF has no extractable text (it may be a scanned image)")
        return text
    raise ResumeParseError(f"Unsupported file type. Use one of: {', '.join(SUPPORTED_RESUME_TYPES)}")


@dataclass
class ExtractedResume:
    filename: str
    name: str | None
    headline: str | None
    years_experience: int | None
    current_location: str | None
    current_country: str | None
    open_to_relocation: bool | None
    skills: list[str]
    text_chars: int
    contact: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"\+?\d[\d ()-]{8,}\d")
_LINKEDIN_RE = re.compile(r"(?:https?://)?(?:[a-z]{2,3}\.)?linkedin\.com/in/[A-Za-z0-9_%-]+/?", re.I)
_GITHUB_RE = re.compile(r"(?:https?://)?github\.com/[A-Za-z0-9_-]+/?", re.I)


def extract_contact(text: str, name: str | None, location: str | None) -> dict[str, str]:
    """Contact details exactly as written in the resume (shown to the user to verify)."""
    head = text[:3000]
    contact: dict[str, str] = {}
    if name:
        parts = name.split()
        contact["first_name"] = parts[0]
        if len(parts) > 1:
            contact["last_name"] = " ".join(parts[1:])
    for key, pattern in (("email", _EMAIL_RE), ("phone", _PHONE_RE), ("linkedin", _LINKEDIN_RE), ("github", _GITHUB_RE)):
        match = pattern.search(head)
        if match:
            value = match.group(0).strip()
            if key in ("linkedin", "github") and not value.lower().startswith("http"):
                value = "https://" + value
            contact[key] = value
    if location:
        contact["city"] = location.split(",")[0].strip()
    return contact


_YEARS_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years|yrs)\b", re.I)
_RELOCATION_RE = re.compile(r"(open to|willing to|happy to|available for) relocat", re.I)
_CONTACT_RE = re.compile(r"@|\+?\d[\d\s-]{7,}|linkedin|github|http", re.I)


def extract_resume(filename: str, text: str) -> ExtractedResume:
    lines = [line.strip().lstrip("#").strip(" *_") for line in text.splitlines() if line.strip()]
    name = lines[0] if lines and len(lines[0]) <= 80 and not _CONTACT_RE.search(lines[0]) else None
    headline = next(
        (line for line in lines[1:6] if 10 <= len(line) <= 160 and not _CONTACT_RE.search(line)),
        None,
    )
    summary_years = [int(match.group(1)) for match in _YEARS_RE.finditer(text[:4000])]
    years = max((y for y in summary_years if 0 < y <= 50), default=None)

    location = None
    for line in lines[:12]:
        parts = [part.strip() for part in re.split(r"[·|•]", line)]
        for part in parts:
            if not _CONTACT_RE.search(part) and detect_country(part):
                location = re.sub(r"\(.*?\)", "", part).strip()
                break
        if location:
            break
    return ExtractedResume(
        filename=filename,
        name=name,
        headline=headline,
        years_experience=years,
        current_location=location,
        current_country=detect_country(location) if location else None,
        open_to_relocation=True if _RELOCATION_RE.search(text[:4000]) else None,
        skills=extract_skills(text),
        text_chars=len(text),
        contact=extract_contact(text, name, location),
    )


def supported_families(skills: list[str], minimum_signals: int = 2) -> list[str]:
    """Families whose signal skills appear in the resume at least ``minimum_signals`` times."""
    owned = set(skills)
    return [
        family
        for family, spec in FAMILIES.items()
        if len(owned & spec["signal_skills"]) >= minimum_signals
    ]


def suggested_titles(families: list[str]) -> list[str]:
    titles: list[str] = []
    for family in families:
        for title in FAMILIES[family]["titles"]:
            if title not in titles:
                titles.append(title)
    return titles


NON_SCORING_PREFERENCES = frozenset({"contact", "contact_verified", "saved_answers", "auto_apply", "auto_submit", "approved_domains", "application_profile", "primary_resume"})


@dataclass
class CandidatePreferences:
    """What the user confirms in the dashboard; stored as CandidateProfile.profile_json."""

    countries: list[str] = field(default_factory=list)
    target_titles: list[str] = field(default_factory=list)
    families: list[str] = field(default_factory=list)
    current_country: str | None = None
    needs_sponsorship: bool = True
    willing_to_relocate: bool = True
    years_experience: int | None = None
    headline: str | None = None
    resumes: list[dict[str, Any]] = field(default_factory=list)
    # What you're looking for, in your words (role, domain, level, architecture focus, what to avoid).
    # Part of scoring: editing it re-scores every job.
    target_context: str = ""
    # The resume used for profile refreshes (e.g. Naukri): a filename from ``resumes``. Empty = latest PDF/DOCX.
    primary_resume: str = ""
    # --- used only for applications (excluded from the scoring version hash) ---
    # first_name, last_name, preferred_name, email, phone, linkedin, github, website, city
    contact: dict[str, str] = field(default_factory=dict)
    contact_verified: bool = False  # set only when the user saves the contact form
    # Answers the user chose to reuse: [{"question": label, "key": normalised, "answer": text}]
    saved_answers: list[dict[str, str]] = field(default_factory=list)
    auto_apply: bool = False  # process "Apply" matches automatically
    auto_submit: bool = False  # submit without waiting for approval when automation is permitted
    approved_domains: list[str] = field(default_factory=list)  # sites the user approved for auto-submit
    # The user's own structured answers (job_application_profile.json): the source of truth for forms.
    application_profile: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidatePreferences":
        known = {key: data[key] for key in cls.__dataclass_fields__ if key in data}
        return cls(**known)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
