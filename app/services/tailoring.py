import re
from dataclasses import dataclass


FIGURE_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?\s?(?:%|k|m|b|x)?\+?", re.I)
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


@dataclass(frozen=True)
class TruthCheckResult:
    warnings: list[str]
    passed: bool


def normalize(value: str) -> str:
    return re.sub(r"[^\w]+", " ", value.lower(), flags=re.UNICODE).strip()


def figure_key(value: str) -> str:
    return re.sub(r"[\s,$+]", "", value.lower())


def date_key(value: str) -> str:
    value = value.strip().lower()
    if value in {"present", "current", "now", "today"}:
        return "present"
    year_match = re.search(r"\b(?:19|20)\d{2}\b", value)
    if not year_match:
        return value
    year = year_match.group(0)
    slash = re.match(r"^(\d{1,2})/\d{4}$", value)
    month = int(slash.group(1)) - 1 if slash else next(
        (index for index, name in enumerate(MONTHS) if re.search(rf"\b{name}", value)),
        -1,
    )
    return f"{year}-{month + 1:02d}" if month >= 0 else year


def check_tailored_resume(master: dict, tailored: dict, source_text: str = "") -> TruthCheckResult:
    warnings: list[str] = []
    corpus = f"{repr(master).lower()}\n{source_text.lower()}"
    known_figures = {figure_key(item) for item in FIGURE_RE.findall(corpus)}

    for raw in FIGURE_RE.findall(repr(tailored)):
        if figure_key(raw) not in known_figures:
            warnings.append(f'New number "{raw.strip()}" is not in the master resume or source text')

    master_name = normalize(str(master.get("name", "")))
    tailored_name = normalize(str(tailored.get("name", "")))
    if master_name and tailored_name != master_name:
        warnings.append("Tailored name differs from the master resume")

    for experience in tailored.get("experience", []):
        company = str(experience.get("company", ""))
        title = str(experience.get("title", ""))
        match = next(
            (
                item
                for item in master.get("experience", [])
                if normalize(str(item.get("company", ""))) == normalize(company)
            ),
            None,
        )
        if match is None:
            warnings.append(f'Employer "{company}" is not in the master resume')
            continue
        if normalize(str(match.get("title", ""))) != normalize(title):
            warnings.append(f'Title "{title}" at {company} does not match the master resume')
        for key in ("start", "end"):
            tailored_date = str(experience.get(key, "")).strip()
            master_date = str(match.get(key, "")).strip()
            if tailored_date and master_date and date_key(tailored_date) != date_key(master_date):
                warnings.append(f'Date "{tailored_date}" ({key}) at {company} does not match the master resume')

    return TruthCheckResult(warnings=list(dict.fromkeys(warnings)), passed=not warnings)
