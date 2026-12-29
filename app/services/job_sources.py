import asyncio
import html
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import httpx

from app.services.normalization import (
    classify_work_mode,
    content_hash,
    detect_country,
    extract_experience,
    required_skills,
)
from app.services.text import html_to_text, parse_salary, truncate_words

USER_AGENT = "Autonomous-Job-Hunter/0.1 (personal job search; public job-board APIs)"
DESCRIPTION_MAX_CHARS = 100_000  # keep the complete posting (application snapshots need it)

SponsorshipStatus = Literal["confirmed", "possible", "unknown", "unavailable"]


@dataclass(frozen=True)
class SponsorshipEvidence:
    status: SponsorshipStatus
    evidence: str | None
    source_url: str | None


@dataclass(frozen=True)
class NormalizedJob:
    external_id: str
    title: str
    company: str
    location: str | None
    country: str | None
    description: str
    salary: str | None
    application_url: str
    source: str
    posted_at: datetime | None = None
    visa_sponsorship: SponsorshipEvidence | None = None
    workplace_type: str | None = None
    board: str | None = None
    relocation_supported: bool | None = None

    @property
    def work_mode(self) -> str:
        return classify_work_mode(self.workplace_type, self.location, self.description)

    def to_database(self) -> dict[str, Any]:
        years, requirement = extract_experience(self.description)
        return {
            "title": self.title,
            "company": self.company,
            "location": self.location,
            "country": self.country,
            "description": self.description,
            "salary": self.salary,
            "application_url": self.application_url,
            "source": self.source,
            "external_id": self.external_id,
            "visa_sponsorship_status": self.visa_sponsorship.status if self.visa_sponsorship else "unknown",
            "visa_sponsorship_evidence": self.visa_sponsorship.evidence if self.visa_sponsorship else None,
            "visa_sponsorship_source_url": self.visa_sponsorship.source_url if self.visa_sponsorship else None,
            "board": self.board,
            "work_mode": self.work_mode,
            "required_skills_json": json.dumps(required_skills(self.title, self.description)),
            "experience_years_min": years,
            "experience_requirements": requirement,
            "posted_at": self.posted_at,
            "relocation_supported": self.relocation_supported,
            "content_hash": content_hash(
                self.title, self.company, self.location, self.description, self.salary, self.application_url
            ),
        }


class SourceError(RuntimeError):
    pass


_SPONSOR_CONTEXT = re.compile(
    r"\b(visas?|sponsor(?:ship|s|ing|ed)?|work (?:authori[sz]ation|permits?)|right to work|"
    r"immigration|relocation)\b",
    re.I,
)
_SPONSOR_RULES: tuple[tuple[SponsorshipStatus, re.Pattern[str]], ...] = (
    (
        "unavailable",
        re.compile(
            r"\b(?:do not|don't|does not|doesn't|will not|won't|unable to|cannot|can't|are not able to|"
            r"is not able to|not in a position to)\s+(?:currently\s+)?(?:provide|offer|support|sponsor)"
            r"[^.;\n]{0,40}?\b(?:visas?|sponsorship|work permits?|immigration)?"
            r"|\bno (?:visa )?sponsorship\b|\bwithout (?:the need for )?(?:visa )?sponsorship\b"
            r"|\bsponsorship (?:is )?not (?:available|offered|provided)\b"
            r"|\bmust (?:already )?(?:have|hold|possess) (?:the |a )?(?:full |existing |valid )?"
            r"(?:right to work|work (?:authori[sz]ation|permit))"
            r"|\bmust be (?:legally )?(?:authori[sz]ed|eligible) to work\b",
            re.I,
        ),
    ),
    (
        "possible",
        re.compile(
            r"\b(?:may|might|could|potentially|can) (?:be able to )?(?:provide|offer|support|sponsor)"
            r"\b[^.;\n]{0,80}\b(?:visas?|sponsorship|work authori[sz]ation|work permits?)\b"
            r"|\b(?:case[- ]by[- ]case|depending on circumstances|where (?:possible|applicable))"
            r"[^.;\n]{0,80}\b(?:visa|sponsor)"
            r"|\b(?:visa|sponsorship)[^.;\n]{0,60}\b(?:case[- ]by[- ]case|may be (?:available|considered))",
            re.I,
        ),
    ),
    (
        "confirmed",
        re.compile(
            r"\b(?:visa sponsorship (?:is )?(?:available|provided|offered)|"
            r"(?:will|can|we) sponsor (?:a |your |work )?visas?|sponsor(?:s|ing)? work visas?|"
            r"(?:offer|provide|including|includes|with) (?:full )?(?:visa|immigration) (?:sponsorship|support)|"
            r"relocation (?:and|&) visa (?:support|sponsorship|assistance)|"
            r"visa (?:and|&) relocation (?:support|assistance))\b",
            re.I,
        ),
    ),
)


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text or "") if part.strip()]


def extract_sponsorship(text: str, source_url: str | None) -> SponsorshipEvidence:
    """Classify visa sponsorship from sentences that actually discuss it.

    Missing information is ``unknown`` -- never ``confirmed``. The exact sentence that
    drove the classification is returned as evidence together with the posting URL.
    """
    relevant = [sentence for sentence in _sentences(text) if _SPONSOR_CONTEXT.search(sentence)]
    for status, pattern in _SPONSOR_RULES:
        for sentence in relevant:
            if pattern.search(sentence):
                return SponsorshipEvidence(status, sentence[:500], source_url)
    return SponsorshipEvidence("unknown", None, None)


_RELOCATION = re.compile(
    r"\brelocation (?:support|assistance|package|allowance|bonus)\b|\bwe (?:offer|provide|support) relocation\b"
    r"|\bhelp (?:you )?relocat",
    re.I,
)


def extract_relocation(text: str) -> bool | None:
    return True if _RELOCATION.search(text or "") else None


def country_from_location(location: str | None) -> str | None:
    return detect_country(location)


async def get_json(
    client: httpx.AsyncClient,
    url: str,
    retries: int = 2,
    timeout: float = 20.0,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = await client.get(url, timeout=timeout)
            if response.status_code == 404:
                raise SourceError(f"HTTP 404 for {url}")
            if response.status_code == 429 or response.status_code >= 500:
                last_error = SourceError(f"HTTP {response.status_code} for {url}")
            elif response.status_code >= 400:
                raise SourceError(f"HTTP {response.status_code} for {url}")
            else:
                return response.json()
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_error = exc
        if attempt < retries:
            await asyncio.sleep(0.5 * (2 ** attempt))
    raise SourceError(str(last_error or f"Request failed: {url}"))


def salary_text(description: str) -> str | None:
    salary = parse_salary(description)
    if not salary:
        return None
    return f"{salary['currency']} {salary['min']:,}-{salary['max']:,}"


def _parse_iso(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _client(client: httpx.AsyncClient | None) -> httpx.AsyncClient:
    return client or httpx.AsyncClient(headers={"User-Agent": USER_AGENT})


async def _fetch(client: httpx.AsyncClient | None, url: str) -> Any:
    if client is not None:
        return await get_json(client, url)
    async with _client(None) as own:
        return await get_json(own, url)


def _build(
    *, source: str, slug: str, item_id: Any, title: str, company: str, location: str,
    description: str, application_url: str, posted_at: datetime | None,
    workplace_type: str | None, country_hints: list[str | None],
) -> NormalizedJob:
    description = truncate_words(description, DESCRIPTION_MAX_CHARS)
    return NormalizedJob(
        external_id=f"{source}:{slug}:{item_id}",
        title=title,
        company=company,
        location=location or None,
        country=detect_country(*country_hints, location),
        description=description,
        salary=salary_text(description),
        application_url=application_url,
        source=source,
        posted_at=posted_at,
        visa_sponsorship=extract_sponsorship(description, application_url),
        workplace_type=workplace_type,
        board=f"{source}:{slug}",
        relocation_supported=extract_relocation(description),
    )


async def fetch_greenhouse(slug: str, client: httpx.AsyncClient | None = None) -> list[NormalizedJob]:
    data = await _fetch(client, f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true")
    jobs: list[NormalizedJob] = []
    for item in data.get("jobs", []) if isinstance(data, dict) else []:
        title = str(item.get("title") or "").strip()
        location = str((item.get("location") or {}).get("name") or "")
        # Greenhouse returns HTML-escaped HTML: unescape first, then strip the tags.
        description = html_to_text(html.unescape(str(item.get("content") or "")))
        application_url = str(item.get("absolute_url") or "")
        if not (title and application_url):
            continue
        offices = [str(office.get("location") or office.get("name") or "") for office in item.get("offices") or []]
        jobs.append(_build(
            source="greenhouse", slug=slug, item_id=item.get("id"), title=title,
            company=str(item.get("company_name") or slug.replace("-", " ").title()),
            location=location, description=description, application_url=application_url,
            posted_at=_parse_iso(item.get("first_published") or item.get("updated_at")),
            workplace_type=None, country_hints=[location, *offices],
        ))
    return jobs


async def fetch_lever(slug: str, client: httpx.AsyncClient | None = None) -> list[NormalizedJob]:
    data = await _fetch(client, f"https://api.lever.co/v0/postings/{slug}?mode=json")
    jobs: list[NormalizedJob] = []
    for item in data if isinstance(data, list) else []:
        categories = item.get("categories") or {}
        location = str(categories.get("location") or "")
        parts = [str(item.get("descriptionPlain") or html_to_text(str(item.get("description") or "")))]
        for section in item.get("lists") or []:
            parts.append(f"{section.get('text') or ''}\n{html_to_text(str(section.get('content') or ''))}")
        parts.append(str(item.get("additionalPlain") or ""))
        title = str(item.get("text") or "").strip()
        application_url = str(item.get("hostedUrl") or item.get("applyUrl") or "")
        if not (title and application_url):
            continue
        created_at = item.get("createdAt")
        jobs.append(_build(
            source="lever", slug=slug, item_id=item.get("id"), title=title,
            company=slug.replace("-", " ").title(), location=location,
            description="\n\n".join(part for part in parts if part.strip()),
            application_url=application_url,
            posted_at=datetime.fromtimestamp(created_at / 1000, tz=timezone.utc)
            if isinstance(created_at, (int, float)) else None,
            workplace_type=item.get("workplaceType"),
            country_hints=[str(item.get("country") or "") or None, location],
        ))
    return jobs


async def fetch_ashby(slug: str, client: httpx.AsyncClient | None = None) -> list[NormalizedJob]:
    data = await _fetch(client, f"https://api.ashbyhq.com/posting-api/job-board/{slug}?includeCompensation=true")
    jobs: list[NormalizedJob] = []
    for item in data.get("jobs", []) if isinstance(data, dict) else []:
        if item.get("isListed") is False:
            continue
        title = str(item.get("title") or "").strip()
        location = str(item.get("location") or "")
        description = str(item.get("descriptionPlain") or "").strip()
        if not description:
            description = html_to_text(str(item.get("descriptionHtml") or item.get("description") or ""))
        application_url = str(item.get("jobUrl") or item.get("applyUrl") or "")
        if not (title and application_url):
            continue
        address = ((item.get("address") or {}).get("postalAddress") or {})
        secondary = [str(loc.get("location") or "") for loc in item.get("secondaryLocations") or [] if isinstance(loc, dict)]
        workplace = item.get("workplaceType") or ("Remote" if item.get("isRemote") else None)
        jobs.append(_build(
            source="ashby", slug=slug, item_id=item.get("id"), title=title,
            company=str(item.get("organizationName") or slug.replace("-", " ").title()),
            location=location, description=description, application_url=application_url,
            posted_at=_parse_iso(item.get("publishedAt")), workplace_type=workplace,
            country_hints=[address.get("addressCountry"), location, *secondary],
        ))
    return jobs


SOURCE_ADAPTERS = {
    "greenhouse": fetch_greenhouse,
    "lever": fetch_lever,
    "ashby": fetch_ashby,
}


async def fetch_boards(boards: list[dict[str, str]]) -> list[NormalizedJob]:
    tasks = [
        (board, SOURCE_ADAPTERS[board["source"]](board["slug"]))
        for board in boards
        if board.get("source") in SOURCE_ADAPTERS
    ]
    results = await asyncio.gather(*(task for _, task in tasks), return_exceptions=True)
    jobs: list[NormalizedJob] = []
    failures: list[str] = []
    for (board, _), result in zip(tasks, results):
        if isinstance(result, list):
            jobs.extend(result)
        elif isinstance(result, Exception):
            failures.append(f"{board['source']}:{board['slug']}: {result}")
    if failures:
        raise SourceError("Job source failures: " + "; ".join(failures))
    return jobs
