"""Deterministic normalisation of job postings: country, work mode, experience, skills."""

import hashlib
import re

from app.services.skills import extract_skills

# Country -> lowercase aliases (country names, demonyms used in locations, major tech cities).
COUNTRY_ALIASES: dict[str, list[str]] = {
    "India": ["india", "bangalore", "bengaluru", "hyderabad", "pune", "chennai", "mumbai", "delhi",
              "gurgaon", "gurugram", "noida", "kolkata", "ahmedabad"],
    "Germany": ["germany", "deutschland", "berlin", "munich", "münchen", "hamburg", "frankfurt",
                "cologne", "köln", "stuttgart", "düsseldorf"],
    "United Kingdom": ["united kingdom", "uk", "england", "scotland", "london", "manchester",
                       "edinburgh", "cambridge", "bristol", "great britain"],
    "Ireland": ["ireland", "dublin", "cork"],
    "Netherlands": ["netherlands", "amsterdam", "rotterdam", "utrecht", "eindhoven", "the hague"],
    "France": ["france", "paris", "lyon", "toulouse"],
    "Spain": ["spain", "madrid", "barcelona", "valencia"],
    "Portugal": ["portugal", "lisbon", "porto"],
    "Italy": ["italy", "milan", "rome"],
    "Poland": ["poland", "warsaw", "kraków", "krakow", "wroclaw", "wrocław"],
    "Sweden": ["sweden", "stockholm", "gothenburg"],
    "Denmark": ["denmark", "copenhagen", "aarhus"],
    "Finland": ["finland", "helsinki"],
    "Norway": ["norway", "oslo"],
    "Switzerland": ["switzerland", "zurich", "zürich", "geneva", "lausanne"],
    "Austria": ["austria", "vienna"],
    "Belgium": ["belgium", "brussels"],
    "Czech Republic": ["czech", "prague"],
    "Greece": ["greece", "athens"],
    "Romania": ["romania", "bucharest"],
    "Estonia": ["estonia", "tallinn"],
    "Australia": ["australia", "sydney", "melbourne", "brisbane", "perth", "canberra", "adelaide"],
    "Hong Kong": ["hong kong"],
    "Singapore": ["singapore"],
    "Japan": ["japan", "tokyo"],
    "United Arab Emirates": ["united arab emirates", "uae", "dubai", "abu dhabi"],
    "Canada": ["canada", "toronto", "vancouver", "montreal"],
    "United States": ["united states", "usa", "u.s.", "san francisco", "new york", "seattle",
                      "boston", "austin", "chicago", "los angeles", "denver"],
}

ISO_COUNTRIES = {
    "IN": "India", "DE": "Germany", "GB": "United Kingdom", "UK": "United Kingdom", "IE": "Ireland",
    "NL": "Netherlands", "FR": "France", "ES": "Spain", "PT": "Portugal", "IT": "Italy", "PL": "Poland",
    "SE": "Sweden", "DK": "Denmark", "FI": "Finland", "NO": "Norway", "CH": "Switzerland",
    "AT": "Austria", "BE": "Belgium", "CZ": "Czech Republic", "GR": "Greece", "RO": "Romania",
    "EE": "Estonia", "AU": "Australia", "HK": "Hong Kong", "SG": "Singapore", "JP": "Japan",
    "AE": "United Arab Emirates", "CA": "Canada", "US": "United States",
}

EUROPE = {
    "Germany", "United Kingdom", "Ireland", "Netherlands", "France", "Spain", "Portugal", "Italy",
    "Poland", "Sweden", "Denmark", "Finland", "Norway", "Switzerland", "Austria", "Belgium",
    "Czech Republic", "Greece", "Romania", "Estonia",
}

# Regions a user can pick in addition to individual countries.
REGIONS = {"Europe": EUROPE}

SELECTABLE_COUNTRIES = sorted(COUNTRY_ALIASES)

_ALIAS_PATTERNS = [
    (country, re.compile(rf"(?<![a-z]){re.escape(alias)}(?![a-z])"))
    for country, aliases in COUNTRY_ALIASES.items()
    for alias in sorted(aliases, key=len, reverse=True)
]


def detect_country(*texts: str | None) -> str | None:
    """First country recognised in the given texts (checked in order)."""
    for text in texts:
        if not text:
            continue
        stripped = text.strip()
        if stripped.upper() in ISO_COUNTRIES:
            return ISO_COUNTRIES[stripped.upper()]
        lower = stripped.lower()
        for country, pattern in _ALIAS_PATTERNS:
            if pattern.search(lower):
                return country
    return None


def expand_countries(selected: list[str]) -> set[str]:
    """Selected countries plus every country in any selected region (e.g. "Europe")."""
    expanded: set[str] = set()
    for item in selected:
        expanded |= REGIONS.get(item, {item})
    return expanded


def location_in_region(location: str | None, selected: list[str]) -> bool:
    """True for locations like "Remote - EMEA" / "Europe" when Europe is selected."""
    if not location or "Europe" not in selected:
        return False
    return bool(re.search(r"\b(europe|emea|eu)\b", location, re.I))


_REMOTE = re.compile(r"\b(fully remote|100% remote|remote[- ]first|remote)\b", re.I)
_HYBRID = re.compile(r"\bhybrid\b", re.I)
_ONSITE = re.compile(r"\b(on-?site|in[- ]office|office[- ]based)\b", re.I)


def classify_work_mode(workplace_type: str | None, location: str | None, description: str = "") -> str:
    """remote | hybrid | onsite | unknown, preferring the source's structured field."""
    structured = (workplace_type or "").strip().lower().replace("-", "").replace("_", "")
    if structured in {"remote"}:
        return "remote"
    if structured in {"hybrid"}:
        return "hybrid"
    if structured in {"onsite", "inoffice", "office"}:
        return "onsite"
    location = location or ""
    if _HYBRID.search(location):
        return "hybrid"
    if _REMOTE.search(location):
        return "remote"
    head = description[:3000]
    if _HYBRID.search(head):
        return "hybrid"
    if re.search(r"\b(fully remote|100% remote|remote[- ]first|remote position|remote role)\b", head, re.I):
        return "remote"
    if _ONSITE.search(head):
        return "onsite"
    return "unknown"


_YEARS = re.compile(
    r"(\d{1,2})\s*(?:\+|plus)?\s*(?:-|–|to)?\s*(?:\d{1,2}\s*)?(?:\+\s*)?years?(?:'|’)?\s*(?:of\s+)?"
    r"(?:[a-z/&,\- ]{0,40}?)?(?:experience|exp\b|industry|professional|working|software|engineering|in\b)",
    re.I,
)


def extract_experience(description: str) -> tuple[int | None, str | None]:
    """Minimum years of experience requested, plus the sentence that states it."""
    best: tuple[int, str] | None = None
    for match in _YEARS.finditer(description or ""):
        years = int(match.group(1))
        if not 1 <= years <= 25:
            continue
        start = description.rfind("\n", 0, match.start()) + 1
        end = description.find("\n", match.end())
        sentence = " ".join(description[start:end if end != -1 else None].split())[:300]
        if best is None or years < best[0]:
            best = (years, sentence)
    return (best[0], best[1]) if best else (None, None)


def required_skills(title: str, description: str) -> list[str]:
    return extract_skills(f"{title}\n{description}")


def content_hash(*parts: str | None) -> str:
    joined = "\x1f".join(part or "" for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()
