import html
import re


REMOTE_LOCATION_RE = re.compile(r"\b(remote|anywhere|work from home|wfh|distributed|worldwide)\b", re.I)
REMOTE_TEXT_RE = re.compile(
    r"\b(fully remote|100% remote|remote[- ]first|remote[- ]friendly|"
    r"working remotely|remote position|remote role)\b",
    re.I,
)
RANGE_RE = re.compile(
    r"([$€£])\s*(\d[\d,]*(?:\.\d+)?)\s*(k)?\s*(?:-|–|—|to)\s*([$€£]?)\s*"
    r"(\d[\d,]*(?:\.\d+)?)\s*(k)?",
    re.I,
)
CURRENCY = {"$": "USD", "€": "EUR", "£": "GBP"}


def html_to_text(value: str) -> str:
    if not value:
        return ""
    value = re.sub(r"<(script|style)\b[^>]*>[\s\S]*?</\1>", " ", value, flags=re.I)
    value = re.sub(r"<br\s*/?>", "\n", value, flags=re.I)
    value = re.sub(r"<li\b[^>]*>", "\n- ", value, flags=re.I)
    value = re.sub(r"</(p|div|h[1-6]|ul|ol|tr|table|section|blockquote)>", "\n\n", value, flags=re.I)
    value = re.sub(r"<[^>]+>", "", value)
    value = html.unescape(value)
    value = re.sub(r"[ \t\f\v\r]+", " ", value)
    value = re.sub(r" ?\n ?", "\n", value)
    return re.sub(r"\n{3,}", "\n\n", value).strip()


def truncate_words(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    cut = value[:max_chars]
    match = re.search(r"\s\S*$", cut)
    if match and match.start() > max_chars * 0.6:
        cut = cut[:match.start()]
    return cut.rstrip() + "..."


def detect_remote(location: str, text: str = "") -> bool:
    if re.search(r"\bhybrid\b", location, re.I) and not re.search(r"remote.*remote", location, re.I):
        return False
    if re.search(r"\b(?:not|non)(?: a)?[- ]?remote\b", text, re.I):
        return False
    if REMOTE_LOCATION_RE.search(location):
        return True
    return bool(REMOTE_TEXT_RE.search(text[:4000]))


def parse_salary(text: str) -> dict[str, int | str] | None:
    match = RANGE_RE.search(text or "")
    if not match:
        return None

    def number(raw: str, suffix: str | None) -> int:
        value = float(raw.replace(",", ""))
        return round(value * 1000 if suffix else value)

    minimum = number(match.group(2), match.group(3))
    maximum = number(match.group(5), match.group(6))
    if minimum < 1000 or maximum < minimum or maximum > 3_000_000:
        return None
    symbol = match.group(1)
    return {"min": minimum, "max": maximum, "currency": CURRENCY[symbol]}
