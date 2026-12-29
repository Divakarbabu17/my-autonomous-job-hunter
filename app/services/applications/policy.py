"""Whether the agent may automate an employer's application page.

* robots.txt is honoured for every page and frame the agent would automate. If robots.txt
  cannot be read (network error, 5xx), automation is treated as not permitted.
* Pressing Submit additionally requires the site to be listed in ALLOWED_APPLICATION_DOMAINS.
"""

from __future__ import annotations

import threading
import time
import urllib.robotparser
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from app.core.config import settings

AGENT_USER_AGENT = "JobHunterAgent"  # the token matched against robots.txt rules
ROBOTS_CACHE_SECONDS = 3600


@dataclass
class PolicyDecision:
    allowed: bool
    reason: str = ""


_cache: dict[str, tuple[float, urllib.robotparser.RobotFileParser | None]] = {}
_lock = threading.Lock()


def _robots_for(origin: str, client: httpx.Client | None = None) -> urllib.robotparser.RobotFileParser | None:
    now = time.monotonic()
    with _lock:
        cached = _cache.get(origin)
        if cached and now - cached[0] < ROBOTS_CACHE_SECONDS:
            return cached[1]
    parser: urllib.robotparser.RobotFileParser | None = urllib.robotparser.RobotFileParser()
    try:
        owns_client = client is None
        client = client or httpx.Client(timeout=15, follow_redirects=True, headers={"User-Agent": AGENT_USER_AGENT})
        try:
            response = client.get(f"{origin}/robots.txt")
        finally:
            if owns_client:
                client.close()
        if response.status_code in (401, 403):
            parser.disallow_all = True
        elif response.status_code >= 500:
            parser = None  # unknown: do not automate
        elif response.status_code >= 400:
            parser.allow_all = True  # no robots.txt: no restrictions published
        else:
            parser.parse(response.text.splitlines())
    except httpx.HTTPError:
        parser = None
    with _lock:
        _cache[origin] = (now, parser)
    return parser


def clear_cache() -> None:
    with _lock:
        _cache.clear()


def automation_permitted(url: str, client: httpx.Client | None = None) -> PolicyDecision:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return PolicyDecision(False, f"Not a web address the agent can open: {url}")
    origin = f"{parts.scheme}://{parts.netloc}"
    parser = _robots_for(origin, client)
    if parser is None:
        return PolicyDecision(False, f"Could not read {origin}/robots.txt, so automation is not attempted.")
    if not parser.can_fetch(AGENT_USER_AGENT, url):
        return PolicyDecision(False, f"{parts.netloc}'s robots.txt does not allow automated access to this page.")
    return PolicyDecision(True)


def domain_matches(host: str, allowed: str) -> bool:
    host, allowed = host.lower(), allowed.strip().lower()
    if not allowed:
        return False
    if allowed.startswith("."):
        return host == allowed[1:] or host.endswith(allowed)
    return host == allowed


def submission_permitted(url: str, approved_domains: list[str] | None = None) -> PolicyDecision:
    """Pressing Submit needs the site in ALLOWED_APPLICATION_DOMAINS or the user's approved list."""
    host = urlsplit(url).hostname or ""
    if not (settings.domain_allowed(host) or any(domain_matches(host, d) for d in approved_domains or [])):
        return PolicyDecision(
            False,
            f"Automatic submission is not approved for {host}. Apply yourself with the prepared answers, or approve "
            f"the site in Profile → Automatic applications if its terms allow automated applications.",
        )
    return PolicyDecision(True)
