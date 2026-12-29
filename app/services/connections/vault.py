"""Encrypted, per-platform session storage.

* One file per platform (``DATA_DIR/connections/<platform>/session.enc``); a platform never
  reads another's file, and only cookies of the platform's own domains are kept in it.
* Contents: the browser's cookies/local storage after YOU logged in. Never a password: the
  agent never reads what you type into the login form.
* Encrypted with Fernet (AES-128-CBC + HMAC). Key: SESSION_ENCRYPTION_KEY, else a key generated
  once into ``DATA_DIR/secrets/session.key`` (owner-only permissions).
* Nothing from a session is ever logged; only counts and expiry dates are reported.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from cryptography.fernet import Fernet, InvalidToken

from app.core.config import settings


def _key() -> bytes:
    if settings.session_encryption_key.strip():
        return settings.session_encryption_key.strip().encode()
    path = settings.data_dir / "secrets" / "session.key"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(Fernet.generate_key())
    return path.read_bytes().strip()


def site_domain(base_url: str) -> str:
    """'https://www.naukri.com' -> 'naukri.com' (the domain whose cookies belong to the platform)."""
    host = (urlparse(base_url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _belongs(cookie_domain: str, domain: str) -> bool:
    cookie_domain = cookie_domain.lstrip(".").lower()
    return cookie_domain == domain or cookie_domain.endswith("." + domain)


class SessionVault:
    def __init__(self, platform: str, base_url: str, auth_cookies: tuple[str, ...] = ()) -> None:
        self.platform = platform
        self.domain = site_domain(base_url)
        self.auth_cookies = auth_cookies
        self.path = settings.data_dir / "connections" / platform / "session.enc"

    def filter(self, state: dict[str, Any]) -> dict[str, Any]:
        """Keep only this platform's cookies/origins: sessions never leak across platforms."""
        cookies = [c for c in state.get("cookies", []) if _belongs(c.get("domain", ""), self.domain)]
        origins = [o for o in state.get("origins", []) if _belongs(urlparse(o.get("origin", "")).hostname or "", self.domain)]
        return {"cookies": cookies, "origins": origins}

    def save(self, state: dict[str, Any]) -> dict[str, Any]:
        kept = self.filter(state)
        token = Fernet(_key()).encrypt(json.dumps(kept).encode())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(token)
        os.replace(temp, self.path)
        return {"cookies": len(kept["cookies"]), "expires_at": self.expires_at(kept)}

    def load(self) -> dict[str, Any] | None:
        if not self.path.is_file():
            return None
        try:
            return json.loads(Fernet(_key()).decrypt(self.path.read_bytes()))
        except (InvalidToken, ValueError):
            return None  # wrong key or damaged: treated as "log in again", never as an error with contents

    def delete(self) -> None:
        self.path.unlink(missing_ok=True)

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    def expires_at(self, state: dict[str, Any] | None = None) -> datetime | None:
        """When the login expires: the platform's auth cookie(s) if present, else the latest persistent cookie."""
        state = state if state is not None else (self.load() or {})
        cookies = state.get("cookies", [])
        auth = [c for c in cookies if c.get("name") in self.auth_cookies] if self.auth_cookies else []
        candidates = [c.get("expires", -1) for c in (auth or cookies)]
        persistent = [e for e in candidates if e and e > 0]
        if not persistent:
            return None  # browser-session cookies only: valid until the site says otherwise
        return datetime.fromtimestamp(min(persistent) if auth else max(persistent), tz=timezone.utc)
