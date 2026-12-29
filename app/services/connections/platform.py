"""What the connection manager needs to know about one platform."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Platform:
    name: str  # naukri | linkedin
    label: str
    base_url: str
    login_path: str
    logged_in: re.Pattern[str]  # URL path that only a logged-in user reaches
    auth_cookies: tuple[str, ...] = ()
    # Runs in the same window right after a successful login (Naukri: forced resume refresh).
    after_login: Callable[[Any, Any, str], Any] | None = None

    @property
    def login_url(self) -> str:
        return self.base_url.rstrip("/") + self.login_path
