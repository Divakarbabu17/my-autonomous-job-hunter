"""LinkedIn connection: status only.

LinkedIn's User Agreement prohibits automated access without its permission, so the agent
does nothing on LinkedIn by itself. It opens the login page in a window on your desktop,
watches only for the moment *you* finish logging in, saves that session (encrypted) and closes
the window. Status afterwards comes from the saved session's expiry, without contacting LinkedIn.

Deliberately independent of naukri.py: no shared session, browser, lock or code path. Nothing
here does job discovery or recruiter messaging.
"""

from __future__ import annotations

import re

from app.core.config import settings
from app.services.connections.platform import Platform


def linkedin() -> Platform:
    return Platform(
        name="linkedin",
        label="LinkedIn",
        base_url=settings.linkedin_base_url,
        login_path="/login",
        logged_in=re.compile(r"^/(feed|in/|mynetwork|jobs|messaging|notifications)", re.I),
        auth_cookies=("li_at",),
        after_login=None,  # nothing automated after you log in
    )
