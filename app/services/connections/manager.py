"""Account connections: per-platform login state, sessions and the Naukri resume refresh.

States (PlatformConnection.status):
    Disconnected ──Connect──▶ Connecting ──you log in──▶ Connected
    Connecting ──window closed / timed out──▶ Disconnected (never connected) | Login Required
    Connected ──session expired / site logged you out──▶ Login Required ──Reconnect──▶ Connecting
    any ──Disconnect──▶ Disconnected (saved session deleted)

Isolation: each platform has its own manager, lock, thread, browser instance and encrypted
session file. Nothing here is used by job discovery or matching, and every login runs in its
own background thread, so a disconnected or logging-in account never blocks anything else.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.config import settings
from app.core.logging import logger
from app.database.database import session_scope
from app.database.models import CandidateProfile, PlatformConnection, ResumeRefreshAttempt
from app.services.connections import naukri as naukri_site
from app.services.connections.linkedin import linkedin
from app.services.connections.platform import Platform
from app.services.connections.vault import SessionVault

DISCONNECTED, CONNECTING, CONNECTED, LOGIN_REQUIRED = "Disconnected", "Connecting", "Connected", "Login Required"


class ConnectionError(RuntimeError):
    pass


class RefreshInProgress(ConnectionError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()


class PlatformManager:
    def __init__(self, platform: Platform) -> None:
        self.platform = platform
        self.vault = SessionVault(platform.name, platform.base_url, platform.auth_cookies)
        self._lock = threading.Lock()  # connect/disconnect
        self._refresh_lock = threading.Lock()  # one refresh at a time (plus the DB index)
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        # Tests only: plays the user in the login window (fills the mock login form). Never set in the app.
        self.user_simulator: Callable[[Any], None] | None = None

    # ------------------------------------------------------------------ state
    def _row(self, session) -> PlatformConnection:
        row = session.scalars(select(PlatformConnection).where(PlatformConnection.platform == self.platform.name)).first()
        if row is None:
            row = PlatformConnection(platform=self.platform.name, status=DISCONNECTED)
            session.add(row)
            session.flush()
        return row

    def _set(self, **values: Any) -> None:
        with session_scope() as session:
            row = self._row(session)
            for key, value in values.items():
                setattr(row, key, value)

    @property
    def window_open(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict[str, Any]:
        with session_scope() as session:
            row = self._row(session)
            # A saved login that has expired needs a new login (decided from the cookie's expiry,
            # without contacting the site).
            expires = row.session_expires_at
            if row.status == CONNECTED and expires is not None:
                expires = expires if expires.tzinfo else expires.replace(tzinfo=timezone.utc)
                if expires <= _now():
                    row.status, row.status_detail = LOGIN_REQUIRED, "Your saved login has expired: reconnect."
            if row.status == CONNECTED and not self.vault.exists:
                row.status, row.status_detail = LOGIN_REQUIRED, "The saved session is missing: reconnect."
            if row.status == CONNECTING and not self.window_open and not self._lock.locked():
                row.status = LOGIN_REQUIRED if row.last_login_at else DISCONNECTED
                row.status_detail = "The login window was closed before the login finished."
            latest = session.scalars(
                select(ResumeRefreshAttempt).where(ResumeRefreshAttempt.platform == self.platform.name)
                .order_by(ResumeRefreshAttempt.id.desc())
            ).first()
            return {
                "platform": self.platform.name, "label": self.platform.label, "status": row.status,
                "detail": row.status_detail, "needs_action": row.needs_action, "window_open": self.window_open,
                "last_login_at": _iso(row.last_login_at), "last_sync_at": _iso(row.last_sync_at),
                "session_expires_at": _iso(row.session_expires_at),
                "latest_refresh": _attempt_dict(latest) if latest else None,
            }

    # ------------------------------------------------------------------ actions
    def connect(self) -> dict[str, Any]:
        """Open a login window on the desktop; you type your credentials/OTP. Returns immediately."""
        with self._lock:
            if self.window_open:
                raise ConnectionError(f"A {self.platform.label} window is already open: finish or close it first.")
            self._cancel.clear()
            self._set(status=CONNECTING, needs_action=None,
                      status_detail=f"A browser window is open on your desktop: log in to {self.platform.label} there "
                                    "(enter your password and OTP yourself).")
            self._thread = threading.Thread(target=self._login_flow, name=f"connect-{self.platform.name}", daemon=True)
            self._thread.start()
        return self.status()

    reconnect = connect  # a reconnect is a fresh login (and, for Naukri, a fresh forced refresh)

    def disconnect(self) -> dict[str, Any]:
        with self._lock:
            self._cancel.set()
            thread = self._thread
        if thread is not None:
            thread.join(timeout=30)
        self.vault.delete()
        self._set(status=DISCONNECTED, status_detail="Disconnected; the saved session was deleted.", needs_action=None,
                  login_session_id=None, session_expires_at=None)
        logger.info("%s disconnected", self.platform.label)
        return self.status()

    def retry_refresh(self) -> dict[str, Any]:
        """Naukri only: run the forced resume refresh again in a window using the saved login."""
        if self.platform.after_login is None:
            raise ConnectionError(f"{self.platform.label} has no resume refresh.")
        with self._lock:
            if self.window_open:
                raise ConnectionError(f"A {self.platform.label} window is already open: finish or close it first.")
            with session_scope() as session:
                row = self._row(session)
                if row.status != CONNECTED or not row.login_session_id or not self.vault.exists:
                    raise ConnectionError(f"Connect {self.platform.label} first.")
            self._cancel.clear()
            self._thread = threading.Thread(target=self._retry_flow, name=f"refresh-{self.platform.name}", daemon=True)
            self._thread.start()
        return self.status()

    def wait(self, timeout: float = 60) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # ------------------------------------------------------------------ browser flows
    def _launch(self, playwright: Any) -> Any:
        return playwright.chromium.launch(headless=settings.connection_headless, channel=settings.browser_channel or None)

    def _logged_in_page(self, context: Any) -> Any | None:
        domain = self.vault.domain
        for page in context.pages:
            if page.is_closed():
                continue
            parsed = urlparse(page.url)
            host = (parsed.hostname or "").lower()
            if (host == domain or host.endswith("." + domain)) and self.platform.logged_in.match(parsed.path or "/"):
                return page
        return None

    def _wait_for_login(self, context: Any) -> tuple[Any | None, str]:
        deadline = time.monotonic() + settings.connection_login_timeout_seconds
        while time.monotonic() < deadline:
            if self._cancel.is_set():
                return None, "cancelled"
            page = self._logged_in_page(context)
            if page is not None:
                return page, "ok"
            if all(p.is_closed() for p in context.pages):
                return None, "closed"
            time.sleep(0.5)
        return None, "timeout"

    def _wait_for_user(self, context: Any) -> None:
        """After a pause: keep the window open for the user, until they close it (or time runs out)."""
        deadline = time.monotonic() + settings.connection_manual_wait_seconds
        while time.monotonic() < deadline and not self._cancel.is_set():
            if all(p.is_closed() for p in context.pages):
                return
            time.sleep(0.5)

    def _save_session(self, context: Any) -> dict[str, Any]:
        summary = self.vault.save(context.storage_state())
        logger.info("%s session saved (%d cookies)", self.platform.label, summary["cookies"])  # counts only, never values
        return summary

    def _save_session_quietly(self, context: Any) -> None:
        """Re-save after the refresh (cookies may have rotated); the login is already saved if the
        user closed the browser meanwhile."""
        try:
            self._save_session(context)
        except Exception as exc:
            logger.info("%s session not re-saved (%s); the login-time session is kept", self.platform.label, type(exc).__name__)

    def _login_flow(self) -> None:
        from playwright.sync_api import sync_playwright

        try:
            with sync_playwright() as playwright:
                browser = self._launch(playwright)
                try:
                    context = browser.new_context()  # fresh: a real login every time
                    page = context.new_page()
                    page.goto(self.platform.login_url, wait_until="domcontentloaded")
                    if self.user_simulator is not None:
                        self.user_simulator(page)
                    page, outcome = self._wait_for_login(context)
                    if page is None:
                        self._login_failed(outcome)
                        return
                    summary = self._save_session(context)
                    session_id = uuid.uuid4().hex
                    self._set(status=CONNECTED, needs_action=None, login_session_id=session_id, last_login_at=_now(),
                              session_expires_at=summary["expires_at"],
                              status_detail=f"Logged in to {self.platform.label}.",
                              **({"last_sync_at": _now()} if self.platform.after_login is None else {}))
                    logger.info("%s login completed", self.platform.label)
                    if self.platform.after_login is not None:
                        outcome = self.platform.after_login(self, page, session_id)
                        if outcome is not None and outcome.intervention and outcome.intervention != "login_required":
                            self._wait_for_user(context)
                        self._save_session_quietly(context)
                finally:
                    browser.close()
        except Exception as exc:  # the message never contains session data
            logger.warning("%s login flow failed: %s", self.platform.label, type(exc).__name__)
            self._login_failed("error", f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}")

    def _retry_flow(self) -> None:
        from playwright.sync_api import sync_playwright

        try:
            with sync_playwright() as playwright:
                browser = self._launch(playwright)
                try:
                    context = browser.new_context(storage_state=self.vault.load() or None)
                    page = context.new_page()
                    with session_scope() as session:
                        session_id = self._row(session).login_session_id
                    outcome = self.refresh_resume(page, session_id, trigger="retry")
                    if outcome is not None and outcome.intervention and outcome.intervention != "login_required":
                        self._wait_for_user(context)
                    if outcome is None or outcome.intervention != "login_required":
                        self._save_session_quietly(context)
                finally:
                    browser.close()
        except Exception as exc:
            logger.warning("%s refresh flow failed: %s", self.platform.label, type(exc).__name__)

    def _login_failed(self, outcome: str, detail: str | None = None) -> None:
        with session_scope() as session:
            row = self._row(session)
            row.status = LOGIN_REQUIRED if row.last_login_at else DISCONNECTED
            row.status_detail = {
                "closed": "The login window was closed before the login finished.",
                "timeout": f"No login within {int(settings.connection_login_timeout_seconds / 60)} minutes.",
                "cancelled": "Login cancelled.",
            }.get(outcome, detail or "The login could not be completed.")

    # ------------------------------------------------------------------ forced resume refresh
    def refresh_resume(self, page: Any, login_session_id: str, trigger: str):
        """Upload the primary resume (always: no skip for identical files) and verify it."""
        try:
            resume = primary_resume()
        except ConnectionError as exc:
            attempt_id = self._begin_attempt(login_session_id, trigger, None, None)
            outcome = naukri_site.UploadOutcome("failure", "no_resume", str(exc))
            self._finish_attempt(attempt_id, outcome)
            return outcome
        filename, media_type, content = resume
        attempt_id = self._begin_attempt(login_session_id, trigger, filename, hashlib.sha256(content).hexdigest())
        try:
            outcome = naukri_site.upload_resume(page, self.platform.base_url, filename, media_type, content)
        except Exception as exc:
            outcome = naukri_site.UploadOutcome("failure", "upload_error", f"{type(exc).__name__} during upload")
        self._finish_attempt(attempt_id, outcome)
        return outcome

    def _begin_attempt(self, login_session_id: str, trigger: str, filename: str | None, sha256: str | None) -> int:
        if not self._refresh_lock.acquire(blocking=False):
            raise RefreshInProgress("A resume refresh is already running for this login session.")
        try:
            with session_scope() as session:
                running = session.scalars(select(ResumeRefreshAttempt).where(
                    ResumeRefreshAttempt.platform == self.platform.name,
                    ResumeRefreshAttempt.login_session_id == login_session_id,
                    ResumeRefreshAttempt.status == "in_progress")).first()
                if running is not None:
                    raise RefreshInProgress("A resume refresh is already running for this login session.")
                attempt = ResumeRefreshAttempt(platform=self.platform.name, login_session_id=login_session_id,
                                               trigger=trigger, resume_filename=filename, resume_sha256=sha256)
                session.add(attempt)
                session.flush()
                return attempt.id
        except IntegrityError as exc:  # another process got there first
            self._refresh_lock.release()
            raise RefreshInProgress("A resume refresh is already running for this login session.") from exc
        except Exception:
            self._refresh_lock.release()
            raise

    def _finish_attempt(self, attempt_id: int, outcome) -> None:
        try:
            with session_scope() as session:
                attempt = session.get(ResumeRefreshAttempt, attempt_id)
                attempt.status, attempt.intervention = outcome.status, outcome.intervention
                attempt.detail, attempt.finished_at = outcome.detail, _now()
                row = self._row(session)
                if outcome.status == "success":
                    row.last_sync_at, row.needs_action = _now(), None
                elif outcome.intervention == "login_required":
                    row.status, row.status_detail, row.needs_action = LOGIN_REQUIRED, outcome.detail, None
                else:
                    row.needs_action = outcome.intervention
            logger.info("%s resume refresh: %s%s", self.platform.label, outcome.status,
                        f" ({outcome.intervention})" if outcome.intervention else "")
        finally:
            self._refresh_lock.release()

    def history(self, limit: int = 20) -> list[dict[str, Any]]:
        with session_scope() as session:
            rows = session.scalars(select(ResumeRefreshAttempt).where(ResumeRefreshAttempt.platform == self.platform.name)
                                   .order_by(ResumeRefreshAttempt.id.desc()).limit(limit)).all()
            return [_attempt_dict(r) for r in rows]


def _attempt_dict(a: ResumeRefreshAttempt) -> dict[str, Any]:
    return {
        "id": a.id, "trigger": a.trigger, "status": a.status, "intervention": a.intervention, "detail": a.detail,
        "resume": a.resume_filename, "resume_id": f"{a.resume_filename} · sha256 {a.resume_sha256[:12]}" if a.resume_sha256 else a.resume_filename,
        "login_session": (a.login_session_id or "")[:8], "started_at": _iso(a.started_at), "finished_at": _iso(a.finished_at),
    }


def primary_resume() -> tuple[str, str, bytes]:
    """The resume selected as primary in the Profile tab (else the latest PDF/DOCX upload)."""
    from app.services.profile import CandidatePreferences

    with session_scope() as session:
        profile = session.scalars(select(CandidateProfile)).first()
        prefs = CandidatePreferences.from_dict(json.loads(profile.profile_json)) if profile and profile.profile_json else None
    if prefs is None or not prefs.resumes:
        raise ConnectionError("No resume uploaded: upload one in the Profile tab.")
    entries = [r for r in prefs.resumes if Path(r.get("path", "")).is_file()]
    if prefs.primary_resume:
        chosen = next((r for r in entries if r.get("filename") == prefs.primary_resume), None)
        if chosen is None:
            raise ConnectionError(f"The primary resume {prefs.primary_resume} is no longer stored: choose another in the Profile tab.")
    else:
        usable = [r for r in entries if Path(r["path"]).suffix.lower() in naukri_site.ACCEPTED_TYPES]
        if not usable:
            raise ConnectionError("No PDF/DOCX resume uploaded: Naukri needs one (Profile tab).")
        chosen = usable[-1]
    filename = chosen.get("filename") or Path(chosen["path"]).name
    return filename, mimetypes.guess_type(filename)[0] or "application/octet-stream", Path(chosen["path"]).read_bytes()


_MANAGERS: dict[str, PlatformManager] = {}
_FACTORIES = {"naukri": naukri_site.naukri, "linkedin": linkedin}


def manager(name: str) -> PlatformManager:
    if name not in _FACTORIES:
        raise KeyError(name)
    if name not in _MANAGERS:
        _MANAGERS[name] = PlatformManager(_FACTORIES[name]())
    return _MANAGERS[name]


def reset_managers() -> None:
    """Tests: rebuild managers so changed settings (base URLs) take effect."""
    _MANAGERS.clear()


def recover_after_restart() -> None:
    """At startup: no window survives a restart, and an unfinished refresh is a failure."""
    with session_scope() as session:
        for row in session.scalars(select(PlatformConnection).where(PlatformConnection.status == CONNECTING)):
            row.status = LOGIN_REQUIRED if row.last_login_at else DISCONNECTED
            row.status_detail = "The app restarted while the login window was open."
        for attempt in session.scalars(select(ResumeRefreshAttempt).where(ResumeRefreshAttempt.status == "in_progress")):
            attempt.status, attempt.intervention, attempt.finished_at = "failure", "interrupted", _now()
            attempt.detail = "The app restarted during the upload: use Retry resume refresh."
