"""Account connections (Naukri, LinkedIn) and the forced Naukri resume refresh.

Runs a real browser (headless) against the fake sites in tests/mock_naukri.py; nothing here
contacts the real Naukri or LinkedIn.
"""

from __future__ import annotations

import hashlib
import threading
import time

import pytest
from sqlalchemy import delete, select

from app.core.config import settings
from app.database.database import init_db, session_scope
from app.database.models import CandidateProfile, PlatformConnection, ResumeRefreshAttempt
from app.database.repository import Repository
from app.services.connections import manager as connections
from app.services.connections.manager import (
    CONNECTED, CONNECTING, DISCONNECTED, LOGIN_REQUIRED, ConnectionError, RefreshInProgress, manager,
)
from app.services.profile import CandidatePreferences
from tests.mock_naukri import MockLinkedIn, MockNaukri, type_credentials
from tests.test_applications import browser_channel, make_docx  # noqa: F401


@pytest.fixture(scope="module")
def sites():
    naukri, linkedin = MockNaukri().start(), MockLinkedIn().start()
    yield naukri, linkedin
    naukri.stop()
    linkedin.stop()


@pytest.fixture
def env(sites, browser_channel, tmp_path, monkeypatch):
    naukri, linkedin = sites
    naukri.mode, naukri.uploads[:], naukri.last_upload_date = "normal", [], None
    linkedin.li_at_max_age, linkedin.requests[:] = 86400, []
    init_db()
    with session_scope() as session:
        for model in (ResumeRefreshAttempt, PlatformConnection, CandidateProfile):
            session.execute(delete(model))
    for name, value in {"naukri_base_url": naukri.base, "linkedin_base_url": linkedin.base, "connection_headless": True,
                        "browser_channel": browser_channel, "connection_login_timeout_seconds": 20,
                        "connection_manual_wait_seconds": 0.5, "naukri_upload_verify_seconds": 6}.items():
        monkeypatch.setattr(settings, name, value)
    connections.reset_managers()
    for platform in ("naukri", "linkedin"):
        manager(platform).vault.delete()
    resume = tmp_path / "resume_primary.docx"
    resume.write_bytes(make_docx("Primary resume for tests"))
    other = tmp_path / "resume_other.docx"
    other.write_bytes(make_docx("Another resume"))
    prefs = CandidatePreferences(countries=["India"], resumes=[
        {"filename": "resume_primary.docx", "path": str(resume), "skills": []},
        {"filename": "resume_other.docx", "path": str(other), "skills": []},
    ], primary_resume="resume_primary.docx")
    with session_scope() as session:
        Repository(session).save_candidate_profile("Test", [], prefs.to_dict())
    yield naukri, linkedin, resume
    for platform in ("naukri", "linkedin"):
        m = manager(platform)
        m._cancel.set()
        m.wait(30)
    connections.reset_managers()


def login(platform: str, timeout: float = 60) -> dict:
    m = manager(platform)
    m.user_simulator = type_credentials
    m.connect()
    m.wait(timeout)
    return m.status()


# ------------------------------------------------------------------ states and isolation
def test_connect_disconnect_transitions_and_platform_isolation(env) -> None:
    naukri, linkedin, _ = env
    assert manager("naukri").status()["status"] == DISCONNECTED
    assert manager("linkedin").status()["status"] == DISCONNECTED

    n = login("naukri")
    assert n["status"] == CONNECTED and n["last_login_at"] and n["last_sync_at"]
    assert n["latest_refresh"]["status"] == "success"
    assert manager("linkedin").status()["status"] == DISCONNECTED  # untouched
    assert not manager("linkedin").vault.exists and manager("naukri").vault.exists

    l = login("linkedin")
    assert l["status"] == CONNECTED and l["latest_refresh"] is None  # no automation on LinkedIn
    assert [r for r in linkedin.requests if "favicon" not in r] == ["GET /login", "POST /checkpoint/lg/login-submit", "GET /feed/"]  # only the login

    # Each vault holds only its own site's cookies, encrypted.
    naukri_state, linkedin_state = manager("naukri").vault.load(), manager("linkedin").vault.load()
    assert {c["name"] for c in naukri_state["cookies"]} == {"nauk_at"}
    assert {c["name"] for c in linkedin_state["cookies"]} == {"li_at"}
    token = naukri_state["cookies"][0]["value"]
    raw = manager("naukri").vault.path.read_bytes()
    assert token.encode() not in raw and b"nauk_at" not in raw
    assert all(b"not-a-real-password" not in manager(p).vault.path.read_bytes() for p in ("naukri", "linkedin"))

    d = manager("naukri").disconnect()
    assert d["status"] == DISCONNECTED and not manager("naukri").vault.exists
    assert manager("linkedin").status()["status"] == CONNECTED and manager("linkedin").vault.exists


def test_sessions_survive_a_restart_and_expired_login_needs_reconnect(env, monkeypatch) -> None:
    _, linkedin, _ = env
    from datetime import timedelta

    linkedin.li_at_max_age = 3600
    assert login("linkedin")["status"] == CONNECTED
    connections.reset_managers()  # like an app restart: state comes from the DB + encrypted file
    connections.recover_after_restart()
    assert manager("linkedin").status()["status"] == CONNECTED
    real_now = connections._now
    monkeypatch.setattr(connections, "_now", lambda: real_now() + timedelta(hours=2))  # the li_at cookie has expired
    status = manager("linkedin").status()
    assert status["status"] == LOGIN_REQUIRED and "expired" in status["detail"]


def test_login_window_closed_or_timed_out(env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "connection_login_timeout_seconds", 2)
    m = manager("naukri")
    m.user_simulator = None  # nobody logs in
    assert m.connect()["status"] == CONNECTING
    with pytest.raises(ConnectionError):
        m.connect()  # one window per platform
    m.wait(30)
    assert m.status()["status"] == DISCONNECTED  # never logged in
    monkeypatch.setattr(settings, "connection_login_timeout_seconds", 20)
    assert login("naukri")["status"] == CONNECTED
    monkeypatch.setattr(settings, "connection_login_timeout_seconds", 2)
    m.user_simulator = None
    m.connect()
    m.wait(30)
    assert m.status()["status"] == LOGIN_REQUIRED  # had logged in before: needs a new login


def test_restart_during_login_or_refresh_is_recovered(env) -> None:
    with session_scope() as session:
        session.add(PlatformConnection(platform="naukri", status=CONNECTING))
        session.add(ResumeRefreshAttempt(platform="naukri", login_session_id="abc", trigger="login", status="in_progress"))
    connections.recover_after_restart()
    assert manager("naukri").status()["status"] == DISCONNECTED
    latest = manager("naukri").status()["latest_refresh"]
    assert latest["status"] == "failure" and latest["intervention"] == "interrupted"


# ------------------------------------------------------------------ discovery never waits for accounts
def test_discovery_runs_while_accounts_are_disconnected_or_logging_in(env, monkeypatch) -> None:
    from app.services import discovery
    from app.services.job_sources import NormalizedJob

    async def fake_board(slug, client=None):
        return [NormalizedJob(external_id="greenhouse:acme:1", title="Senior Backend Engineer", company="Acme",
                              location="Bengaluru, India", country="India", description="Python Go Kafka", salary=None,
                              application_url="https://example.test/job/1", source="greenhouse", board="greenhouse:acme")]

    monkeypatch.setitem(discovery.SOURCE_ADAPTERS, "greenhouse", fake_board)
    monkeypatch.setattr(settings, "connection_login_timeout_seconds", 30)
    naukri_manager = manager("naukri")
    naukri_manager.user_simulator = None
    naukri_manager.connect()  # a login window is open and nobody is logging in
    started = time.monotonic()
    counts = discovery.process_board({"source": "greenhouse", "slug": "acme"}, "run-test")
    assert counts["jobs_seen"] == 1 and time.monotonic() - started < 10
    assert naukri_manager.status()["status"] == CONNECTING  # still waiting, didn't hold discovery up
    assert manager("linkedin").status()["status"] == DISCONNECTED
    naukri_manager.disconnect()


# ------------------------------------------------------------------ forced refresh
def test_every_login_uploads_the_primary_resume_even_if_identical(env) -> None:
    naukri, _, resume = env
    sha = hashlib.sha256(resume.read_bytes()).hexdigest()
    first = login("naukri")
    second = login("naukri")  # Reconnect: same file, same day
    assert [u["sha256"] for u in naukri.uploads] == [sha, sha]
    assert [u["filename"] for u in naukri.uploads] == ["resume_primary.docx"] * 2
    history = manager("naukri").history()
    assert [h["status"] for h in history] == ["success", "success"]
    assert {h["trigger"] for h in history} == {"login"}
    assert history[0]["login_session"] != history[1]["login_session"]  # one refresh per login session
    assert history[0]["resume_id"].startswith("resume_primary.docx · sha256 " + sha[:12])
    assert first["latest_refresh"]["status"] == second["latest_refresh"]["status"] == "success"


def test_concurrent_refreshes_in_one_login_session_are_rejected(env) -> None:
    from playwright.sync_api import sync_playwright

    naukri, _, _ = env
    assert login("naukri")["status"] == CONNECTED
    naukri.mode = "slow"
    m = manager("naukri")
    with session_scope() as session:
        session_id = session.scalars(select(PlatformConnection).where(PlatformConnection.platform == "naukri")).first().login_session_id
    results: list[str] = []
    gate = threading.Barrier(2)

    def run() -> None:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, channel=settings.browser_channel or None)
            page = browser.new_context(storage_state=m.vault.load()).new_page()
            gate.wait()
            try:
                results.append(m.refresh_resume(page, session_id, trigger="retry").status)
            except RefreshInProgress:
                results.append("rejected")
            browser.close()

    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert sorted(results) == ["rejected", "success"]
    assert len(naukri.uploads) == 2  # the login's upload + exactly one of the two concurrent ones
    with session_scope() as session:  # the database refuses a second in-progress row as well
        session.add(ResumeRefreshAttempt(platform="naukri", login_session_id="x", trigger="retry", status="in_progress"))
    from sqlalchemy.exc import IntegrityError

    with pytest.raises(IntegrityError):
        with session_scope() as session:
            session.add(ResumeRefreshAttempt(platform="naukri", login_session_id="x", trigger="retry", status="in_progress"))
    m.user_simulator = None
    m.connect()
    with pytest.raises(ConnectionError):
        m.retry_refresh()  # a window is already open for Naukri
    m.disconnect()


@pytest.mark.parametrize("mode,intervention", [
    ("captcha", "captcha"), ("otp", "otp"), ("confirm", "confirmation"), ("native_confirm", "confirmation"),
    ("error", "upload_error"), ("silent", "unverified"),
])
def test_failed_or_blocked_upload_pauses_notifies_and_recovers(env, mode, intervention) -> None:
    naukri, _, _ = env
    naukri.mode = mode
    status = login("naukri")
    assert status["status"] == CONNECTED  # the login itself worked
    latest = status["latest_refresh"]
    assert (latest["status"], latest["intervention"]) == ("failure", intervention)
    assert status["needs_action"] == intervention  # dashboard banner + card
    if mode in ("captcha", "confirm", "native_confirm"):
        assert naukri.uploads == []  # paused before anything was sent
    naukri.mode = "normal"
    m = manager("naukri")
    m.retry_refresh()
    m.wait(60)
    recovered = m.status()
    assert recovered["latest_refresh"]["status"] == "success" and recovered["latest_refresh"]["trigger"] == "retry"
    assert recovered["needs_action"] is None


def test_logged_out_during_refresh_means_login_required(env) -> None:
    naukri, _, _ = env
    assert login("naukri")["status"] == CONNECTED
    naukri.tokens.clear()  # the site ended the session
    m = manager("naukri")
    m.retry_refresh()
    m.wait(60)
    status = m.status()
    assert status["status"] == LOGIN_REQUIRED and status["latest_refresh"]["intervention"] == "login_required"


def test_missing_or_unsupported_primary_resume_is_a_recorded_failure(env, tmp_path) -> None:
    md = tmp_path / "notes.md"
    md.write_text("not a resume file Naukri accepts")
    prefs = CandidatePreferences(countries=["India"], resumes=[{"filename": "notes.md", "path": str(md), "skills": []}],
                                 primary_resume="notes.md")
    with session_scope() as session:
        Repository(session).save_candidate_profile("Test", [], prefs.to_dict())
    latest = login("naukri")["latest_refresh"]
    assert (latest["status"], latest["intervention"]) == ("failure", "unsupported_resume")


def test_connections_api(env) -> None:
    from fastapi.testclient import TestClient

    from app.api.main import app

    with TestClient(app) as client:
        listed = client.get("/api/connections").json()
        assert [c["platform"] for c in listed["connections"]] == ["naukri", "linkedin"]
        assert {c["status"] for c in listed["connections"]} == {DISCONNECTED}
        assert client.get("/api/connections/facebook").status_code == 404
        assert client.post("/api/connections/naukri/refresh-resume").status_code == 409  # not connected
        assert client.get("/api/connections/naukri/refresh-attempts").json() == {"attempts": []}


def test_dashboard_shows_connection_cards_and_refresh_status(env, monkeypatch) -> None:
    import httpx
    from pathlib import Path

    from fastapi.testclient import TestClient
    from streamlit.testing.v1 import AppTest

    from app.api.main import app

    naukri, _, _ = env
    naukri.mode = "captcha"
    login("naukri")  # connected, refresh paused on a CAPTCHA
    with TestClient(app) as client:
        def via_test_client(method, url, timeout=None, **kwargs):
            return client.request(method, url.replace(settings.resolved_api_base_url, ""), **kwargs)

        monkeypatch.setattr(httpx, "request", via_test_client)
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "dashboard" / "main.py"), default_timeout=60).run()
        assert not at.exception
        assert "Account connections (!)" in [t.label for t in at.tabs]
        text = " ".join(str(m.value) for m in at.markdown) + " ".join(str(s.value) for s in at.subheader) + \
            " ".join(str(w.value) for w in at.warning)
        assert "Naukri" in text and "LinkedIn" in text and "CAPTCHA" in text
        assert "**Status:** Connected" in text and "**Status:** Disconnected" in text
        labels = [b.label for b in at.button]
        assert {"Reconnect", "Disconnect", "Connect", "Retry resume refresh"} <= set(labels)
