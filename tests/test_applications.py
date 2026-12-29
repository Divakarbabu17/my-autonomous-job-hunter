"""Phase 4: application execution, human-action workflow and permanent application history.

Browser tests drive a real Chromium/Edge (Playwright) against the mocked careers site in
tests/mock_ats.py; nothing here touches a real employer.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from sqlalchemy import delete, select

from app.core.config import settings
from app.database.database import init_db, session_scope
from app.database.models import (
    Application,
    ApplicationDocument,
    ApplicationEvent,
    AuditLog,
    CandidateProfile,
    DiscoveryHistory,
    ImmutableRecordError,
    Job,
    JobMatch,
    JobSnapshot,
    PendingTask,
)
from app.database.repository import Repository
from app.services.applications import pipeline, policy
from app.services.applications.answers import ApplicantContext, build_plan
from app.services.applications.executor import ExecutionResult, PlaywrightExecutor, TransientApplicationError
from app.services.applications.forms import parse_form
from app.services.profile import CandidatePreferences
from tests.mock_ats import MockATS, form_page

RESUME_TEXT = "Test Candidate. Senior backend engineer: Python, Go, Kafka, Kubernetes, PostgreSQL."


def make_docx(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        archive.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>",
        )
    return buffer.getvalue()


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def ats():
    server = MockATS().start()
    yield server
    server.stop()


@pytest.fixture(scope="session")
def browser_channel():
    """Bundled Chromium (Docker) or installed Edge/Chrome (Windows dev machine)."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        for channel in ("", "msedge", "chrome"):
            try:
                p.chromium.launch(headless=True, channel=channel or None).close()
                return channel
            except Exception:
                continue
    pytest.skip("No Playwright-compatible browser available")


@pytest.fixture
def clean(tmp_path, monkeypatch):
    init_db()
    with session_scope() as session:
        for model in (ApplicationDocument, JobSnapshot, ApplicationEvent, Application, JobMatch,
                      DiscoveryHistory, PendingTask, AuditLog, CandidateProfile, Job):
            session.execute(delete(model))
    policy.clear_cache()
    monkeypatch.setattr(settings, "allowed_application_domains", "127.0.0.1")
    monkeypatch.setattr(settings, "app_mode", "controlled_automatic")
    monkeypatch.setattr(settings, "browser_timeout_seconds", 3)
    monkeypatch.setattr(settings, "max_applications_per_day", 10)
    resume = tmp_path / "resume_backend.docx"
    resume.write_bytes(make_docx(RESUME_TEXT))
    yield tmp_path
    pipeline.set_executor_factory(PlaywrightExecutor)


def save_profile(tmp_path, *, verified=True, resume_suffix=".docx", saved_answers=None, auto_apply=False,
                 auto_submit=False, approved_domains=None, contact=None, application_profile=None):
    path = tmp_path / f"resume_backend{resume_suffix}"
    if not path.exists():
        path.write_bytes(make_docx(RESUME_TEXT) if resume_suffix == ".docx" else RESUME_TEXT.encode())
    prefs = CandidatePreferences(
        countries=["Europe"], families=["senior_backend"], current_country="India", years_experience=11,
        headline="Senior Backend Engineer", willing_to_relocate=True,
        resumes=[{"filename": path.name, "path": str(path), "skills": ["Python", "Go", "Kafka", "PostgreSQL"]}],
        contact={"first_name": "Test", "last_name": "Candidate", "email": "test@example.test",
                 "phone": "+91 98765 43210", "linkedin": "https://linkedin.com/in/test-candidate", "city": "Bangalore"},
        contact_verified=verified, saved_answers=saved_answers or [], auto_apply=auto_apply,
        auto_submit=auto_submit, approved_domains=approved_domains or [],
        application_profile=application_profile or {},
    )
    if contact is not None:
        prefs.contact = contact
    with session_scope() as session:
        Repository(session).save_candidate_profile("Test Candidate", ["Python", "Go", "Kafka", "PostgreSQL"], prefs.to_dict())


def make_job(url: str, company="Acme", title="Senior Backend Engineer", score=90, description="Build APIs in Python and Go.") -> int:
    with session_scope() as session:
        job = Job(title=title, company=company, location="Berlin, Germany", country="Germany", application_url=url,
                  description=description, source="greenhouse", board="greenhouse:acme",
                  required_skills_json=json.dumps(["Python", "Go", "Kafka"]))
        session.add(job)
        session.flush()
        session.add(JobMatch(job_id=job.id, match_score=score, recommendation="Apply" if score >= 70 else "Review",
                             matching_skills_json=json.dumps(["Python", "Go", "Kafka"]), profile_family="senior_backend"))
        return job.id


def run(application_id: int, action: str = "prepare", channel: str = "", timeout: float = 15) -> str:
    return pipeline.process_application(application_id, action, PlaywrightExecutor(headless=True, channel=channel, timeout_seconds=timeout))


def app_row(application_id: int) -> dict:
    with session_scope() as session:
        a = session.get(Application, application_id)
        return {c.name: getattr(a, c.name) for c in Application.__table__.columns}


# ------------------------------------------------------------------ form understanding (no browser)
def test_form_parser_reads_fields_roles_and_requirements() -> None:
    schema = parse_form(form_page("custom").decode(), "http://x/jobs/custom")
    fields = {f.key: f for f in schema.fields}
    assert {f.key: f.role for f in schema.fields} == {
        "first_name": "first_name", "last_name": "last_name", "email": "email", "phone": "phone",
        "resume": "resume", "linkedin": "linkedin", "cover_letter": "cover_letter", "gender": "eeo",
        "why": "custom", "heard": "how_heard",
    }
    assert fields["resume"].kind == "file" and fields["resume"].required
    assert not fields["linkedin"].required and not fields["cover_letter"].required
    assert fields["heard"].options == ["LinkedIn", "Company website", "Referral"]
    assert schema.blocker is None and schema.has_submit


@pytest.mark.parametrize("name, kind", [("captcha", "captcha")])
def test_form_parser_detects_captcha(name, kind) -> None:
    assert parse_form(form_page(name).decode()).blocker[0] == kind


@pytest.mark.parametrize("label, role", [
    # Real labels seen on Greenhouse/Lever forms on 2026-12-29
    ("Name of the current firm you're part of?", "current_company"),  # must never get the candidate's name
    ("Most Recent Employer", "current_company"),
    ("Who is your current or previous employer?", "current_company"),
    ("If this role offers the option to work from a remote location, do you plan to work remotely?", "custom"),
    ("Are you currently located in the Bay Area?", "custom"),
    ("Location (City)", "city"),
    ("What is your current or previous job title?", "current_title"),
    ("Most Recent Job Title", "current_title"),
    ("Full name", "full_name"),
    ("Name", "full_name"),
    ("Preferred First Name", "preferred_name"),
    ("Salary Expectation", "salary"),
    ("Are you legally authorized to work in the country for which you are applying?", "work_authorization"),
    ("Will you now or in the future require immigration sponsorship?", "sponsorship"),
    ("Exercise Submission (Shared URL)", "custom"),  # Ashby/Perplexity: not the candidate's website
    ("Portfolio / Website", "website"),
])
def test_real_world_labels_get_the_right_role(label, role) -> None:
    from app.services.applications.forms import classify
    assert classify(label, "", "text") == role


def test_form_parser_detects_login_and_real_world_legal_questions() -> None:
    login = parse_form('<form><input name="username"><input name="password" type="password"><button>Go</button></form>')
    assert login.blocker[0] == "login"
    # Labels taken from a real Greenhouse form (Databricks, 2026-12-29)
    html = """<form>
    <label for="q1">Please confirm whether any of the below applies to you. Select all that apply.</label><select id="q1" name="q1" required><option>None of the above</option></select>
    <label for="q2">Do you currently or have you previously worked for Databricks in the past?</label><select id="q2" name="q2" required><option>Yes</option><option>No</option></select>
    <label for="q3">Will you now or in the future require visa sponsorship?</label><select id="q3" name="q3" required><option>Yes</option><option>No</option></select>
    </form>"""
    roles = {f.key: f.role for f in parse_form(html).fields}
    assert roles == {"q1": "legal", "q2": "legal", "q3": "sponsorship"}


def _context(**overrides) -> ApplicantContext:
    base = dict(contact={"first_name": "Test", "last_name": "Candidate", "email": "t@example.test", "phone": "+1 555 0100"},
                contact_verified=True, full_name="Test Candidate", headline="Backend Engineer", years_experience=11,
                skills=["Python", "Go"], resumes=[], saved_answers=[], willing_to_relocate=True)
    base.update(overrides)
    return ApplicantContext(**base)


def test_plan_never_invents_answers(tmp_path) -> None:
    resume = tmp_path / "r.pdf"
    resume.write_bytes(b"%PDF-1.4 test")
    schema = parse_form(form_page("custom").decode())
    plan = build_plan(schema, _context(resumes=[{"filename": "r.pdf", "path": str(resume), "skills": ["Go"]}]),
                      company="Acme", title="Engineer", job_skills=["Go"], matching_skills=["Go"])
    answered = {a.key: (a.value, a.source) for a in plan.answers}
    assert answered["first_name"] == ("Test", "profile") and answered["resume"] == ("r.pdf", "document")
    assert "linkedin" not in answered  # optional and unknown: left blank, not guessed
    assert "cover_letter" not in answered  # optional: not generated
    assert "gender" not in answered  # optional demographic: left blank
    assert {p.key: p.reason for p in plan.pending} == {"why": "custom_question", "heard": "custom_question"}


def test_plan_requires_verified_contact_and_pdf_or_docx_resume(tmp_path) -> None:
    schema = parse_form(form_page("simple").decode())
    unverified = build_plan(schema, _context(contact_verified=False), company="A", title="T", job_skills=[], matching_skills=[])
    assert not any(a.source == "profile" for a in unverified.answers)  # nothing personal typed anywhere
    assert {p.key for p in unverified.pending} == {"first_name", "last_name", "email", "phone", "resume"}
    assert all(p.reason == "missing_information" for p in unverified.pending)
    md = tmp_path / "resume.md"
    md.write_text("# resume")
    plan = build_plan(schema, _context(resumes=[{"filename": "resume.md", "path": str(md)}]),
                      company="A", title="T", job_skills=[], matching_skills=[])
    assert [p.key for p in plan.pending] == ["resume"] and "PDF or DOCX" in plan.pending[0].explanation


def test_saved_answers_match_by_wording_meaning_and_country() -> None:
    from app.services.applications.memory import make_entry

    html = """<form>
    <label for="h">How did you hear about this job?</label><select id="h" name="h" required><option>LinkedIn</option><option>Referral</option></select>
    <label for="e">Most Recent Employer</label><input id="e" name="e" required>
    <label for="s">Will you now or in the future require immigration sponsorship?</label><select id="s" name="s" required><option>Yes</option><option>No</option></select>
    <label for="w">Are you legally authorized to work in the country for which you are applying?</label><select id="w" name="w" required><option>Yes</option><option>No</option></select>
    </form>"""
    saved = [
        make_entry("How did you hear about this job?", "LinkedIn", "how_heard"),
        make_entry("Current company", "Example Corp", "current_company"),  # different wording, same meaning
        make_entry("Will you require visa sponsorship?", "Yes", "sponsorship", "Germany"),
        make_entry("Are you authorized to work here?", "No", "work_authorization", "Germany"),
    ]
    schema = parse_form(html)
    germany = build_plan(schema, _context(saved_answers=saved), company="A", title="T", job_skills=[], matching_skills=[], job_country="Germany")
    assert {a.key: (a.value, a.source) for a in germany.answers} == {
        "h": ("LinkedIn", "saved"), "e": ("Example Corp", "saved"), "s": ("Yes", "saved"), "w": ("No", "saved"),
    }
    assert germany.pending == []
    india = build_plan(schema, _context(saved_answers=saved), company="A", title="T", job_skills=[], matching_skills=[], job_country="India")
    assert {p.key for p in india.pending} == {"s", "w"}  # Germany's answers are not reused for India


def test_declarations_reused_only_when_opted_in_and_only_for_identical_wording() -> None:
    from app.services.applications.memory import make_entry

    generic = '<form><input type="checkbox" id="c" name="c" value="yes" required><label for="c">I certify that the information provided is true and complete</label></form>'
    specific = '<form><input type="checkbox" id="p" name="p" value="yes" required><label for="p">I confirm that I have read the Celonis Privacy Notice</label></form>'
    saved = [make_entry("I certify that the information provided is true and complete", "yes", "legal")]
    plan = build_plan(parse_form(generic), _context(saved_answers=saved), company="A", title="T", job_skills=[], matching_skills=[])
    assert [(a.key, a.value, a.source) for a in plan.answers] == [("c", "yes", "saved")]
    other = build_plan(parse_form(specific), _context(saved_answers=saved), company="A", title="T", job_skills=[], matching_skills=[])
    assert [p.reason for p in other.pending] == ["legal"]


def test_cover_letter_uses_only_verified_facts(tmp_path) -> None:
    html = '<form><label for="c">Cover letter *</label><textarea id="c" name="c" required></textarea></form>'
    plan = build_plan(parse_form(html), _context(), company="Acme", title="Staff Engineer",
                      job_skills=["Go", "Rust"], matching_skills=["Go", "Rust"])
    letter = plan.cover_letter_text
    assert "Staff Engineer" in letter and "Acme" in letter and "11+ years" in letter
    assert "Go" in letter and "Rust" not in letter  # Rust is not in the candidate's skills


def test_pending_summary_reads_naturally() -> None:
    from app.services.applications.answers import ApplicationPlan, PendingQuestion
    from app.services.applications.executor import describe_pending
    plan = ApplicationPlan(pending=[
        PendingQuestion("e", "Email", "email", "email", [], "missing_information", "Confirm your contact details in the Profile tab."),
        PendingQuestion("c", "Most Recent Employer", "current_company", "text", [], "custom_question", "x"),
    ])
    assert describe_pending(plan) == ("Complete your Profile (Confirm your contact details in the Profile tab) "
                                      "and answer 1 question(s): Most Recent Employer.")


def test_known_ats_job_pages_go_straight_to_the_form() -> None:
    from app.services.applications.executor import application_form_url
    ashby = "https://jobs.ashbyhq.com/Perplexity/190962f1-a955-4690-8025-6943dcbf063c"
    lever = "https://jobs.lever.co/zeta/803792f5-0e9c-45bc-82ce-c0a552ce0cf8"
    assert application_form_url(ashby) == ashby + "/application"
    assert application_form_url(lever) == lever + "/apply"
    assert application_form_url(lever + "/apply") == lever + "/apply"
    other = "https://job-boards.greenhouse.io/celonis/jobs/7791303003"
    assert application_form_url(other) == other


def test_policy_honours_robots_and_domain_allowlist(monkeypatch) -> None:
    policy.clear_cache()
    robots = "User-agent: *\nDisallow: /embed/\n"

    def handler(request):
        return httpx.Response(200, text=robots) if request.url.path == "/robots.txt" else httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert policy.automation_permitted("https://boards.example/acme/jobs/1", client).allowed
    assert not policy.automation_permitted("https://boards.example/embed/job_app?id=1", client).allowed
    policy.clear_cache()
    broken = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    assert not policy.automation_permitted("https://down.example/jobs/1", broken).allowed
    monkeypatch.setattr(settings, "allowed_application_domains", ".greenhouse.io")
    assert policy.submission_permitted("https://job-boards.greenhouse.io/x").allowed
    assert not policy.submission_permitted("https://jobs.lever.co/x").allowed


# ------------------------------------------------------------------ browser: real execution on the mock site
def test_simple_form_submitted_verified_and_fully_recorded(clean, ats, browser_channel) -> None:
    save_profile(clean)
    job_id = make_job(f"{ats.base}/jobs/simple")
    app_id = pipeline.queue_application(job_id)["id"]
    before = len(ats.submissions)
    assert run(app_id, channel=browser_channel) == "Applied"

    sent = ats.submissions[before:]
    assert len(sent) == 1
    assert sent[0]["fields"]["first_name"] == "Test" and sent[0]["fields"]["email"] == "test@example.test"
    assert sent[0]["files"] == {"resume": "resume_backend.docx"}
    assert sent[0]["fields"].get("gender", "") == ""  # optional demographic question left blank

    row = app_row(app_id)
    assert row["submission_method"] == "automated" and row["confirmation_reference"].startswith("ACME-")
    assert row["submitted_at"] is not None and row["approved_at"] is not None
    with session_scope() as session:
        docs = {d.kind: d for d in session.scalars(select(ApplicationDocument).where(ApplicationDocument.application_id == app_id))}
        snapshot = session.scalars(select(JobSnapshot).where(JobSnapshot.application_id == app_id)).one()
        assert docs["resume"].content == (clean / "resume_backend.docx").read_bytes()
        assert docs["resume"].sha256 == row["resume_sha256"]
        assert docs["confirmation_screenshot"].content[:4] == b"\x89PNG"
        assert snapshot.description == "Build APIs in Python and Go." and snapshot.company == "Acme"
        statuses = [e.status for e in Repository(session).application_history(app_id)]
    assert statuses == ["Queued", "Preparing", "Submitting", "Applied"]


@pytest.mark.parametrize("page, kind", [
    ("captcha", "captcha"),
    ("login", "login"),
    ("legal", "legal"),
    ("custom", "custom_question"),
])
def test_human_action_required_and_nothing_submitted(clean, ats, browser_channel, page, kind) -> None:
    save_profile(clean)
    app_id = pipeline.queue_application(make_job(f"{ats.base}/jobs/{page}"))["id"]
    before = len(ats.submissions)
    assert run(app_id, channel=browser_channel) == "Human Action Required"
    assert len(ats.submissions) == before  # never submitted
    row = app_row(app_id)
    assert row["human_action_kind"] == kind and row["human_action_reason"]


def test_captcha_form_still_gets_answers_prepared_for_the_user(clean, ats, browser_channel) -> None:
    save_profile(clean)
    app_id = pipeline.queue_application(make_job(f"{ats.base}/jobs/captcha"))["id"]
    before = len(ats.submissions)
    assert run(app_id, channel=browser_channel) == "Human Action Required"
    assert len(ats.submissions) == before
    row = app_row(app_id)
    assert row["human_action_kind"] == "captcha" and "answers are prepared" in row["human_action_reason"]
    answers = {a["key"]: a["value"] for a in json.loads(row["answers_json"])}
    assert answers["first_name"] == "Test" and answers["resume"] == "resume_backend.docx"
    with session_scope() as session:
        kinds = [d.kind for d in session.scalars(select(ApplicationDocument).where(ApplicationDocument.application_id == app_id))]
    assert kinds == ["resume"]
    pipeline.mark_submitted_manually(app_id, reference="R-1")  # the user finishes it on the site
    assert app_row(app_id)["status"] == "Applied" and app_row(app_id)["resume_sha256"]


def test_lever_style_question_labels_are_read_from_the_page() -> None:
    html = """<form><ul>
    <li><div class="application-label"><div class="text">Full name<span class="required">✱</span></div></div>
        <div class="application-field"><input name="name" required></div></li>
    <li><div class="application-label"><div class="text">Why are you interested in Zeta?<span class="required">✱</span></div></div>
        <div class="application-field"><textarea name="cards[abc][field0]" placeholder="Type your response" required></textarea></div></li>
    <li><label>Current company <span>✱</span><input name="org" required></label></li></ul></form>"""
    assert [(f.label, f.role) for f in parse_form(html).fields] == [
        ("Full name", "full_name"), ("Why are you interested in Zeta?", "custom"), ("Current company", "current_company"),
    ]


def test_robots_disallowed_page_is_not_automated(clean, ats, browser_channel) -> None:
    save_profile(clean)
    app_id = pipeline.queue_application(make_job(f"{ats.base}/private/jobs/simple"))["id"]
    assert run(app_id, channel=browser_channel) == "Human Action Required"
    assert app_row(app_id)["human_action_kind"] == "policy"


def test_domain_not_allowed_gets_prepared_answers_but_no_submission(clean, ats, browser_channel, monkeypatch) -> None:
    monkeypatch.setattr(settings, "allowed_application_domains", "")
    save_profile(clean)
    app_id = pipeline.queue_application(make_job(f"{ats.base}/jobs/simple"))["id"]
    before = len(ats.submissions)
    assert run(app_id, channel=browser_channel) == "Human Action Required"
    row = app_row(app_id)
    assert row["human_action_kind"] == "automation_not_permitted" and len(ats.submissions) == before
    answers = {a["key"]: a["value"] for a in json.loads(row["answers_json"])}
    assert answers["email"] == "test@example.test" and answers["resume"] == "resume_backend.docx"


def test_custom_questions_answered_by_user_then_resumed_and_reused(clean, ats, browser_channel) -> None:
    save_profile(clean)
    first = pipeline.queue_application(make_job(f"{ats.base}/jobs/custom"))["id"]
    assert run(first, channel=browser_channel) == "Human Action Required"
    pending = {p["key"] for p in json.loads(app_row(first)["pending_fields_json"])}
    assert pending == {"why", "heard"}
    pipeline.provide_answers(first, {"why": "I build backend platforms.", "heard": "Company website"}, remember=["heard"])
    assert run(first, channel=browser_channel) == "Applied"
    sent = ats.submissions[-1]["fields"]
    assert sent["why"] == "I build backend platforms." and sent["heard"] == "Company website"

    # A second employer asks the same "how did you hear" question: reused, "why" is not.
    second = pipeline.queue_application(make_job(f"{ats.base}/jobs/custom", company="Globex", title="Platform Engineer"))["id"]
    assert run(second, channel=browser_channel) == "Human Action Required"
    assert {p["key"] for p in json.loads(app_row(second)["pending_fields_json"])} == {"why"}


def test_declaration_answered_once_and_reused_only_if_user_opts_in(clean, ats, browser_channel) -> None:
    save_profile(clean)
    first = pipeline.queue_application(make_job(f"{ats.base}/jobs/legal"))["id"]
    run(first, channel=browser_channel)
    assert pipeline.provide_answers(first, {"certify": "yes"}, remember=[])["remembered"] == 0
    assert run(first, channel=browser_channel) == "Applied"
    assert ats.submissions[-1]["fields"]["certify"] == "yes"

    second = pipeline.queue_application(make_job(f"{ats.base}/jobs/legal", company="Globex", title="SRE"))["id"]
    assert run(second, channel=browser_channel) == "Human Action Required"  # not opted in: asked again
    assert pipeline.provide_answers(second, {"certify": "yes"}, remember=["certify"])["remembered"] == 1
    assert run(second, channel=browser_channel) == "Applied"

    third = pipeline.queue_application(make_job(f"{ats.base}/jobs/legal", company="Initech", title="Platform Engineer"))["id"]
    assert run(third, channel=browser_channel) == "Applied"  # identical declaration, reused as the user chose


def test_country_answers_saved_from_one_application_fill_the_next_in_that_country(clean) -> None:
    save_profile(clean)
    html = """<form><label for="s">Will you require visa sponsorship?</label>
    <select id="s" name="s" required><option>Yes</option><option>No</option></select></form>"""

    def prepared(request, _):
        return ExecutionResult("ready", plan=request.build_plan(parse_form(html)))

    def needs_answer(request, _):
        plan = request.build_plan(parse_form(html))
        return ExecutionResult("human", "legal", "question", plan=plan) if plan.pending else ExecutionResult("ready", plan=plan)

    first = pipeline.queue_application(make_job("http://127.0.0.1:9/jobs/a"))["id"]  # Germany
    assert pipeline.process_application(first, "prepare", ScriptedExecutor(needs_answer)) == "Human Action Required"
    pipeline.provide_answers(first, {"s": "Yes"}, remember=["s"])
    with session_scope() as session:
        prefs = CandidatePreferences.from_dict(json.loads(Repository(session).get_profile().profile_json))
    assert [(e["role"], e["country"], e["answer"]) for e in prefs.saved_answers] == [("sponsorship", "Germany", "Yes")]

    second = pipeline.queue_application(make_job("http://127.0.0.1:9/jobs/b", company="Globex", title="SRE"))["id"]
    assert pipeline.process_application(second, "prepare", ScriptedExecutor(needs_answer)) == "Ready to Submit"
    answers = json.loads(app_row(second)["answers_json"])
    assert answers == [{"key": "s", "label": "Will you require visa sponsorship?", "role": "sponsorship",
                        "kind": "select", "value": "Yes", "source": "saved", "required": True}]


def test_error_after_submit_is_unverified_and_never_resubmitted(clean, ats, browser_channel) -> None:
    save_profile(clean)
    app_id = pipeline.queue_application(make_job(f"{ats.base}/jobs/error"))["id"]
    before = len(ats.submissions)
    assert run(app_id, channel=browser_channel) == "Human Action Required"
    row = app_row(app_id)
    assert row["human_action_kind"] == "unverified_submission" and row["status"] != "Applied"
    assert len(ats.submissions) == before + 1
    with pytest.raises(pipeline.ApplicationError):
        pipeline.retry_application(app_id)  # must first say whether it went through
    assert run(app_id, channel=browser_channel) == "Human Action Required"  # task replay does nothing
    assert len(ats.submissions) == before + 1


def test_form_inside_iframe_and_apply_link_are_followed(clean, ats, browser_channel) -> None:
    save_profile(clean)
    embedded = pipeline.queue_application(make_job(f"{ats.base}/jobs/embedded"))["id"]
    assert run(embedded, channel=browser_channel) == "Applied"
    landing = pipeline.queue_application(make_job(f"{ats.base}/jobs/landing", company="Initech"))["id"]
    assert run(landing, channel=browser_channel) == "Applied"


def test_approval_mode_waits_for_user_then_submits(clean, ats, browser_channel, monkeypatch) -> None:
    monkeypatch.setattr(settings, "app_mode", "approval_required")
    save_profile(clean)
    app_id = pipeline.queue_application(make_job(f"{ats.base}/jobs/simple"))["id"]
    before = len(ats.submissions)
    assert run(app_id, channel=browser_channel) == "Ready to Submit"
    assert len(ats.submissions) == before
    pipeline.approve_submission(app_id)
    assert run(app_id, "submit", channel=browser_channel) == "Applied"
    assert len(ats.submissions) == before + 1


def test_slow_page_timeout_is_retried_then_succeeds(clean, ats, browser_channel) -> None:
    save_profile(clean)
    ats.slow_remaining = 1
    app_id = pipeline.queue_application(make_job(f"{ats.base}/jobs/slow"))["id"]
    with pytest.raises(TransientApplicationError):
        run(app_id, channel=browser_channel, timeout=2)  # the page hangs for 4 s
    assert app_row(app_id)["status"] == "Queued" and app_row(app_id)["last_error"]
    assert run(app_id, channel=browser_channel) == "Applied"


# ------------------------------------------------------------------ reliability (scripted executor)
class ScriptedExecutor:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls = 0

    def run(self, request):
        self.calls += 1
        return self.behaviour(request, self.calls)


def test_crash_after_submit_click_goes_to_user_and_is_not_retried(clean) -> None:
    save_profile(clean)
    app_id = pipeline.queue_application(make_job("http://127.0.0.1:9/jobs/x"))["id"]

    def crash_after_click(request, _):
        request.on_before_submit()
        raise RuntimeError("container killed")  # simulates the process dying mid-submit

    with pytest.raises(RuntimeError):
        pipeline.process_application(app_id, "prepare", ScriptedExecutor(crash_after_click))
    assert app_row(app_id)["status"] == "Submitting"
    assert pipeline.recover_interrupted() == 1  # what API startup does
    row = app_row(app_id)
    assert row["status"] == "Human Action Required" and row["human_action_kind"] == "unverified_submission"
    never = ScriptedExecutor(lambda r, n: pytest.fail("must not run again"))
    assert pipeline.process_application(app_id, "prepare", never) == "Human Action Required"
    pipeline.mark_submitted_manually(app_id, reference="REF-42")
    assert app_row(app_id)["status"] == "Applied" and app_row(app_id)["submission_method"] == "manual"


def test_interrupted_preparation_is_safely_redone(clean) -> None:
    save_profile(clean)
    app_id = pipeline.queue_application(make_job("http://127.0.0.1:9/jobs/x"))["id"]
    with session_scope() as session:
        session.get(Application, app_id).status = "Preparing"  # worker died before any submit
    pipeline.recover_interrupted()
    assert app_row(app_id)["status"] == "Queued"


def test_transient_errors_give_up_after_three_attempts(clean) -> None:
    save_profile(clean)
    app_id = pipeline.queue_application(make_job("http://127.0.0.1:9/jobs/x"))["id"]
    failing = ScriptedExecutor(lambda r, n: (_ for _ in ()).throw(TransientApplicationError("browser crashed")))
    for _ in range(2):
        with pytest.raises(TransientApplicationError):
            pipeline.process_application(app_id, "prepare", failing)
    assert pipeline.process_application(app_id, "prepare", failing) == "Failed"
    assert app_row(app_id)["last_error"] == "browser crashed"
    pipeline.retry_application(app_id)
    assert app_row(app_id)["status"] == "Queued" and app_row(app_id)["automation_attempts"] == 0


def test_duplicates_are_prevented(clean) -> None:
    save_profile(clean)
    first_job = make_job("http://127.0.0.1:9/jobs/a")
    app_id = pipeline.queue_application(first_job)["id"]
    assert pipeline.queue_application(first_job) == {"id": app_id, "status": "Queued", "created": False}
    with session_scope() as session:
        assert session.scalars(select(PendingTask).where(PendingTask.task_type == "apply_job")).all().__len__() == 1
    pipeline.mark_submitted_manually(app_id)
    with pytest.raises(pipeline.ApplicationError, match="Already applied"):
        pipeline.queue_application(first_job)
    # Same role reposted under another URL
    with pytest.raises(pipeline.ApplicationError, match="similar role"):
        pipeline.queue_application(make_job("http://127.0.0.1:9/jobs/b", title="Sr. Backend Engineer"))


def test_daily_submission_cap(clean, monkeypatch) -> None:
    save_profile(clean)
    monkeypatch.setattr(settings, "max_applications_per_day", 1)
    done = pipeline.queue_application(make_job("http://127.0.0.1:9/jobs/a", company="Initech"))["id"]
    with session_scope() as session:
        application = session.get(Application, done)
        application.status, application.submission_method = "Applied", "automated"
        application.submitted_at = datetime.now(timezone.utc) - timedelta(hours=2)
    waiting = pipeline.queue_application(make_job("http://127.0.0.1:9/jobs/b"))["id"]
    never = ScriptedExecutor(lambda r, n: pytest.fail("cap exceeded"))
    assert pipeline.process_application(waiting, "prepare", never) == "Queued"


def test_auto_apply_cycle_queues_best_apply_matches_only_when_enabled(clean, monkeypatch) -> None:
    monkeypatch.setattr(settings, "auto_apply_batch_size", 2)
    save_profile(clean, auto_apply=False)
    for score, company in ((95, "A Corp"), (90, "B Corp"), (85, "C Corp"), (60, "D Corp")):
        make_job(f"http://127.0.0.1:9/{company}", company=company, score=score)
    assert pipeline.auto_apply_cycle()["queued"] == []
    save_profile(clean, auto_apply=True)
    assert len(pipeline.auto_apply_cycle()["queued"]) == 2
    with session_scope() as session:
        companies = sorted(a.job.company for a in session.scalars(select(Application)))
    assert companies == ["A Corp", "B Corp"]  # best scores first; the 60 "Review" job never


def test_snapshot_and_documents_are_immutable_and_independent_of_the_live_job(clean) -> None:
    save_profile(clean)
    job_id = make_job("http://127.0.0.1:9/jobs/a", description="Original description v1")
    app_id = pipeline.queue_application(job_id)["id"]
    with session_scope() as session:
        session.get(Job, job_id).description = "Edited later by the employer"
    with session_scope() as session:
        snapshot = session.scalars(select(JobSnapshot).where(JobSnapshot.application_id == app_id)).one()
        assert snapshot.description == "Original description v1"
    with pytest.raises(ImmutableRecordError):
        with session_scope() as session:
            session.scalars(select(JobSnapshot)).one().description = "tampered"
    with pytest.raises(ImmutableRecordError):
        with session_scope() as session:
            session.delete(session.scalars(select(JobSnapshot)).one())


def test_application_worker_is_independent_of_discovery_worker(clean) -> None:
    from app.agents.handlers import register_agent_handlers
    from app.core.lifecycle import ApplicationLifecycle
    from tests.test_phase3_pipeline import FakeScheduler

    lifecycle = ApplicationLifecycle(scheduler_factory=FakeScheduler)
    register_agent_handlers(lifecycle)
    lifecycle.start()
    workers = {kw["id"]: kw.get("kwargs") for _, _, kw in lifecycle._scheduler.jobs if kw["id"].startswith("pending")}
    assert workers == {"pending-task-worker": {"worker": "default"}, "pending-task-worker-applications": {"worker": "applications"}}
    ran = []
    lifecycle.register_handler("apply_job", lambda p: ran.append("apply"), worker="applications")
    lifecycle.register_handler("discover_board", lambda p: ran.append("discover"))
    with session_scope() as session:
        repo = Repository(session)
        repo.enqueue_task("a1", "apply_job", {"application_id": 1})
        repo.enqueue_task("d1", "discover_board", {"board": {}})
    lifecycle._run_pending_tasks(worker="default")
    assert ran == ["discover"]  # the discovery worker never picks up application work
    lifecycle._run_pending_tasks(worker="applications")
    assert ran == ["discover", "apply"]
    lifecycle.stop()


# ------------------------------------------------------------------ API and dashboard
def test_my_applications_api_filters_detail_documents_and_interview_pack(clean, ats, browser_channel) -> None:
    from fastapi.testclient import TestClient

    from app.api.main import app

    save_profile(clean)
    applied = pipeline.queue_application(make_job(f"{ats.base}/jobs/simple"))["id"]
    run(applied, channel=browser_channel)
    human = pipeline.queue_application(make_job(f"{ats.base}/jobs/captcha", company="Globex", title="SRE"))["id"]
    run(human, channel=browser_channel)

    with TestClient(app) as client:
        assert [a["id"] for a in client.get("/api/my-applications", params={"group": "submitted"}).json()] == [applied]
        needs_me = client.get("/api/my-applications", params={"group": "human"}).json()
        assert [(a["id"], a["human_action_kind"]) for a in needs_me] == [(human, "captcha")]
        assert [a["id"] for a in client.get("/api/my-applications", params={"company": "glob"}).json()] == [human]
        assert client.get("/api/my-applications", params={"country": "Germany", "title": "backend"}).json()[0]["id"] == applied

        detail = client.get(f"/api/my-applications/{applied}").json()
        assert detail["snapshot"]["description"] == "Build APIs in Python and Go."
        assert detail["confirmation"]["reference"].startswith("ACME-")
        resume_doc = next(d for d in detail["documents"] if d["kind"] == "resume")
        assert resume_doc["submitted"]
        download = client.get(f"/api/my-applications/{applied}/documents/{resume_doc['id']}")
        assert download.content == (clean / "resume_backend.docx").read_bytes()
        pack = client.get(f"/api/my-applications/{applied}/interview-pack").json()
        assert pack["job_description"] == "Build APIs in Python and Go." and RESUME_TEXT in pack["resume_text"]
        assert client.get(f"/api/my-applications/{human}/interview-pack").status_code == 409

        assert client.post(f"/api/my-applications/{applied}/outcome", json={"outcome": "Interview", "note": "Call on Monday"}).json()["status"] == "Interview"
        assert client.get("/api/my-applications", params={"group": "interview"}).json()[0]["id"] == applied
        assert client.post(f"/api/my-applications/{human}/manual-submitted", json={"reference": "GX-1"}).json()["status"] == "Applied"
        assert client.post(f"/api/my-applications/{human}/outcome", json={"outcome": "Rejected"}).json()["status"] == "Rejected"

        contact = {"first_name": "Test", "last_name": "Candidate", "email": "bad-email", "phone": "+91 98765 43210", "verified": True}
        assert client.put("/api/profile/contact", json=contact).status_code == 422
        contact["email"] = "test@example.test"
        assert client.put("/api/profile/contact", json=contact).json()["contact_verified"] is True
        assert client.put("/api/profile/automation", json={"auto_apply": True}).json() == {"auto_apply": True, "auto_submit": False, "approved_domains": []}
        put = client.put("/api/profile/answers", json={"question": "Notice period", "answer": "30 days", "role": "notice_period"})
        assert put.status_code == 200
        assert client.put("/api/profile/answers", json={"question": "Salary", "answer": "1", "role": "salary"}).status_code == 422
        client.put("/api/profile/answers", json={"question": "Salary expectation", "answer": "EUR 90k", "role": "salary", "country": "Germany"})
        memory = client.get("/api/profile/answers").json()
        assert {(e["role"], e["country"]) for e in memory["answers"]} == {("notice_period", None), ("salary", "Germany")}
        assert "current_company" in memory["common_questions"]
        client.delete("/api/profile/answers", params={"key": "salary expectation", "country": "Germany"})
        assert [e["role"] for e in client.get("/api/profile/answers").json()["answers"]] == ["notice_period"]
        summary = client.get("/api/my-applications/summary").json()
        assert summary["auto_apply"] and summary["counts"] == {"Interview": 1, "Rejected": 1}


def test_dashboard_my_applications_tab_renders(clean, ats, browser_channel, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from streamlit.testing.v1 import AppTest

    from app.api.main import app

    save_profile(clean)
    applied = pipeline.queue_application(make_job(f"{ats.base}/jobs/simple"))["id"]
    run(applied, channel=browser_channel)
    human = pipeline.queue_application(make_job(f"{ats.base}/jobs/custom", company="Globex", title="SRE"))["id"]
    run(human, channel=browser_channel)
    with TestClient(app) as client:
        def via_test_client(method, url, timeout=None, **kwargs):
            return client.request(method, url.replace(settings.resolved_api_base_url, ""), **kwargs)

        monkeypatch.setattr(httpx, "request", via_test_client)
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "dashboard" / "main.py"), default_timeout=60).run()
        assert not at.exception
        text = " ".join(str(m.value) for m in at.markdown) + " ".join(str(s.value) for s in at.subheader)
        assert "My applications" in " ".join(t.label for t in at.tabs)
        assert "Needs your action (1)" in text and "Why do you want to work at Acme?" in text


# ------------------------------------------------------------------ automatic submission of the Apply queue
def test_apply_queue_is_processed_and_submitted_automatically(clean, ats, browser_channel, monkeypatch) -> None:
    """The whole loop as it runs in production: auto-apply queues the Apply matches, the separate
    application worker submits where nothing needs the user, and hands everything else over."""
    from app.agents.handlers import register_agent_handlers
    from app.core.lifecycle import ApplicationLifecycle
    from tests.test_phase3_pipeline import FakeScheduler

    monkeypatch.setattr(settings, "app_mode", "approval_required")  # the user's switch alone enables submission
    monkeypatch.setattr(settings, "allowed_application_domains", "")  # ...and only on sites the user approved
    monkeypatch.setattr(settings, "auto_apply_batch_size", 10)
    save_profile(clean, auto_apply=True, auto_submit=True, approved_domains=["127.0.0.1"])
    jobs = {
        "Acme": make_job(f"{ats.base}/jobs/simple", company="Acme", score=95),
        "Globex": make_job(f"{ats.base}/jobs/captcha", company="Globex", title="SRE", score=94),
        "Initech": make_job(f"{ats.base}/jobs/legal", company="Initech", title="Platform Engineer", score=93),
        "Hooli": make_job(f"{ats.base}/jobs/custom", company="Hooli", title="Backend Developer", score=92),
        "Skipped": make_job(f"{ats.base}/jobs/simple", company="Umbrella", title="Data Engineer", score=55),
    }
    pipeline.set_executor_factory(lambda: PlaywrightExecutor(headless=True, channel=browser_channel, timeout_seconds=15))
    lifecycle = ApplicationLifecycle(scheduler_factory=FakeScheduler)
    register_agent_handlers(lifecycle)
    lifecycle.start()
    assert len(pipeline.auto_apply_cycle()["queued"]) == 4  # every Apply match; the 55 "Review" job is not
    before = len(ats.submissions)
    lifecycle._run_pending_tasks(worker="applications")
    lifecycle.stop()

    with session_scope() as session:
        result = {a.job.company: (a.status, a.human_action_kind) for a in session.scalars(select(Application))}
    assert result == {
        "Acme": ("Applied", None),
        "Globex": ("Human Action Required", "captcha"),
        "Initech": ("Human Action Required", "legal"),
        "Hooli": ("Human Action Required", "custom_question"),
    }
    assert [x["form"] for x in ats.submissions[before:]] == ["simple"]  # exactly one real submission
    with session_scope() as session:
        acme_id = session.scalars(select(Application.id).join(Job).where(Job.company == "Acme")).one()
    acme = app_row(acme_id)
    assert acme["confirmation_reference"].startswith("ACME-") and acme["submission_method"] == "automated"
    with session_scope() as session:
        kinds = {d.kind for d in session.scalars(select(ApplicationDocument).where(ApplicationDocument.application_id == acme["id"]))}
        events = [e.status for e in Repository(session).application_history(acme["id"])]
    assert kinds == {"resume", "confirmation_screenshot"}
    assert events == ["Queued", "Preparing", "Submitting", "Applied"]  # no stop at "Ready to Submit"
    assert pipeline.auto_apply_cycle()["queued"] == []  # never applied twice


def test_auto_submit_only_on_approved_sites(clean, ats, browser_channel, monkeypatch) -> None:
    monkeypatch.setattr(settings, "app_mode", "approval_required")
    monkeypatch.setattr(settings, "allowed_application_domains", "")
    save_profile(clean, auto_submit=True, approved_domains=["jobs.example.com"])
    app_id = pipeline.queue_application(make_job(f"{ats.base}/jobs/simple"))["id"]
    before = len(ats.submissions)
    assert run(app_id, channel=browser_channel) == "Human Action Required"
    row = app_row(app_id)
    assert row["human_action_kind"] == "automation_not_permitted" and len(ats.submissions) == before
    assert "approve the site in Profile" in row["human_action_reason"]


def test_contact_details_typed_into_a_question_are_used_next_time(clean) -> None:
    from app.services.applications.memory import make_entry

    save_profile(clean, verified=False, contact={}, saved_answers=[
        make_entry("Name", "Asha Rao", "full_name"),
        make_entry("Email", "asha@example.test", "email"),
        make_entry("Phone Number", "+91 90000 00000", "phone"),
    ])
    with session_scope() as session:
        context = pipeline.applicant_context(Repository(session))
    plan = build_plan(parse_form(form_page("simple").decode()), context, company="A", title="T",
                      job_skills=["Go"], matching_skills=["Go"])
    answers = {a.key: (a.value, a.source) for a in plan.answers}
    assert answers["first_name"] == ("Asha", "profile") and answers["last_name"] == ("Rao", "profile")
    assert answers["email"] == ("asha@example.test", "profile") and answers["phone"][0] == "+91 90000 00000"
    assert plan.pending == []
    assert "linkedin" not in answers  # never typed, never confirmed: left blank


def test_automation_settings_api(clean) -> None:
    from fastapi.testclient import TestClient

    from app.api.main import app

    save_profile(clean)
    with TestClient(app) as client:
        assert client.put("/api/profile/automation", json={"approved_domains": ["not a host"]}).status_code == 422
        saved = client.put("/api/profile/automation", json={
            "auto_apply": True, "auto_submit": True, "approved_domains": ["Jobs.Example.com", ".careers.example.org"],
        }).json()
        assert saved == {"auto_apply": True, "auto_submit": True,
                         "approved_domains": ["jobs.example.com", ".careers.example.org"]}
        summary = client.get("/api/my-applications/summary").json()
        assert summary["mode"] == "automatic_submission" and summary["auto_submit"] and summary["auto_apply"]
        assert ".careers.example.org" in summary["allowed_domains"]
        assert client.put("/api/profile/automation", json={"auto_submit": False}).json()["auto_apply"] is True


# ------------------------------------------------------------------ never the wrong form (found live on stripe.com)
def test_newsletter_signup_is_never_treated_as_an_application(clean, ats, browser_channel) -> None:
    save_profile(clean)
    app_id = pipeline.queue_application(make_job(f"{ats.base}/jobs/newsletter"))["id"]
    before = len(ats.submissions)
    assert run(app_id, channel=browser_channel) == "Human Action Required"
    assert app_row(app_id)["human_action_kind"] == "unsupported_form"
    assert ats.submissions[before:] == []  # the user's email was not put into the newsletter form


def test_listing_page_with_newsletter_follows_the_apply_link(clean, ats, browser_channel) -> None:
    save_profile(clean)
    app_id = pipeline.queue_application(make_job(f"{ats.base}/jobs/listing"))["id"]
    before = len(ats.submissions)
    assert run(app_id, channel=browser_channel) == "Applied"
    assert [x["form"] for x in ats.submissions[before:]] == ["simple"]


def test_only_the_application_form_is_filled_and_submitted(clean, ats, browser_channel) -> None:
    save_profile(clean)
    app_id = pipeline.queue_application(make_job(f"{ats.base}/jobs/mixed"))["id"]
    before = len(ats.submissions)
    assert run(app_id, channel=browser_channel) == "Applied"  # the header sign-in box doesn't block it
    sent = ats.submissions[before:]
    assert [x["form"] for x in sent] == ["mixed"]
    assert "newsletter_email" not in sent[0]["fields"] and "password" not in sent[0]["fields"]


def test_parser_picks_the_application_form_among_several() -> None:
    html = """<form action="/login"><input name="username"><input name="password" type="password"><button>Sign in</button></form>
    <form action="/nl"><label for="n">Newsletter email</label><input id="n" name="nl" type="email"><button>Subscribe</button></form>""" + \
        form_page("simple").decode()
    schema = parse_form(html, require_application=True)
    assert schema.form_index == 2 and "nl" not in {f.key for f in schema.fields} and not schema.login_required
    only_newsletter = parse_form('<form><label for="n">Email</label><input id="n" name="nl" type="email"><button>Go</button></form>',
                                 require_application=True)
    assert only_newsletter.fields == [] and only_newsletter.blocker[0] == "unsupported_form"
