"""Phase 3: discovery → normalise → deduplicate → match → save → dashboard.

Job-board fixtures in tests/fixtures are trimmed copies of real public API responses
(Greenhouse: Elastic, Lever: Zeta, Ashby: ElevenLabs).
"""

import asyncio
import base64
import io
import json
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from sqlalchemy import delete

from app.core.config import settings
from app.core.lifecycle import AgentLifecycleState, ApplicationLifecycle
from app.database.database import init_db, session_scope
from app.database.models import (
    Application, ApplicationDocument, ApplicationEvent, AuditLog, CandidateProfile, JobSnapshot, DiscoveryHistory, Job, JobMatch, PendingTask,
)
from app.database.repository import Repository
from app.services import discovery, job_sources
from app.services.explanations import ExplanationRejected, build_schema, explain_match, validate
from app.services.job_sources import extract_sponsorship
from app.services.llm_service import OllamaService, OllamaTimeoutError
from app.services.normalization import classify_work_mode, detect_country, extract_experience
from app.services.profile import CandidatePreferences, ResumeParseError, extract_resume, resume_to_text
from app.services.profile_matching import JobFacts, score_job, title_similarity

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_FOR = {"greenhouse": "greenhouse_elastic", "lever": "lever_zeta", "ashby": "ashby_elevenlabs"}
BOARDS = [
    {"source": "greenhouse", "slug": "elastic", "company": "Elastic"},
    {"source": "lever", "slug": "zeta", "company": "Zeta"},
    {"source": "ashby", "slug": "elevenlabs", "company": "ElevenLabs"},
]
RESUME = """# Test Candidate

**Senior Software Engineer: Distributed Systems & AI Infrastructure**
Bangalore, India (open to relocation) · test@example.test

## Professional Summary
Senior engineer with 11+ years building distributed systems in Go, Python and C++.
Kafka, Kubernetes, Docker, PostgreSQL, Redis, gRPC, microservices, REST APIs, Linux,
vLLM model serving on NVIDIA GPUs, PyTorch inference, Prometheus observability, AWS, Terraform.
"""


def board_transport(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    source = next(key for key in FIXTURE_FOR if key in url)
    return httpx.Response(200, json=json.loads((FIXTURES / f"{FIXTURE_FOR[source]}.json").read_text(encoding="utf-8")))


def mock_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(board_transport))


def preferences(**overrides) -> CandidatePreferences:
    base = dict(
        countries=["Europe", "India"], target_titles=["Backend Engineer", "Site Reliability Engineer"],
        families=["distributed_systems", "senior_backend"], current_country="India",
        needs_sponsorship=True, willing_to_relocate=True, years_experience=11,
    )
    base.update(overrides)
    return CandidatePreferences(**base)


@pytest.fixture
def clean_db():
    init_db()
    with session_scope() as session:
        for model in (ApplicationDocument, JobSnapshot, ApplicationEvent, Application, JobMatch, DiscoveryHistory, PendingTask, AuditLog, CandidateProfile):
            session.execute(delete(model))
        session.execute(delete(Job).where(Job.duplicate_of_job_id.is_not(None)))
        session.execute(delete(Job))
    yield


# ------------------------------------------------------------------ adapters


@pytest.mark.parametrize("source,slug,fetch", [
    ("greenhouse", "elastic", job_sources.fetch_greenhouse),
    ("lever", "zeta", job_sources.fetch_lever),
    ("ashby", "elevenlabs", job_sources.fetch_ashby),
])
def test_adapters_normalise_real_api_responses(source, slug, fetch) -> None:
    async def run():
        async with mock_client() as client:
            return await fetch(slug, client=client)

    jobs = asyncio.run(run())
    assert len(jobs) == 3
    for job in jobs:
        row = job.to_database()
        assert job.external_id.startswith(f"{source}:{slug}:")
        assert job.board == f"{source}:{slug}"
        assert job.title and job.application_url.startswith("https://")
        assert "<p>" not in job.description and "&lt;" not in job.description
        assert row["work_mode"] in {"remote", "hybrid", "onsite", "unknown"}
        assert isinstance(json.loads(row["required_skills_json"]), list)
        assert row["content_hash"] and len(row["content_hash"]) == 64
        assert row["visa_sponsorship_status"] in {"confirmed", "possible", "unknown", "unavailable"}
        assert job.posted_at is not None


def test_adapter_specific_fields() -> None:
    async def run():
        async with mock_client() as client:
            return (
                await job_sources.fetch_greenhouse("elastic", client=client),
                await job_sources.fetch_lever("zeta", client=client),
                await job_sources.fetch_ashby("elevenlabs", client=client),
            )

    greenhouse, lever, ashby = asyncio.run(run())
    assert greenhouse[0].company == "Elastic"  # from Greenhouse "company_name"
    assert greenhouse[0].country == "Greece" and greenhouse[1].country == "Portugal"
    assert {job.country for job in lever} == {"India"}  # "Bangalore", "Hyderabad"
    assert lever[1].work_mode == "onsite"  # Lever workplaceType
    assert ashby[0].country == "United Kingdom" and ashby[0].work_mode == "remote"  # Ashby workplaceType
    sre = lever[1].to_database()
    assert sre["experience_years_min"] == 6 and "6" in sre["experience_requirements"]


def test_failing_board_raises_source_error() -> None:
    def broken(request):
        return httpx.Response(404)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(broken)) as client:
            return await job_sources.fetch_ashby("missing", client=client)

    with pytest.raises(job_sources.SourceError):
        asyncio.run(run())


# ------------------------------------------------------- sponsorship / normalisation


@pytest.mark.parametrize("text,status", [
    ("Visa sponsorship is available for this role.", "confirmed"),
    ("We offer relocation and visa support to Berlin.", "confirmed"),
    ("We may be able to sponsor work visas for exceptional candidates.", "possible"),
    ("Visa sponsorship is considered on a case-by-case basis.", "possible"),
    ("We do not offer visa sponsorship.", "unavailable"),
    ("Candidates must have the right to work in the UK.", "unavailable"),
    ("We are unable to sponsor visas for this position.", "unavailable"),
    ("We do not offer equipment stipends. Great team culture.", "unknown"),
    ("We are an equal opportunity employer.", "unknown"),
    ("", "unknown"),
])
def test_sponsorship_classification(text: str, status: str) -> None:
    result = extract_sponsorship(text, "https://jobs.example.test/1")
    assert result.status == status
    if status == "unknown":
        assert result.evidence is None and result.source_url is None  # missing info is never "confirmed"
    else:
        assert result.evidence and result.source_url == "https://jobs.example.test/1"


def test_country_work_mode_and_experience_extraction() -> None:
    assert detect_country("Bengaluru, Karnataka") == "India"
    assert detect_country("DE") == "Germany"
    assert detect_country("Remote - Amsterdam") == "Netherlands"
    assert detect_country("Somewhere") is None
    assert classify_work_mode("Hybrid", "Berlin") == "hybrid"
    assert classify_work_mode(None, "Remote, Europe") == "remote"
    assert classify_work_mode(None, "London", "This is a hybrid role with 3 office days") == "hybrid"
    # A "nice to have" without "experience" is not the minimum requirement.
    assert extract_experience("You have 5+ years of experience with Go.\nNice to have: 2 years Rust.")[0] == 5
    assert extract_experience("3+ years of professional experience; 7 years in industry preferred")[0] == 3
    assert extract_experience("No requirement listed")[0] is None


# ------------------------------------------------------------------ matching


def facts(**overrides) -> JobFacts:
    base = dict(
        title="Senior Backend Engineer", country="Germany", location="Berlin", work_mode="hybrid",
        required_skills=["Go", "Kafka", "PostgreSQL", "Kubernetes"], experience_years_min=5,
        sponsorship_status="confirmed",
    )
    base.update(overrides)
    return JobFacts(**base)


SKILLS = ["Go", "Python", "Kafka", "PostgreSQL", "Kubernetes", "Docker", "Distributed Systems"]


def test_strong_match_scores_full_marks_and_recommends_apply() -> None:
    result = score_job(facts(), preferences(), SKILLS)
    assert result.breakdown == {"title": 30.0, "skills": 35.0, "seniority": 15.0, "experience": 10.0,
                                "location": 10.0, "sponsorship": 0.0}
    assert result.match_score == 100 and result.recommendation == "Apply"
    assert result.matching_skills == ["Go", "Kafka", "PostgreSQL", "Kubernetes"]
    assert result.missing_skills == []
    assert result.profile_family in {"senior_backend", "distributed_systems"}


def test_missing_skills_and_unknown_sponsorship_reduce_score() -> None:
    result = score_job(facts(required_skills=["Go", "Rust", "Scala", "Kafka"], sponsorship_status="unknown"),
                       preferences(), SKILLS)
    assert result.missing_skills == ["Rust", "Scala"]
    assert result.breakdown["sponsorship"] == -6
    assert 0 < result.breakdown["skills"] < 35
    assert any("does not mention sponsorship" in c for c in result.concerns)


def test_unavailable_sponsorship_caps_score_and_forces_skip() -> None:
    result = score_job(facts(sponsorship_status="unavailable"), preferences(), SKILLS)
    assert result.match_score <= 40 and result.recommendation == "Skip"
    home = score_job(facts(country="India", location="Bangalore", sponsorship_status="unavailable"), preferences(), SKILLS)
    assert home.recommendation == "Apply"  # no sponsorship needed in the candidate's own country


def test_location_outside_selection_and_junior_roles() -> None:
    outside = score_job(facts(country="United States", location="New York"), preferences(), SKILLS)
    assert outside.breakdown["location"] == 0 and outside.recommendation == "Skip"
    junior = score_job(facts(title="Junior Backend Engineer"), preferences(), SKILLS)
    assert junior.breakdown["seniority"] == 0
    no_relocation = score_job(facts(work_mode="onsite"), preferences(willing_to_relocate=False), SKILLS)
    assert no_relocation.breakdown["location"] == 0


def test_title_similarity() -> None:
    assert title_similarity("Senior Backend Engineer", "Backend Engineer") == 1.0
    assert title_similarity("Back-end Software Engineer", "Backend Engineer") == 1.0
    assert title_similarity("Product Designer", "Backend Engineer") == 0.0


# ------------------------------------------------------------- deduplication


def job_row(**overrides):
    base = dict(
        title="Senior Backend Engineer", company="Example Corp", location="Berlin", country="Germany",
        application_url="https://jobs.example.test/1", external_id="greenhouse:example:1",
        content_hash="a" * 64, source="greenhouse",
    )
    base.update(overrides)
    return base


def test_duplicate_detection_and_change_tracking(clean_db) -> None:
    with session_scope() as session:
        repo = Repository(session)
        first, status = repo.upsert_discovered_job(job_row())
        assert status == "new"
        assert repo.upsert_discovered_job(job_row())[1] == "unchanged"  # same id, same content
        updated, status = repo.upsert_discovered_job(job_row(content_hash="b" * 64, salary="EUR 90,000-110,000"))
        assert status == "updated" and updated.id == first.id and updated.salary
        same_url, status = repo.upsert_discovered_job(job_row(external_id="lever:example:9"))
        assert status == "duplicate" and same_url.id == first.id  # duplicate application URL
        similar, status = repo.upsert_discovered_job(job_row(
            external_id="ashby:example:2", application_url="https://other.test/2",
            title="Backend Engineer", company="Example Corp Inc"))
        assert status == "duplicate" and similar.duplicate_of_job_id == first.id
        other_city, status = repo.upsert_discovered_job(job_row(
            external_id="greenhouse:example:3", application_url="https://jobs.example.test/3", location="Lisbon"))
        assert status == "new"


# ------------------------------------------------------------------ resumes


def test_resume_extraction_never_invents_data() -> None:
    extracted = extract_resume("resume.md", RESUME)
    assert extracted.name == "Test Candidate"
    assert extracted.years_experience == 11
    assert extracted.current_country == "India" and extracted.open_to_relocation is True
    assert {"Go", "Python", "Kafka", "vLLM", "Kubernetes"} <= set(extracted.skills)
    assert "Java" not in extracted.skills and "Rust" not in extracted.skills


def test_resume_file_types() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", (
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            "<w:p><w:r><w:t>Jane Doe</w:t></w:r></w:p><w:p><w:r><w:t>Go and Kafka engineer</w:t></w:r></w:p>"
            "</w:body></w:document>"))
    assert "Go and Kafka" in resume_to_text("cv.docx", buffer.getvalue())
    assert resume_to_text("cv.md", RESUME.encode()).startswith("# Test Candidate")
    with pytest.raises(ResumeParseError):
        resume_to_text("cv.pdf", b"not a pdf")
    with pytest.raises(ResumeParseError):
        resume_to_text("cv.exe", b"MZ")


# -------------------------------------------------------- AI explanations


def test_explanation_schema_and_validation_block_invented_skills() -> None:
    schema = build_schema(["Go", "Kafka"], ["Rust"])
    assert schema["properties"]["strengths"]["items"]["enum"] == ["Go", "Kafka"]
    ok = validate({"summary": "Strong Go and Kafka fit; Rust is missing.", "strengths": ["Go", "Java"], "gaps": ["Rust"]},
                  ["Go", "Kafka"], ["Rust"])
    assert ok["strengths"] == ["Go"]  # "Java" dropped: not in the facts
    with pytest.raises(ExplanationRejected, match="not in the facts"):
        validate({"summary": "Your deep Scala and Spark expertise fits.", "strengths": [], "gaps": []}, ["Go"], ["Rust"])


def _stored_match(skills_matching, skills_missing) -> int:
    with session_scope() as session:
        repo = Repository(session)
        job, _ = repo.upsert_discovered_job(job_row())
        result = score_job(facts(), preferences(), SKILLS).to_dict()
        result["matching_skills"], result["missing_skills"] = skills_matching, skills_missing
        repo.save_match(job.id, result, "v1")
        return job.id


def _ollama(content=None, exc=None) -> OllamaService:
    def handler(request):
        if exc:
            raise exc(request)
        return httpx.Response(200, json={"message": {"content": json.dumps(content)}, "done": True})

    return OllamaService(settings.model_copy(update={"ollama_connect_retries": 0}), transport=httpx.MockTransport(handler))


def test_explain_match_success_failure_and_timeout(clean_db) -> None:
    job_id = _stored_match(["Go", "Kafka"], ["Rust"])
    good = {"summary": "Good Go and Kafka fit, Rust missing.", "strengths": ["Go"], "gaps": ["Rust"]}
    assert explain_match(job_id, _ollama(good)) == "done"
    with session_scope() as session:
        match = Repository(session).get_match(job_id)
        assert "Strengths: Go" in match.ai_explanation and match.ai_status == "done"

    invented = {"summary": "Your Scala experience is excellent.", "strengths": [], "gaps": []}
    assert explain_match(job_id, _ollama(invented)) == "failed"
    with session_scope() as session:
        assert Repository(session).get_match(job_id).ai_explanation is None

    timeout = lambda request: httpx.ReadTimeout("slow", request=request)  # noqa: E731
    with pytest.raises(OllamaTimeoutError):  # retryable: re-raised for the task worker
        explain_match(job_id, _ollama(exc=timeout))
    with session_scope() as session:
        assert Repository(session).get_match(job_id).ai_status == "failed"


# ------------------------------------------------------- tasks & lifecycle


class FakeScheduler:
    def __init__(self) -> None:
        self.running = False
        self.jobs = []

    def add_job(self, function, trigger, **kwargs) -> None:
        self.jobs.append((function, trigger, kwargs))

    def start(self) -> None:
        self.running = True

    def shutdown(self, wait: bool = True) -> None:
        self.running = False


def test_periodic_discovery_job_is_scheduled_to_run_immediately() -> None:
    schedulers = []
    lifecycle = ApplicationLifecycle(scheduler_factory=lambda: schedulers.append(FakeScheduler()) or schedulers[-1])
    calls = []
    lifecycle.register_periodic("discovery-cycle", lambda: calls.append(1), minutes=30)
    lifecycle.start()
    jobs = {kwargs["id"]: (fn, kwargs) for fn, _, kwargs in schedulers[0].jobs}
    assert set(jobs) == {"pending-task-worker", "discovery-cycle"}
    fn, kwargs = jobs["discovery-cycle"]
    assert kwargs["minutes"] == 30 and kwargs["max_instances"] == 1 and kwargs["next_run_time"] is not None
    fn(*kwargs["args"])
    assert calls == [1]
    lifecycle.stop()


def test_periodic_job_that_fires_during_start_is_not_skipped(clean_db) -> None:
    """Regression: APScheduler may fire a next_run_time=now job inside
    scheduler.start(), before the lifecycle state flips to RUNNING. In Docker
    this made Start Agent silently skip the first discovery cycle."""

    class EagerScheduler(FakeScheduler):
        def start(self):
            super().start()
            for fn, _, kwargs in self.jobs:
                if kwargs.get("next_run_time") is not None:
                    fn(*kwargs.get("args", []))

    calls = []
    lifecycle = ApplicationLifecycle(scheduler_factory=EagerScheduler)
    lifecycle.register_periodic("discovery-cycle", lambda: calls.append(lifecycle.state), minutes=30)
    lifecycle.start()
    assert calls == [AgentLifecycleState.STARTING]
    lifecycle.stop()


def test_retry_backoff_and_failure_after_limit(clean_db) -> None:
    with session_scope() as session:
        repo = Repository(session)
        task, _ = repo.enqueue_task("retry-test", "explain_match", {"job_id": 1})
        task_id = task.id
    for attempt in (1, 2):
        with session_scope() as session:
            repo = Repository(session)
            assert repo.claim_pending_task(task_id)
            assert repo.retry_task(task_id, "boom") == "pending"
            task = session.get(PendingTask, task_id)
            delay = task.next_attempt_at.replace(tzinfo=timezone.utc) - datetime.now(timezone.utc)
            assert timedelta(seconds=30 * 2 ** (attempt - 1) - 5) < delay <= timedelta(seconds=30 * 2 ** (attempt - 1))
            assert task_id not in [t.id for t in repo.list_pending_tasks()]  # in backoff
            assert task_id in [t.id for t in repo.list_pending_tasks(now=datetime.now(timezone.utc) + timedelta(hours=1))]
            task.next_attempt_at = None
    with session_scope() as session:
        repo = Repository(session)
        assert repo.claim_pending_task(task_id)
        assert repo.retry_task(task_id, "boom") == "failed"  # third attempt was the last


def test_stop_leaves_remaining_tasks_pending_and_restart_recovers(clean_db) -> None:
    with session_scope() as session:
        repo = Repository(session)
        for index in range(3):
            repo.enqueue_task(f"stop-{index}", "slow", {"index": index})
        interrupted, _ = repo.enqueue_task("interrupted", "slow", {"index": 99})
        interrupted.status = "in_progress"  # simulates a crash mid-task

    lifecycle = ApplicationLifecycle(scheduler_factory=FakeScheduler)
    processed = []

    def slow(payload):
        processed.append(payload["index"])
        lifecycle.state = AgentLifecycleState.STOPPING  # Stop pressed during the first task

    lifecycle.register_handler("slow", slow)
    lifecycle._scheduler = FakeScheduler()
    lifecycle.state = AgentLifecycleState.RUNNING
    lifecycle._run_pending_tasks()
    assert processed == [0]
    with session_scope() as session:
        statuses = {t.task_key: t.status for t in session.query(PendingTask)}
    assert statuses["stop-0"] == "done" and statuses["stop-1"] == statuses["stop-2"] == "pending"
    assert statuses["interrupted"] == "in_progress"

    with session_scope() as session:  # application restart
        assert Repository(session).recover_pending_tasks() == 1
    restarted = ApplicationLifecycle(scheduler_factory=FakeScheduler)
    restarted.register_handler("slow", lambda payload: processed.append(payload["index"]))
    restarted._run_pending_tasks()
    assert sorted(processed) == [0, 1, 2, 99]


# ------------------------------------------------------------ end to end


def test_full_workflow_start_discover_normalise_dedupe_match_save_dashboard(clean_db, tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from app.agents.handlers import register_agent_handlers
    from app.api.main import app

    (settings.data_dir / "job_boards.json").write_text(json.dumps(BOARDS), encoding="utf-8")
    monkeypatch.setattr(settings, "discovery_board_delay_seconds", 0)
    monkeypatch.setattr(settings, "ai_explanations_per_board", 0)
    monkeypatch.setattr(settings, "countries", "Europe,India")

    async def fetch_with_fixtures(board, client=None):
        async with mock_client() as fixture_client:
            return await job_sources.SOURCE_ADAPTERS[board["source"]](board["slug"], client=fixture_client)

    monkeypatch.setattr(discovery, "fetch_board", fetch_with_fixtures)
    client = TestClient(app)
    try:
        # 1. Profile from an uploaded resume
        upload = client.post("/api/profile/resume", json={
            "filename": "resume.md", "content_base64": base64.b64encode(RESUME.encode()).decode(),
            "replace_existing": True,
        })
        assert upload.status_code == 200, upload.text
        prefs = upload.json()["profile"]["preferences"]
        assert prefs["current_country"] == "India" and prefs["years_experience"] == 11
        assert set(prefs["countries"]) == {"Europe", "India"}

        # 2. Start Agent -> discovery cycle enqueued -> worker processes every board
        lifecycle = ApplicationLifecycle(scheduler_factory=FakeScheduler)
        register_agent_handlers(lifecycle)
        lifecycle.start()
        periodic = next(kw for _, _, kw in lifecycle._scheduler.jobs if kw["id"] == "discovery-cycle")
        periodic["args"][1]()  # the scheduler fires this immediately on Start
        lifecycle._run_pending_tasks()
        lifecycle.stop()

        # 3. History, normalised jobs, scope filter, dedupe and matches in the database
        history = client.get("/api/discovery/history").json()
        assert history["last_successful_discovery"] is not None
        assert {h["board"] for h in history["history"]} == {"greenhouse:elastic", "lever:zeta", "ashby:elevenlabs"}
        assert all(h["status"] == "success" for h in history["history"])
        matches = client.get("/api/matches").json()
        titles = {m["title"] for m in matches}
        assert "Area Vice President, SLED" not in titles  # not engineering, and US: out of scope
        assert not any(m["country"] == "United States" for m in matches)  # outside selected countries
        assert "Lead Site Reliability Engineer" in titles
        assert all(m["match"] and 0 <= m["match"]["score"] <= 100 for m in matches)
        assert all(m["visa_sponsorship_status"] in {"confirmed", "possible", "unknown", "unavailable"} for m in matches)

        # 4. Second cycle: nothing changed upstream -> no new jobs, everything "unchanged"
        discovery.enqueue_discovery_cycle("test")
        lifecycle2 = ApplicationLifecycle(scheduler_factory=FakeScheduler)
        register_agent_handlers(lifecycle2)
        lifecycle2._run_pending_tasks()
        second = [h for h in client.get("/api/discovery/history").json()["history"] if h["run_id"] != history["history"][0]["run_id"]]
        assert second and all(h["jobs_new"] == 0 for h in second)
        assert sum(h["jobs_unchanged"] for h in second) == sum(h["jobs_in_scope"] for h in second)
        assert len(client.get("/api/matches").json()) == len(matches)

        # 5. Approval workflow: review queue -> approve -> (manual) applied
        job_id = matches[0]["id"]
        prepared = client.post(f"/api/jobs/{job_id}/prepare").json()
        assert prepared["status"] == "Ready for Review"
        assert client.post(f"/api/applications/{prepared['id']}/approve").json()["status"] == "Approved"

        # 6. Dashboard renders the saved data through the API
        from streamlit.testing.v1 import AppTest

        def via_test_client(method, url, timeout=None, **kwargs):
            return client.request(method, url.replace(settings.resolved_api_base_url, ""), **kwargs)

        monkeypatch.setattr(httpx, "request", via_test_client)
        page = AppTest.from_file(str(Path(__file__).parents[1] / "app" / "dashboard" / "main.py"), default_timeout=30).run()
        assert not page.exception, page.exception
        assert not page.error, [e.value for e in page.error]
        metrics = {m.label: m.value for m in page.metric}
        assert metrics["Jobs discovered"] == str(len(matches))
        assert metrics["Approved"] == "1"
        jobs_table = next(df.value for df in page.dataframe if "Title" in df.value.columns)
        assert "Lead Site Reliability Engineer" in jobs_table["Title"].tolist()
        assert set(jobs_table["Sponsorship"]) <= {"✅ confirmed", "🟡 possible", "❔ unknown", "⛔ unavailable"}
    finally:
        (settings.data_dir / "job_boards.json").unlink(missing_ok=True)


# ------------------------------------------------------------ API validation


def test_profile_endpoints_validate_input(clean_db) -> None:
    from fastapi.testclient import TestClient

    from app.api.main import app

    client = TestClient(app)
    prefs = {"countries": ["India"], "target_titles": [], "families": []}
    assert client.put("/api/profile", json=prefs).status_code == 409  # no resume yet
    assert client.get("/api/profile").json() == {"profile": None}
    bad_b64 = client.post("/api/profile/resume", json={"filename": "cv.md", "content_base64": "%%%"})
    assert bad_b64.status_code == 422
    not_resume = base64.b64encode(b"Shopping list: eggs, milk").decode()
    assert client.post("/api/profile/resume", json={"filename": "cv.md", "content_base64": not_resume}).status_code == 422
    good = base64.b64encode(RESUME.encode()).decode()
    assert client.post("/api/profile/resume", json={"filename": "cv.md", "content_base64": good}).status_code == 200
    assert client.put("/api/profile", json={**prefs, "countries": ["Atlantis"]}).status_code == 422
    assert client.put("/api/profile", json={**prefs, "families": ["astronaut"]}).status_code == 422
    saved = client.put("/api/profile", json={**prefs, "countries": ["Europe", "Australia"], "needs_sponsorship": False})
    assert saved.status_code == 200
    assert saved.json()["profile"]["preferences"]["countries"] == ["Europe", "Australia"]
    assert client.get("/api/jobs/999999").status_code == 404
    assert client.post("/api/jobs/999999/prepare").status_code == 404


def test_discovery_is_skipped_without_profile(clean_db) -> None:
    result = discovery.enqueue_discovery_cycle("test")
    assert result["enqueued"] == 0 and "upload a resume" in result["reason"]


def test_model_comparison_report_renders() -> None:
    from app.benchmarks.model_comparison import render

    fake = {"model": "m", "json": [{"seconds": 3.0, "valid": True, "tok_s": 6.0, "load_ms": 900.0, "tokens": 40, "summary": "ok"}],
            "text": [{"seconds": 9.0, "tok_s": 6.0, "tokens": 60, "reasoning_chars": 0, "answer": "two sentences"}],
            "errors": [], "resident_mb": 2500, "cpu_only": True}
    report = render([fake], runs=1)
    assert "| `m` | 900.0 ms | 3.0 s | 1/1 |" in report


def test_worker_runs_discovery_before_ai_backlog_and_rereads_queue(clean_db) -> None:
    """Board fetches must not wait behind slow LLM explanations, including a
    discovery task that is enqueued while the worker is already busy."""
    order = []
    lifecycle = ApplicationLifecycle(scheduler_factory=FakeScheduler)

    def explain(payload):
        order.append(f"explain{payload['n']}")
        if payload["n"] == 1:  # a new discovery cycle arrives mid-run
            with session_scope() as session:
                Repository(session).enqueue_task("disc-late", "discover_board", {"n": "late"})

    lifecycle.register_handler("explain_match", explain)
    lifecycle.register_handler("discover_board", lambda payload: order.append(f"discover{payload['n']}"))
    with session_scope() as session:
        repo = Repository(session)
        for n in (1, 2, 3):
            repo.enqueue_task(f"exp-{n}", "explain_match", {"n": n})
        repo.enqueue_task("disc-early", "discover_board", {"n": "early"})
    lifecycle.start()
    lifecycle._run_pending_tasks()
    assert order == ["discoverearly", "explain1", "discoverlate", "explain2", "explain3"]
    lifecycle.stop()


def test_ai_explanation_backlog_is_capped_per_board_across_cycles(clean_db, monkeypatch) -> None:
    """Each cycle used to add N more explanations per board even if earlier ones were
    still queued; on a CPU-only machine that backlog grew without bound."""
    from fastapi.testclient import TestClient

    from app.api.main import app

    monkeypatch.setattr(settings, "ai_explanations_per_board", 2)
    with TestClient(app) as client:
        assert client.post("/api/profile/resume", json={
            "filename": "resume.md", "content_base64": base64.b64encode(RESUME.encode()).decode(),
            "replace_existing": True,
        }).status_code == 200
    board = BOARDS[0]
    for cycle in range(3):  # explanations never run, so they stay open
        discovery.process_board(board, f"cycle-{cycle}", client=mock_client())
        with session_scope() as session:
            repo = Repository(session)
            assert repo.open_explanations_for_board("greenhouse:elastic") == 2
            open_tasks = session.query(PendingTask).filter(PendingTask.task_type == "explain_match").all()
            scores = sorted((repo.get_match(json.loads(t.payload_json)["job_id"]).match_score for t in open_tasks), reverse=True)
            explainable = [m.match_score for m in session.query(JobMatch) if m.recommendation in ("Apply", "Review")]
            assert scores == sorted(explainable, reverse=True)[:2]  # the best-scoring jobs go first
