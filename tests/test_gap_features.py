import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.lifecycle import AgentLifecycleState, ApplicationLifecycle
from app.database.database import Base, init_db, session_scope
from app.database.models import PendingTask
from app.database.repository import DuplicateApplicationError, Repository
from app.services import job_sources
from app.services.job_sources import extract_sponsorship


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    session: Session = factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_sponsorship_classification_preserves_evidence_source() -> None:
    url = "https://example.test/jobs/role"
    confirmed = extract_sponsorship("Visa sponsorship is available for this role.", url)
    possible = extract_sponsorship("We may sponsor work visas on a case-by-case basis.", url)
    unknown = extract_sponsorship("We are an equal opportunity employer.", url)
    unavailable = extract_sponsorship("We do not offer visa sponsorship.", url)

    assert confirmed.status == "confirmed"
    assert confirmed.evidence and confirmed.source_url == url
    assert possible.status == "possible"
    assert possible.evidence and possible.source_url == url
    assert unknown.status == "unknown"
    assert unknown.evidence is None and unknown.source_url is None
    assert unavailable.status == "unavailable"
    assert unavailable.evidence and unavailable.source_url == url


def test_ashby_adapter_normalizes_public_posting(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_get_json(client, url):
        assert "ashbyhq.com/posting-api/job-board/example" in url
        return {
            "jobs": [
                {
                    "id": "role-1",
                    "title": "Senior AI Platform Engineer",
                    "location": "Berlin, Germany",
                    "descriptionHtml": "<p>Visa sponsorship is available.</p>",
                    "jobUrl": "https://jobs.example.test/role-1",
                }
            ]
        }

    monkeypatch.setattr(job_sources, "get_json", fake_get_json)
    import asyncio

    jobs = asyncio.run(job_sources.fetch_ashby("example"))
    assert len(jobs) == 1
    assert jobs[0].source == "ashby"
    assert jobs[0].country == "Germany"
    assert jobs[0].visa_sponsorship.status == "confirmed"
    database_row = jobs[0].to_database()
    assert database_row["visa_sponsorship_evidence"]
    assert database_row["visa_sponsorship_source_url"] == "https://jobs.example.test/role-1"


def test_resume_profiles_and_versions_retain_master_and_validate_truth(db_session: Session) -> None:
    company = f"Master Company {uuid.uuid4()}"
    master_data = {
        "name": "Candidate Example",
        "experience": [
            {"company": company, "title": "Senior Software Engineer", "start": "2020", "end": "Present"}
        ],
        "skills": ["Go", "Python", "Distributed Systems"],
    }
    repository = Repository(db_session)
    master = repository.add_resume_version(
        "data/resumes/master.docx",
        b"immutable master bytes",
        "master",
        is_master=True,
        resume_data=master_data,
    )
    infra = repository.save_resume_profile("ai_infrastructure", master_data, master.id)
    distributed = repository.save_resume_profile("distributed_systems", master_data, master.id)
    backend = repository.save_resume_profile("senior_backend", master_data, master.id)
    version = repository.add_resume_version(
        "data/resumes/generated/infra.docx",
        b"tailored version bytes",
        "ai_infrastructure",
        profile_id=infra.id,
        master_version_id=master.id,
        resume_data=master_data,
    )
    assert {infra.family, distributed.family, backend.family} == {
        "ai_infrastructure", "distributed_systems", "senior_backend"
    }
    assert version.is_master is False
    assert version.master_version_id == master.id
    assert version.factuality_confirmed is True
    assert version.content_sha256 is not None
    with pytest.raises(ValueError, match="factuality"):
        repository.add_resume_version(
            "data/resumes/generated/fabricated.docx",
            b"fabricated",
            "senior_backend",
            master_version_id=master.id,
            resume_data={
                "name": "Candidate Example",
                "experience": [
                    {"company": "Invented Employer", "title": "CTO", "start": "2020", "end": "Present"}
                ],
            },
        )


def test_duplicate_application_prevention_and_approval_history(db_session: Session) -> None:
    suffix = str(uuid.uuid4())
    repository = Repository(db_session)
    first_job, _ = repository.upsert_job(
        {
            "title": "Senior Backend Software Engineer",
            "company": f"Example Systems {suffix} Inc.",
            "location": "Berlin",
            "application_url": f"https://example.test/{suffix}/first",
        }
    )
    first_app, created = repository.create_application(first_job.id)
    assert created

    duplicate_job, _ = repository.upsert_job(
        {
            "title": "Backend Engineer",
            "company": f"Example Systems {suffix}",
            "location": "Berlin",
            "application_url": f"https://example.test/{suffix}/second",
        }
    )
    with pytest.raises(DuplicateApplicationError):
        repository.create_application(duplicate_job.id)

    with pytest.raises(ValueError, match="requires explicit approval"):
        repository.update_application_status(first_app.id, "Applied")
    repository.update_application_status(first_app.id, "Ready for Review")
    repository.approve_application(first_app.id)
    with pytest.raises(ValueError, match="confirmation"):
        repository.update_application_status(
            first_app.id,
            "Applied",
            submission_confirmed=False,
        )
    repository.update_application_status(first_app.id, "Applied", submission_confirmed=True)
    events = repository.application_history(first_app.id)
    assert [event.status for event in events] == [
        "Discovered", "Ready for Review", "Approved", "Applied"
    ]


def test_pending_task_survives_and_recovers_after_restart() -> None:
    init_db()
    key = f"task-{uuid.uuid4()}"
    with session_scope() as session:
        repository = Repository(session)
        task, created = repository.enqueue_task(key, "future-job-discovery", {"country": "Germany"})
        assert created
        task.status = "in_progress"
    with session_scope() as session:
        repository = Repository(session)
        assert repository.recover_pending_tasks() == 1
        pending = repository.list_pending_tasks()
        assert any(task.task_key == key for task in pending)
        duplicate, created = repository.enqueue_task(key, "future-job-discovery", {"country": "Germany"})
        assert not created
        assert duplicate.task_key == key


def test_lifecycle_start_stop_is_idempotent_and_graceful() -> None:
    class FakeScheduler:
        def __init__(self) -> None:
            self.running = False
            self.jobs = []
            self.shutdown_calls = []

        def add_job(self, function, trigger, **kwargs) -> None:
            self.jobs.append((function, trigger, kwargs))

        def start(self) -> None:
            self.running = True

        def shutdown(self, wait: bool = True) -> None:
            self.shutdown_calls.append(wait)
            self.running = False

    created = []

    def factory():
        scheduler = FakeScheduler()
        created.append(scheduler)
        return scheduler

    lifecycle = ApplicationLifecycle(scheduler_factory=factory)
    assert lifecycle.start() is True
    assert lifecycle.start() is False
    assert len(created) == 1
    assert lifecycle.state is AgentLifecycleState.RUNNING
    assert lifecycle.stop() is True
    assert lifecycle.stop() is False
    assert created[0].shutdown_calls == [True]
    assert lifecycle.state is AgentLifecycleState.STOPPED


def test_lifecycle_worker_completes_registered_durable_task() -> None:
    init_db()
    key = f"worker-{uuid.uuid4()}"
    with session_scope() as session:
        Repository(session).enqueue_task(key, "test-handler", {"value": "persisted"})

    class FakeScheduler:
        running = False

        def add_job(self, function, trigger, **kwargs) -> None:
            pass

        def start(self) -> None:
            self.running = True

        def shutdown(self, wait: bool = True) -> None:
            self.running = False

    received = []
    lifecycle = ApplicationLifecycle(scheduler_factory=FakeScheduler)
    lifecycle.register_handler("test-handler", received.append)
    lifecycle._run_pending_tasks()
    assert received == [{"value": "persisted"}]
    with session_scope() as session:
        task = session.query(PendingTask).filter_by(task_key=key).one()
        assert task.status == "done"

