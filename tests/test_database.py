import uuid

from app.database.database import init_db, session_scope
from app.database.repository import Repository


def test_database_creates_job_without_duplicate_application_url() -> None:
    init_db()
    application_url = f"https://example.com/jobs/{uuid.uuid4()}"
    with session_scope() as session:
        repository = Repository(session)
        job, created = repository.upsert_job(
            {
                "title": "Senior Backend Engineer",
                "company": "Example Systems",
                "location": "Berlin",
                "country": "Germany",
                "application_url": application_url,
            }
        )
        assert created
        duplicate, created = repository.upsert_job(
            {
                "title": "Senior Backend Engineer",
                "company": "Example Systems",
                "location": "Berlin",
                "country": "Germany",
                "application_url": application_url,
            }
        )
        assert not created
        assert duplicate.id == job.id

