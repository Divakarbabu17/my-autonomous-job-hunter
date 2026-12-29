from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


settings.data_dir.mkdir(parents=True, exist_ok=True)
settings.database_path.parent.mkdir(parents=True, exist_ok=True)

engine = create_engine(
    settings.resolved_database_url,
    connect_args={"check_same_thread": False} if settings.resolved_database_url.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def init_db() -> None:
    from app.database import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _migrate_existing_schema()


def _migrate_existing_schema() -> None:
    additions = {
        "jobs": {
            "visa_sponsorship_status": "VARCHAR(30) NOT NULL DEFAULT 'unknown'",
            "visa_sponsorship_evidence": "TEXT",
            "visa_sponsorship_source_url": "VARCHAR(1000)",
            "board": "VARCHAR(200)",
            "work_mode": "VARCHAR(20)",
            "required_skills_json": "TEXT",
            "experience_years_min": "INTEGER",
            "posted_at": "DATETIME",
            "content_hash": "VARCHAR(64)",
            "last_seen_at": "DATETIME",
            "duplicate_of_job_id": "INTEGER",
        },
        "job_matches": {
            "profile_family": "VARCHAR(50)",
            "seniority_fit": "VARCHAR(200)",
            "experience_fit": "VARCHAR(200)",
            "location_fit": "VARCHAR(200)",
            "sponsorship_status": "VARCHAR(30)",
            "score_breakdown_json": "TEXT",
            "ai_explanation": "TEXT",
            "ai_status": "VARCHAR(30)",
        },
        "resume_versions": {
            "profile_id": "INTEGER",
            "master_version_id": "INTEGER",
            "profile_family": "VARCHAR(50)",
            "is_master": "BOOLEAN NOT NULL DEFAULT 0",
            "content_sha256": "VARCHAR(64)",
            "resume_data_json": "TEXT",
        },
        "pending_tasks": {"last_error": "TEXT"},
        "applications": {
            "application_url": "VARCHAR(1000)",
            "submission_method": "VARCHAR(20)",
            "human_action_kind": "VARCHAR(40)",
            "human_action_reason": "TEXT",
            "pending_fields_json": "TEXT",
            "progress_json": "TEXT",
            "answers_json": "TEXT",
            "cover_letter_text": "TEXT",
            "resume_filename": "VARCHAR(300)",
            "resume_sha256": "VARCHAR(64)",
            "confirmation_reference": "VARCHAR(300)",
            "confirmation_text": "TEXT",
            "confirmation_url": "VARCHAR(1000)",
            "automation_attempts": "INTEGER NOT NULL DEFAULT 0",
            "last_error": "TEXT",
        },
    }
    with engine.begin() as connection:
        inspector = inspect(connection)
        for table, columns in additions.items():
            if not inspector.has_table(table):
                continue
            existing = {column["name"] for column in inspector.get_columns(table)}
            for name, definition in columns.items():
                if name not in existing:
                    connection.exec_driver_sql(
                        f'ALTER TABLE "{table}" ADD COLUMN "{name}" {definition}'
                    )


@contextmanager
def session_scope() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
