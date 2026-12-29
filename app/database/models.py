from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, LargeBinary, String, Text, UniqueConstraint, event, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class CandidateProfile(Base):
    __tablename__ = "candidate_profiles"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[Optional[str]] = mapped_column(String(200))
    master_resume_path: Mapped[Optional[str]] = mapped_column(String(500))
    skills_json: Mapped[Optional[str]] = mapped_column(Text)
    profile_json: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (UniqueConstraint("company", "title", "location", "application_url", name="uq_job"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(300), index=True)
    company: Mapped[str] = mapped_column(String(300), index=True)
    location: Mapped[Optional[str]] = mapped_column(String(300), index=True)
    country: Mapped[Optional[str]] = mapped_column(String(100), index=True)
    description: Mapped[Optional[str]] = mapped_column(Text)
    salary: Mapped[Optional[str]] = mapped_column(String(200))
    experience_requirements: Mapped[Optional[str]] = mapped_column(Text)
    application_url: Mapped[Optional[str]] = mapped_column(String(1000))
    visa_sponsorship: Mapped[Optional[bool]] = mapped_column(Boolean)
    visa_sponsorship_status: Mapped[str] = mapped_column(String(30), default="unknown")
    visa_sponsorship_evidence: Mapped[Optional[str]] = mapped_column(Text)
    visa_sponsorship_source_url: Mapped[Optional[str]] = mapped_column(String(1000))
    relocation_supported: Mapped[Optional[bool]] = mapped_column(Boolean)
    source: Mapped[Optional[str]] = mapped_column(String(200))
    external_id: Mapped[Optional[str]] = mapped_column(String(300), index=True)
    board: Mapped[Optional[str]] = mapped_column(String(200), index=True)
    work_mode: Mapped[Optional[str]] = mapped_column(String(20))  # remote | hybrid | onsite | unknown
    required_skills_json: Mapped[Optional[str]] = mapped_column(Text)
    experience_years_min: Mapped[Optional[int]] = mapped_column(Integer)
    posted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    content_hash: Mapped[Optional[str]] = mapped_column(String(64))
    last_seen_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    duplicate_of_job_id: Mapped[Optional[int]] = mapped_column(ForeignKey("jobs.id"))
    date_discovered: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    matches: Mapped[list["JobMatch"]] = relationship(back_populates="job", cascade="all, delete-orphan")
    applications: Mapped[list["Application"]] = relationship(back_populates="job", cascade="all, delete-orphan")


class JobMatch(Base):
    __tablename__ = "job_matches"

    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id"), unique=True)
    match_score: Mapped[int] = mapped_column(Integer)
    matching_skills_json: Mapped[Optional[str]] = mapped_column(Text)
    missing_skills_json: Mapped[Optional[str]] = mapped_column(Text)
    concerns_json: Mapped[Optional[str]] = mapped_column(Text)
    recommendation: Mapped[str] = mapped_column(String(20))
    explanation: Mapped[Optional[str]] = mapped_column(Text)
    profile_family: Mapped[Optional[str]] = mapped_column(String(50))
    seniority_fit: Mapped[Optional[str]] = mapped_column(String(200))
    experience_fit: Mapped[Optional[str]] = mapped_column(String(200))
    location_fit: Mapped[Optional[str]] = mapped_column(String(200))
    sponsorship_status: Mapped[Optional[str]] = mapped_column(String(30))
    score_breakdown_json: Mapped[Optional[str]] = mapped_column(Text)
    ai_explanation: Mapped[Optional[str]] = mapped_column(Text)
    ai_status: Mapped[Optional[str]] = mapped_column(String(30))  # pending | done | failed | skipped
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    job: Mapped["Job"] = relationship(back_populates="matches")


class ResumeVersion(Base):
    __tablename__ = "resume_versions"

    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[Optional[int]] = mapped_column(ForeignKey("jobs.id"))
    profile_id: Mapped[Optional[int]] = mapped_column(ForeignKey("resume_profiles.id"))
    master_version_id: Mapped[Optional[int]] = mapped_column(ForeignKey("resume_versions.id"))
    profile_family: Mapped[Optional[str]] = mapped_column(String(50))
    file_path: Mapped[str] = mapped_column(String(500))
    document_format: Mapped[str] = mapped_column(String(20), default="docx")
    factuality_confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    is_master: Mapped[bool] = mapped_column(Boolean, default=False)
    content_sha256: Mapped[Optional[str]] = mapped_column(String(64), index=True)
    resume_data_json: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ResumeProfile(Base):
    __tablename__ = "resume_profiles"
    __table_args__ = (UniqueConstraint("family", name="uq_resume_profile_family"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    family: Mapped[str] = mapped_column(String(50))
    name: Mapped[str] = mapped_column(String(100))
    profile_json: Mapped[str] = mapped_column(Text)
    master_version_id: Mapped[Optional[int]] = mapped_column(ForeignKey("resume_versions.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class Application(Base):
    __tablename__ = "applications"

    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id"), unique=True)
    status: Mapped[str] = mapped_column(String(30), default="Discovered", index=True)
    date_applied: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    resume_version_id: Mapped[Optional[int]] = mapped_column(ForeignKey("resume_versions.id"))
    recruiter_contact: Mapped[Optional[str]] = mapped_column(String(300))
    interview_status: Mapped[Optional[str]] = mapped_column(String(100))
    follow_up_date: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    notes: Mapped[Optional[str]] = mapped_column(Text)
    draft_json: Mapped[Optional[str]] = mapped_column(Text)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    submitted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    # --- application automation (Phase 4) ---
    application_url: Mapped[Optional[str]] = mapped_column(String(1000))
    submission_method: Mapped[Optional[str]] = mapped_column(String(20))  # automated | manual
    human_action_kind: Mapped[Optional[str]] = mapped_column(String(40))
    human_action_reason: Mapped[Optional[str]] = mapped_column(Text)
    pending_fields_json: Mapped[Optional[str]] = mapped_column(Text)  # questions waiting for the user
    progress_json: Mapped[Optional[str]] = mapped_column(Text)  # last completed step, survives restarts
    answers_json: Mapped[Optional[str]] = mapped_column(Text)  # questions and answers prepared/submitted
    cover_letter_text: Mapped[Optional[str]] = mapped_column(Text)
    resume_filename: Mapped[Optional[str]] = mapped_column(String(300))
    resume_sha256: Mapped[Optional[str]] = mapped_column(String(64))
    confirmation_reference: Mapped[Optional[str]] = mapped_column(String(300))
    confirmation_text: Mapped[Optional[str]] = mapped_column(Text)
    confirmation_url: Mapped[Optional[str]] = mapped_column(String(1000))
    automation_attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    job: Mapped["Job"] = relationship(back_populates="applications")
    events: Mapped[list["ApplicationEvent"]] = relationship(
        back_populates="application", cascade="all, delete-orphan"
    )
    snapshot: Mapped[Optional["JobSnapshot"]] = relationship(back_populates="application", uselist=False)
    documents: Mapped[list["ApplicationDocument"]] = relationship(back_populates="application")


class JobSnapshot(Base):
    """Immutable copy of the job posting taken when the application was prepared.

    Postings change or disappear; the application record must not depend on the live URL.
    """

    __tablename__ = "job_snapshots"

    id: Mapped[int] = mapped_column(primary_key=True)
    application_id: Mapped[int] = mapped_column(ForeignKey("applications.id"), unique=True, index=True)
    job_id: Mapped[Optional[int]] = mapped_column(Integer)
    company: Mapped[str] = mapped_column(String(300))
    title: Mapped[str] = mapped_column(String(300))
    location: Mapped[Optional[str]] = mapped_column(String(300))
    country: Mapped[Optional[str]] = mapped_column(String(100))
    application_url: Mapped[Optional[str]] = mapped_column(String(1000))
    source: Mapped[Optional[str]] = mapped_column(String(100))
    board: Mapped[Optional[str]] = mapped_column(String(200))
    salary: Mapped[Optional[str]] = mapped_column(String(200))
    posted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    description: Mapped[str] = mapped_column(Text)
    content_sha256: Mapped[str] = mapped_column(String(64))
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    application: Mapped["Application"] = relationship(back_populates="snapshot")


class ApplicationDocument(Base):
    """Exact bytes of a document used in an application (resume, cover letter, evidence)."""

    __tablename__ = "application_documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    application_id: Mapped[int] = mapped_column(ForeignKey("applications.id"), index=True)
    kind: Mapped[str] = mapped_column(String(40))  # resume | cover_letter | confirmation_screenshot
    filename: Mapped[str] = mapped_column(String(300))
    media_type: Mapped[str] = mapped_column(String(100))
    content: Mapped[bytes] = mapped_column(LargeBinary)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    application: Mapped["Application"] = relationship(back_populates="documents")


class ImmutableRecordError(RuntimeError):
    pass


@event.listens_for(JobSnapshot, "before_update")
@event.listens_for(ApplicationDocument, "before_update")
def _refuse_update(mapper, connection, target) -> None:  # noqa: ANN001
    raise ImmutableRecordError(f"{type(target).__name__} records are immutable once written")


@event.listens_for(JobSnapshot, "before_delete")
@event.listens_for(ApplicationDocument, "before_delete")
def _refuse_delete(mapper, connection, target) -> None:  # noqa: ANN001
    raise ImmutableRecordError(f"{type(target).__name__} records cannot be deleted")


class ApplicationEvent(Base):
    __tablename__ = "application_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    application_id: Mapped[int] = mapped_column(ForeignKey("applications.id"), index=True)
    previous_status: Mapped[Optional[str]] = mapped_column(String(30))
    status: Mapped[str] = mapped_column(String(30))
    details_json: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    application: Mapped["Application"] = relationship(back_populates="events")


class AgentRun(Base):
    __tablename__ = "agent_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    stopped_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    state: Mapped[str] = mapped_column(String(30))
    summary_json: Mapped[Optional[str]] = mapped_column(Text)


class PendingTask(Base):
    __tablename__ = "pending_tasks"
    __table_args__ = (UniqueConstraint("task_key", name="uq_pending_task_key"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    task_key: Mapped[str] = mapped_column(String(300), index=True)
    task_type: Mapped[str] = mapped_column(String(100), index=True)
    payload_json: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(30), default="pending", index=True)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[Optional[str]] = mapped_column(Text)
    next_attempt_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(primary_key=True)
    event_type: Mapped[str] = mapped_column(String(100), index=True)
    entity_type: Mapped[Optional[str]] = mapped_column(String(100))
    entity_id: Mapped[Optional[int]] = mapped_column(Integer)
    details_json: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DiscoveryHistory(Base):
    """One row per job-board fetch. Rows sharing ``run_id`` belong to one discovery cycle."""

    __tablename__ = "discovery_history"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(String(50), index=True)
    board: Mapped[str] = mapped_column(String(200), index=True)
    status: Mapped[str] = mapped_column(String(20), default="running")  # running | success | failed
    jobs_seen: Mapped[int] = mapped_column(Integer, default=0)
    jobs_in_scope: Mapped[int] = mapped_column(Integer, default=0)
    jobs_new: Mapped[int] = mapped_column(Integer, default=0)
    jobs_updated: Mapped[int] = mapped_column(Integer, default=0)
    jobs_unchanged: Mapped[int] = mapped_column(Integer, default=0)
    jobs_duplicate: Mapped[int] = mapped_column(Integer, default=0)
    jobs_relevant: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[Optional[str]] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))


class PlatformConnection(Base):
    """One row per account platform (naukri, linkedin). Secrets never live here: the session
    itself is stored encrypted on disk (app/services/connections/vault.py), passwords never."""

    __tablename__ = "platform_connections"

    id: Mapped[int] = mapped_column(primary_key=True)
    platform: Mapped[str] = mapped_column(String(30), unique=True)
    # Disconnected | Connecting | Connected | Login Required
    status: Mapped[str] = mapped_column(String(30), default="Disconnected")
    status_detail: Mapped[Optional[str]] = mapped_column(Text)
    # Something only the user can do right now (captcha | otp | confirmation | upload_error | ...)
    needs_action: Mapped[Optional[str]] = mapped_column(String(40))
    login_session_id: Mapped[Optional[str]] = mapped_column(String(40))  # new for every successful login
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    last_sync_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    session_expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class ResumeRefreshAttempt(Base):
    """Every forced resume upload to a platform profile (never skipped for an identical file)."""

    __tablename__ = "resume_refresh_attempts"
    __table_args__ = (
        # At most one refresh in progress per login session, enforced by the database too.
        Index("uq_refresh_in_progress", "platform", "login_session_id", unique=True,
              sqlite_where=text("status = 'in_progress'")),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    platform: Mapped[str] = mapped_column(String(30), index=True)
    login_session_id: Mapped[str] = mapped_column(String(40))
    trigger: Mapped[str] = mapped_column(String(20))  # login | retry
    resume_filename: Mapped[Optional[str]] = mapped_column(String(300))
    resume_sha256: Mapped[Optional[str]] = mapped_column(String(64))  # identifies the file; never used to skip
    status: Mapped[str] = mapped_column(String(20), default="in_progress")  # in_progress | success | failure
    intervention: Mapped[Optional[str]] = mapped_column(String(40))  # why the user is needed, if they are
    detail: Mapped[Optional[str]] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
