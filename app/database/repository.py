import json
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.database.models import (
    Application,
    ApplicationEvent,
    AuditLog,
    CandidateProfile,
    DiscoveryHistory,
    Job,
    JobMatch,
    PendingTask,
    ResumeProfile,
    ResumeVersion,
)
from app.services.duplicate_detection import DuplicateMatch, company_key, duplicate_application, titles_similar
from app.services.tailoring import check_tailored_resume


class DuplicateApplicationError(ValueError):
    pass


def as_utc(value: datetime | None) -> datetime | None:
    """SQLite returns naive datetimes; everything is stored as UTC."""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


TASK_MAX_ATTEMPTS = 3
TASK_PRIORITY = {"discover_board": 0}
DEFAULT_TASK_PRIORITY = 10
TASK_BACKOFF_SECONDS = 30


class Repository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def list_jobs(self, limit: int = 100) -> list[Job]:
        statement = select(Job).order_by(Job.date_discovered.desc()).limit(limit)
        return list(self.session.scalars(statement))

    def get_job(self, job_id: int) -> Job | None:
        return self.session.get(Job, job_id)

    def upsert_job(self, data: dict[str, Any]) -> tuple[Job, bool]:
        statement = select(Job)
        if data.get("application_url"):
            statement = statement.where(Job.application_url == data["application_url"])
        else:
            statement = statement.where(
                Job.company == data["company"],
                Job.title == data["title"],
                Job.location == data.get("location"),
            )
        existing = self.session.scalars(statement).first()
        if existing:
            return existing, False

        job = Job(**data)
        self.session.add(job)
        self.session.flush()
        return job, True

    def list_applications(self, limit: int = 100) -> list[Application]:
        statement = select(Application).order_by(Application.updated_at.desc()).limit(limit)
        return list(self.session.scalars(statement))

    def create_application(self, job_id: int) -> tuple[Application, bool]:
        existing = self.session.scalars(
            select(Application).where(Application.job_id == job_id)
        ).first()
        if existing:
            return existing, False

        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Unknown job id: {job_id}")
        history = self.session.scalars(select(Application)).all()
        priors = [
            DuplicateMatch(application.job.company, application.job.title, application.status)
            for application in history
            if application.job is not None
        ]
        duplicates = duplicate_application(job.company, job.title, priors)
        if duplicates:
            prior = duplicates[0]
            raise DuplicateApplicationError(
                f"Similar application already exists: {prior.company} - {prior.title} "
                f"({prior.application_status})"
            )

        application = Application(job_id=job_id, status="Discovered")
        self.session.add(application)
        self.session.flush()
        self._record_application_event(application, None, "Discovered", {"source": "job discovery"})
        return application, True

    def update_application_status(
        self,
        application_id: int,
        status: str,
        details: dict[str, Any] | None = None,
        submission_confirmed: bool = False,
    ) -> Application:
        application = self.session.get(Application, application_id)
        if not application:
            raise ValueError(f"Unknown application id: {application_id}")
        allowed = {
            "Discovered", "Matched", "Ready for Review", "Approved",
            "Applied", "Interview", "Rejected", "Withdrawn",
        }
        if status not in allowed:
            raise ValueError(f"Unsupported application status: {status}")
        if status == "Approved":
            raise ValueError("Use approve_application to record explicit user approval")
        if status == "Applied":
            if not application.approved_at:
                raise ValueError("Application submission requires explicit approval first")
            if not submission_confirmed:
                raise ValueError("Applied status requires explicit confirmation of successful submission")
        previous = application.status
        application.status = status
        if status == "Applied":
            application.submitted_at = datetime.now(timezone.utc)
            application.date_applied = application.submitted_at
        self.session.flush()
        event_details = dict(details or {})
        if status == "Applied":
            event_details["submission_confirmed"] = True
        self._record_application_event(application, previous, status, event_details)
        self.add_audit(
            "application_status_changed",
            "application",
            application.id,
            {"from": previous, "to": status, **(details or {})},
        )
        return application

    def approve_application(self, application_id: int) -> Application:
        application = self.session.get(Application, application_id)
        if not application:
            raise ValueError(f"Unknown application id: {application_id}")
        if application.status != "Ready for Review":
            raise ValueError("Only applications marked Ready for Review can be approved")
        previous = application.status
        application.status = "Approved"
        application.approved_at = datetime.now(timezone.utc)
        self.session.flush()
        self._record_application_event(application, previous, "Approved", {"authorization": "user"})
        self.add_audit(
            "application_approved",
            "application",
            application.id,
            {"authorization": "explicit user approval"},
        )
        return application

    def application_history(self, application_id: int) -> list[ApplicationEvent]:
        statement = (
            select(ApplicationEvent)
            .where(ApplicationEvent.application_id == application_id)
            .order_by(ApplicationEvent.created_at, ApplicationEvent.id)
        )
        return list(self.session.scalars(statement))

    def _record_application_event(
        self,
        application: Application,
        previous_status: str | None,
        status: str,
        details: dict[str, Any] | None,
    ) -> None:
        self.session.add(
            ApplicationEvent(
                application_id=application.id,
                previous_status=previous_status,
                status=status,
                details_json=json.dumps(details or {}, ensure_ascii=False),
            )
        )

    def enqueue_task(
        self,
        task_key: str,
        task_type: str,
        payload: dict[str, Any],
    ) -> tuple[PendingTask, bool]:
        existing = self.session.scalars(
            select(PendingTask).where(PendingTask.task_key == task_key)
        ).first()
        if existing:
            return existing, False
        task = PendingTask(
            task_key=task_key,
            task_type=task_type,
            payload_json=json.dumps(payload, ensure_ascii=False),
            status="pending",
        )
        self.session.add(task)
        self.session.flush()
        return task, True

    def recover_pending_tasks(self) -> int:
        interrupted = self.session.scalars(
            select(PendingTask).where(PendingTask.status == "in_progress")
        ).all()
        for task in interrupted:
            task.status = "pending"
        self.session.flush()
        return len(interrupted)

    def list_pending_tasks(self, limit: int = 100, now: datetime | None = None) -> list[PendingTask]:
        """Pending tasks that are due (tasks in retry backoff are skipped until their time)."""
        now = now or datetime.now(timezone.utc)
        statement = (
            select(PendingTask)
            .where(PendingTask.status == "pending")
            .order_by(PendingTask.created_at, PendingTask.id)
        )
        due = [
            task for task in self.session.scalars(statement)
            if task.next_attempt_at is None or as_utc(task.next_attempt_at) <= now
        ]
        # Fast network work (board fetches) goes ahead of slow CPU-bound LLM work,
        # so a new discovery cycle never waits behind a backlog of AI explanations.
        due.sort(key=lambda task: TASK_PRIORITY.get(task.task_type, DEFAULT_TASK_PRIORITY))
        return due[:limit]

    def has_open_task(self, task_type: str) -> bool:
        return self.session.scalars(
            select(PendingTask.id).where(
                PendingTask.task_type == task_type,
                PendingTask.status.in_(("pending", "in_progress")),
            )
        ).first() is not None

    def open_explanations_for_board(self, board: str) -> int:
        """Pending or in-progress explain_match tasks for jobs from one board."""
        job_ids = [
            json.loads(payload).get("job_id")
            for payload in self.session.scalars(
                select(PendingTask.payload_json).where(
                    PendingTask.task_type == "explain_match",
                    PendingTask.status.in_(("pending", "in_progress")),
                )
            )
        ]
        if not job_ids:
            return 0
        return len(self.session.scalars(select(Job.id).where(Job.id.in_(job_ids), Job.board == board)).all())

    def task_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for status in self.session.scalars(select(PendingTask.status)):
            counts[status] = counts.get(status, 0) + 1
        return counts

    def claim_pending_task(self, task_id: int) -> bool:
        result = self.session.execute(
            update(PendingTask)
            .where(PendingTask.id == task_id, PendingTask.status == "pending")
            .values(status="in_progress", attempt_count=PendingTask.attempt_count + 1)
        )
        return result.rowcount == 1

    def finish_task(self, task_id: int) -> None:
        task = self.session.get(PendingTask, task_id)
        if task:
            task.status = "done"
            task.last_error = None

    def retry_task(
        self,
        task_id: int,
        error: str,
        max_attempts: int = TASK_MAX_ATTEMPTS,
        backoff_seconds: int = TASK_BACKOFF_SECONDS,
    ) -> str:
        """Schedule a retry with exponential backoff, or mark the task failed.

        ``attempt_count`` is incremented when a task is claimed, so it already counts the
        attempt that just failed. Returns the new status.
        """
        task = self.session.get(PendingTask, task_id)
        if not task:
            return "missing"
        task.last_error = error[:2000]
        if task.attempt_count >= max_attempts:
            task.status = "failed"
            task.next_attempt_at = None
        else:
            task.status = "pending"
            delay = backoff_seconds * (2 ** max(task.attempt_count - 1, 0))
            task.next_attempt_at = datetime.now(timezone.utc) + timedelta(seconds=delay)
        self.session.flush()
        return task.status

    def add_resume_version(
        self,
        file_path: str,
        content: bytes,
        profile_family: str,
        profile_id: int | None = None,
        job_id: int | None = None,
        master_version_id: int | None = None,
        is_master: bool = False,
        factuality_confirmed: bool = False,
        document_format: str = "docx",
        resume_data: dict[str, Any] | None = None,
        source_text: str = "",
    ) -> ResumeVersion:
        if profile_family not in {"master", "ai_infrastructure", "distributed_systems", "senior_backend"}:
            raise ValueError(f"Unsupported resume profile family: {profile_family}")
        if is_master and self.session.scalars(
            select(ResumeVersion).where(ResumeVersion.is_master.is_(True))
        ).first():
            raise ValueError("The original master resume is immutable and already registered")
        if is_master and resume_data is None:
            raise ValueError("The master resume's structured content is required")
        if not is_master and not master_version_id:
            raise ValueError("Generated resume versions must reference the master resume version")
        if master_version_id:
            master = self.session.get(ResumeVersion, master_version_id)
            if not master or not master.is_master:
                raise ValueError("Resume version must reference the registered master resume")
            if not resume_data:
                raise ValueError("Generated resume structured content is required for factuality validation")
            if not master.resume_data_json:
                raise ValueError("The master resume has no structured content for factuality validation")
            result = check_tailored_resume(
                json.loads(master.resume_data_json),
                resume_data,
                source_text,
            )
            if not result.passed:
                raise ValueError("Resume factuality check failed: " + "; ".join(result.warnings))
            factuality_confirmed = True
        version = ResumeVersion(
            file_path=file_path,
            document_format=document_format,
            profile_family=profile_family,
            profile_id=profile_id,
            job_id=job_id,
            master_version_id=master_version_id,
            factuality_confirmed=factuality_confirmed,
            is_master=is_master,
            content_sha256=hashlib.sha256(content).hexdigest(),
            resume_data_json=json.dumps(resume_data, ensure_ascii=False) if resume_data is not None else None,
        )
        self.session.add(version)
        self.session.flush()
        return version

    def save_resume_profile(
        self,
        family: str,
        profile_data: dict[str, Any],
        master_version_id: int,
    ) -> ResumeProfile:
        profile_names = {
            "ai_infrastructure": "AI Infrastructure",
            "distributed_systems": "Distributed Systems",
            "senior_backend": "Senior Backend",
        }
        if family not in profile_names:
            raise ValueError(f"Unsupported resume profile family: {family}")
        master = self.session.get(ResumeVersion, master_version_id)
        if not master or not master.is_master:
            raise ValueError("Resume profile must reference the registered master resume")
        if not master.resume_data_json:
            raise ValueError("The master resume has no structured content for factuality validation")
        result = check_tailored_resume(json.loads(master.resume_data_json), profile_data)
        if not result.passed:
            raise ValueError("Resume profile factuality check failed: " + "; ".join(result.warnings))
        profile = self.session.scalars(
            select(ResumeProfile).where(ResumeProfile.family == family)
        ).first()
        if profile:
            profile.profile_json = json.dumps(profile_data, ensure_ascii=False)
            profile.master_version_id = master_version_id
        else:
            profile = ResumeProfile(
                family=family,
                name=profile_names[family],
                profile_json=json.dumps(profile_data, ensure_ascii=False),
                master_version_id=master_version_id,
            )
            self.session.add(profile)
        self.session.flush()
        return profile

    def list_matches(self, limit: int = 100) -> list[JobMatch]:
        statement = select(JobMatch).order_by(JobMatch.match_score.desc()).limit(limit)
        return list(self.session.scalars(statement))

    def get_profile(self) -> CandidateProfile | None:
        return self.session.scalars(select(CandidateProfile).order_by(CandidateProfile.id.desc())).first()

    def add_audit(
        self,
        event_type: str,
        entity_type: str | None = None,
        entity_id: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> AuditLog:
        record = AuditLog(
            event_type=event_type,
            entity_type=entity_type,
            entity_id=entity_id,
            details_json=json.dumps(details or {}, ensure_ascii=False),
        )
        self.session.add(record)
        self.session.flush()
        return record

    # ------------------------------------------------------------------ Phase 3

    def save_candidate_profile(
        self,
        name: str | None,
        skills: list[str],
        preferences: dict[str, Any],
        resume_path: str | None = None,
    ) -> CandidateProfile:
        profile = self.get_profile()
        if profile is None:
            profile = CandidateProfile()
            self.session.add(profile)
        if name is not None:
            profile.name = name
        if resume_path is not None:
            profile.master_resume_path = resume_path
        profile.skills_json = json.dumps(skills, ensure_ascii=False)
        profile.profile_json = json.dumps(preferences, ensure_ascii=False)
        self.session.flush()
        return profile

    def upsert_discovered_job(self, data: dict[str, Any], now: datetime | None = None) -> tuple[Job, str]:
        """Insert or refresh a discovered job.

        Returns (job, status) where status is one of:
        ``new``, ``updated`` (content changed), ``unchanged`` (seen before, same content) or
        ``duplicate`` (same posting under another ID/URL, or the same company + similar
        title in the same location as an existing job).
        """
        now = now or datetime.now(timezone.utc)
        existing = None
        if data.get("external_id"):
            existing = self.session.scalars(
                select(Job).where(Job.external_id == data["external_id"])
            ).first()
        if existing is not None:
            existing.last_seen_at = now
            if existing.content_hash == data.get("content_hash"):
                return existing, "unchanged"
            for key, value in data.items():
                if key not in {"external_id", "date_discovered", "created_at"}:
                    setattr(existing, key, value)
            self.session.flush()
            return existing, "updated"

        if data.get("application_url"):
            same_url = self.session.scalars(
                select(Job).where(Job.application_url == data["application_url"])
            ).first()
            if same_url is not None:
                same_url.last_seen_at = now
                return same_url, "duplicate"

        original = self._similar_job(data)
        job = Job(**data, last_seen_at=now, date_discovered=now)
        if original is not None:
            job.duplicate_of_job_id = original.id
        self.session.add(job)
        self.session.flush()
        return job, ("duplicate" if original is not None else "new")

    def _similar_job(self, data: dict[str, Any]) -> Job | None:
        key = company_key(data.get("company") or "")
        candidates = self.session.scalars(
            select(Job).where(
                Job.location == data.get("location"),
                Job.duplicate_of_job_id.is_(None),
            )
        )
        for job in candidates:
            if company_key(job.company) == key and titles_similar(job.title, data.get("title") or ""):
                return job
        return None

    def save_match(self, job_id: int, result: dict[str, Any], profile_version: str) -> JobMatch:
        match = self.session.scalars(select(JobMatch).where(JobMatch.job_id == job_id)).first()
        if match is None:
            match = JobMatch(job_id=job_id)
            self.session.add(match)
        previous_score = match.match_score
        match.match_score = result["match_score"]
        match.recommendation = result["recommendation"]
        match.matching_skills_json = json.dumps(result["matching_skills"])
        match.missing_skills_json = json.dumps(result["missing_skills"])
        match.concerns_json = json.dumps(result["concerns"])
        match.explanation = result["explanation"]
        match.profile_family = result["profile_family"]
        match.seniority_fit = result["seniority_fit"][:200]
        match.experience_fit = result["experience_fit"][:200]
        match.location_fit = result["location_fit"][:200]
        match.sponsorship_status = result["sponsorship_status"]
        breakdown = {**result["breakdown"], "profile_version": profile_version}
        if result.get("context"):
            breakdown["context_fit"] = result["context"]
        match.score_breakdown_json = json.dumps(breakdown)
        if previous_score != match.match_score:
            match.ai_status = None
            match.ai_explanation = None
        self.session.flush()
        return match

    def get_match(self, job_id: int) -> JobMatch | None:
        return self.session.scalars(select(JobMatch).where(JobMatch.job_id == job_id)).first()

    def start_discovery(self, run_id: str, board: str) -> DiscoveryHistory:
        entry = DiscoveryHistory(run_id=run_id, board=board, status="running")
        self.session.add(entry)
        self.session.flush()
        return entry

    def list_discovery_history(self, limit: int = 200) -> list[DiscoveryHistory]:
        statement = select(DiscoveryHistory).order_by(DiscoveryHistory.id.desc()).limit(limit)
        return list(self.session.scalars(statement))

    def last_successful_discovery(self) -> datetime | None:
        value = self.session.scalars(
            select(DiscoveryHistory.finished_at)
            .where(DiscoveryHistory.status == "success")
            .order_by(DiscoveryHistory.finished_at.desc())
        ).first()
        return as_utc(value)

    def matchable_jobs(self) -> list[Job]:
        return list(self.session.scalars(select(Job).where(Job.duplicate_of_job_id.is_(None))))
