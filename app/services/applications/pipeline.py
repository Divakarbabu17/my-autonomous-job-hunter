"""Application state machine: persistent, restart-safe, never submits twice.

    Queued -> Preparing -> Human Action Required   (CAPTCHA, login, questions, policy...)
                        -> Ready to Submit         (approval_required mode; waits for you)
                        -> Submitting -> Applied   (confirmation page seen)
                                      -> Human Action Required (unverified: you check)
    Failed after repeated browser/network errors before anything was submitted.

Every transition is an ApplicationEvent; the job posting is frozen in a JobSnapshot and the
exact resume / cover letter bytes in ApplicationDocument rows, all immutable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select

from app.core.config import settings
from app.database.database import session_scope
from app.database.models import Application, ApplicationDocument, Job, JobMatch, JobSnapshot, PendingTask
from app.database.repository import Repository
from app.services.applications.answers import ApplicantContext, ApplicationPlan, build_plan
from app.services.applications.executor import (
    ApplicationExecutor,
    ExecutionRequest,
    ExecutionResult,
    PlaywrightExecutor,
    TransientApplicationError,
)
from app.services.applications.forms import FormSchema
from app.services.applications.memory import make_entry, upsert
from app.services.applications.policy import submission_permitted
from app.services.duplicate_detection import company_key, titles_similar
from app.services.profile import FAMILIES, CandidatePreferences

logger = logging.getLogger("job_hunter.applications")

APPLY_TASK = "apply_job"
QUEUED, PREPARING, HUMAN, READY = "Queued", "Preparing", "Human Action Required", "Ready to Submit"
SUBMITTING, APPLIED, FAILED, CANCELLED = "Submitting", "Applied", "Failed", "Cancelled"
INTERVIEW, REJECTED = "Interview", "Rejected"
SUBMITTED_STATUSES = {APPLIED, INTERVIEW, REJECTED}
ACTIVE_STATUSES = {QUEUED, PREPARING, READY, SUBMITTING}
LEGACY_STATUSES = {"Discovered", "Matched", "Ready for Review", "Approved"}
MAX_AUTOMATION_ATTEMPTS = 3

_executor_factory: Any = PlaywrightExecutor


def set_executor_factory(factory: Any) -> None:
    """Tests inject an executor; production uses Playwright."""
    global _executor_factory
    _executor_factory = factory


class ApplicationError(ValueError):
    pass


# --------------------------------------------------------------------------- helpers
def _now() -> datetime:
    return datetime.now(timezone.utc)


def _progress(application: Application) -> dict[str, Any]:
    return json.loads(application.progress_json or "{}")


def _set_progress(application: Application, **changes: Any) -> None:
    progress = _progress(application)
    progress.update(changes)
    application.progress_json = json.dumps(progress, ensure_ascii=False)


def _transition(repository: Repository, application: Application, status: str, **details: Any) -> None:
    previous = application.status
    application.status = status
    repository.session.flush()
    repository._record_application_event(application, previous, status, details)
    repository.add_audit("application_status_changed", "application", application.id, {"from": previous, "to": status})


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ensure_snapshot(repository: Repository, application: Application) -> JobSnapshot:
    """Freeze the posting the first time the application is worked on; never changed after."""
    existing = repository.session.scalars(select(JobSnapshot).where(JobSnapshot.application_id == application.id)).first()
    if existing:
        return existing
    job = application.job
    description = job.description or ""
    snapshot = JobSnapshot(
        application_id=application.id, job_id=job.id, company=job.company, title=job.title,
        location=job.location, country=job.country, application_url=job.application_url,
        source=job.source, board=job.board, salary=job.salary, posted_at=job.posted_at,
        description=description, content_sha256=_sha(description.encode("utf-8")),
    )
    repository.session.add(snapshot)
    repository.session.flush()
    return snapshot


def _store_document(repository: Repository, application: Application, kind: str, filename: str, media_type: str, content: bytes) -> ApplicationDocument:
    sha = _sha(content)
    existing = repository.session.scalars(
        select(ApplicationDocument).where(
            ApplicationDocument.application_id == application.id,
            ApplicationDocument.kind == kind,
            ApplicationDocument.sha256 == sha,
        )
    ).first()
    if existing:
        return existing
    document = ApplicationDocument(
        application_id=application.id, kind=kind, filename=filename, media_type=media_type, content=content, sha256=sha,
    )
    repository.session.add(document)
    repository.session.flush()
    return document


def _load_preferences(repository: Repository) -> tuple[CandidatePreferences, Any]:
    profile = repository.get_profile()
    if profile is None or not profile.profile_json:
        raise ApplicationError("Upload your resume in the Profile tab first.")
    return CandidatePreferences.from_dict(json.loads(profile.profile_json)), profile


CONTACT_FIELDS = {"first_name", "last_name", "email", "phone", "linkedin", "github", "website", "city", "preferred_name"}


def applicant_context(repository: Repository) -> ApplicantContext:
    prefs, profile = _load_preferences(repository)
    contact = dict(prefs.contact)
    confirmed = set(contact) if prefs.contact_verified else set()
    # Personal details the user typed into an application question count as confirmed by them.
    # A confirmed Profile contact form always wins over them.
    for entry in prefs.saved_answers:
        role, value = entry.get("role"), (entry.get("answer") or "").strip()
        if not value:
            continue
        if role == "full_name":
            parts = value.split()
            for name_field, name_value in (("first_name", parts[0]), ("last_name", " ".join(parts[1:]))):
                if name_value and name_field not in confirmed:
                    contact[name_field] = name_value
                    confirmed.add(name_field)
        elif role in CONTACT_FIELDS and role not in confirmed:
            contact[role] = value
            confirmed.add(role)
    return ApplicantContext(
        contact=contact, contact_verified=prefs.contact_verified, full_name=profile.name,
        headline=prefs.headline, years_experience=prefs.years_experience,
        skills=json.loads(profile.skills_json or "[]"), resumes=prefs.resumes,
        saved_answers=prefs.saved_answers, willing_to_relocate=prefs.willing_to_relocate,
        confirmed_fields=confirmed, application_profile=prefs.application_profile,
    )


def _similar_submitted(repository: Repository, company: str, title: str, exclude_id: int | None = None) -> Application | None:
    """An application already submitted (or being submitted) for the same company and a similar title."""
    for other in repository.session.scalars(select(Application).where(Application.status.in_(SUBMITTED_STATUSES | {SUBMITTING}))):
        if other.id == exclude_id or other.job is None:
            continue
        if company_key(other.job.company) == company_key(company) and titles_similar(other.job.title, title):
            return other
    return None


def automated_submissions_last_24h(repository: Repository) -> int:
    since = _now() - timedelta(hours=24)
    count = 0
    for app in repository.session.scalars(select(Application).where(Application.submission_method == "automated")):
        submitted = app.submitted_at
        if submitted and (submitted if submitted.tzinfo else submitted.replace(tzinfo=timezone.utc)) >= since:
            count += 1
    return count


def _enqueue(repository: Repository, application: Application, action: str) -> bool:
    for payload in repository.session.scalars(
        select(PendingTask.payload_json).where(
            PendingTask.task_type == APPLY_TASK, PendingTask.status.in_(("pending", "in_progress"))
        )
    ):
        if json.loads(payload).get("application_id") == application.id:
            return False  # one task per application at a time
    _, created = repository.enqueue_task(
        f"apply:{application.id}:{action}:{uuid.uuid4().hex[:8]}", APPLY_TASK,
        {"application_id": application.id, "action": action},
    )
    return created


# --------------------------------------------------------------------------- queueing
def queue_application(job_id: int, origin: str = "manual") -> dict[str, Any]:
    with session_scope() as session:
        repository = Repository(session)
        job = session.get(Job, job_id)
        if job is None:
            raise ApplicationError(f"Unknown job id: {job_id}")
        application = session.scalars(select(Application).where(Application.job_id == job_id)).first()
        if application and application.status in SUBMITTED_STATUSES:
            raise ApplicationError(f"Already applied to this job ({application.status}).")
        if application and application.status in ACTIVE_STATUSES | {HUMAN}:
            return {"id": application.id, "status": application.status, "created": False}
        if application is None:
            duplicate = _similar_submitted(repository, job.company, job.title)
            if duplicate:
                raise ApplicationError(
                    f"You already applied to a similar role: {duplicate.job.company} – {duplicate.job.title} ({duplicate.status})."
                )
            application = Application(job_id=job_id, status=QUEUED, application_url=job.application_url)
            session.add(application)
            session.flush()
            repository._record_application_event(application, None, QUEUED, {"origin": origin})
        else:  # legacy review-queue entry, failed, or cancelled: start again
            application.application_url = application.application_url or job.application_url
            _transition(repository, application, QUEUED, origin=origin)
        application.human_action_kind = application.human_action_reason = None
        application.automation_attempts = 0
        ensure_snapshot(repository, application)
        _enqueue(repository, application, "prepare")
        return {"id": application.id, "status": application.status, "created": True}


def auto_apply_cycle() -> dict[str, Any]:
    """Periodic: queue the best new "Apply" matches (if enabled) and re-queue stalled work."""
    queued: list[int] = []
    with session_scope() as session:
        repository = Repository(session)
        try:
            prefs, _ = _load_preferences(repository)
        except ApplicationError:
            return {"queued": [], "reason": "no profile"}
        for application in session.scalars(select(Application).where(Application.status == QUEUED)):
            action = "submit" if _progress(application).get("approved_for_submit") else "prepare"
            _enqueue(repository, application, action)
        if not prefs.auto_apply or settings.auto_apply_batch_size == 0:
            return {"queued": [], "reason": "auto-apply is off"}
        applied_jobs = set(session.scalars(select(Application.job_id)))
        candidates = session.execute(
            select(JobMatch.job_id, JobMatch.match_score)
            .join(Job, Job.id == JobMatch.job_id)
            .where(
                JobMatch.recommendation == "Apply",
                JobMatch.match_score >= settings.min_match_score,
                Job.duplicate_of_job_id.is_(None),
                Job.application_url.is_not(None),
            )
            .order_by(JobMatch.match_score.desc())
        ).all()
        job_ids = [job_id for job_id, _ in candidates if job_id not in applied_jobs]
    for job_id in job_ids:
        if len(queued) >= settings.auto_apply_batch_size:
            break
        try:
            result = queue_application(job_id, origin="auto-apply")
        except ApplicationError as exc:
            logger.info("Auto-apply skipped job %s: %s", job_id, exc)
            continue
        if result["created"]:
            queued.append(result["id"])
    if queued:
        logger.info("Auto-apply queued %d application(s): %s", len(queued), queued)
    return {"queued": queued}


def recover_interrupted() -> int:
    """At startup: an application caught mid-submit is never retried automatically."""
    recovered = 0
    with session_scope() as session:
        repository = Repository(session)
        for application in session.scalars(select(Application).where(Application.status.in_((SUBMITTING, PREPARING)))):
            if application.status == SUBMITTING and _progress(application).get("step") == "submit_clicked":
                application.human_action_kind = "unverified_submission"
                application.human_action_reason = (
                    "The agent stopped right after clicking Submit. Check whether the employer received the "
                    "application, then mark it applied or tell the agent it did not go through."
                )
                _transition(repository, application, HUMAN, reason="interrupted after submit")
            else:
                _transition(repository, application, QUEUED, reason="interrupted before submit; safe to redo")
            recovered += 1
    return recovered


# --------------------------------------------------------------------------- the worker
def process_application(application_id: int, action: str = "prepare", executor: ApplicationExecutor | None = None) -> str:
    """Handler for apply_job tasks. Returns the resulting status."""
    with session_scope() as session:
        repository = Repository(session)
        application = session.get(Application, application_id)
        if application is None:
            return "missing"
        if application.status == SUBMITTING and _progress(application).get("step") == "submit_clicked":
            recover_interrupted()
            return HUMAN
        if application.status != QUEUED:
            return application.status  # cancelled, already done, waiting for the user...
        if action == "submit" and not application.approved_at:
            action = "prepare"
        prefs, _ = _load_preferences(repository)
        approved_domains = list(prefs.approved_domains)
        submit_now = action == "submit" or settings.app_mode == "controlled_automatic" or prefs.auto_submit
        if submit_now and automated_submissions_last_24h(repository) >= settings.max_applications_per_day:
            repository._record_application_event(application, QUEUED, QUEUED, {"waiting": "daily submission limit reached"})
            return QUEUED
        duplicate = _similar_submitted(repository, application.job.company, application.job.title, application.id)
        if duplicate:
            application.human_action_kind = "duplicate"
            application.human_action_reason = (
                f"You already applied to {duplicate.job.company} – {duplicate.job.title}; not submitting a second time."
            )
            _transition(repository, application, HUMAN, duplicate_of=duplicate.id)
            return HUMAN
        snapshot = ensure_snapshot(repository, application)
        context = applicant_context(repository)
        match = session.scalars(select(JobMatch).where(JobMatch.job_id == application.job_id)).first()
        job = application.job
        job_skills = json.loads(job.required_skills_json or "[]")
        matching = json.loads(match.matching_skills_json or "[]") if match else []
        family_skills = set(FAMILIES.get(match.profile_family, {}).get("core_skills", set())) if match and match.profile_family else set()
        user_answers = _progress(application).get("user_answers", {})
        url = application.application_url or snapshot.application_url
        application.automation_attempts = (application.automation_attempts or 0) + 1
        _transition(repository, application, PREPARING, action=action, attempt=application.automation_attempts)
        company, title, job_country, job_location = snapshot.company, snapshot.title, snapshot.country, snapshot.location

    def plan_for(schema: FormSchema) -> ApplicationPlan:
        return build_plan(
            schema, context, company=company, title=title, job_skills=job_skills,
            matching_skills=matching, user_answers=user_answers, family_skills=family_skills,
            job_country=job_country, job_location=job_location,
        )

    def before_submit() -> None:
        with session_scope() as session:
            application = session.get(Application, application_id)
            authorization = "user approved submission"
            if not application.approved_at:
                application.approved_at = _now()
                authorization = "controlled_automatic mode"
            _set_progress(application, step="submit_clicked", submit_clicked_at=_now().isoformat())
            _transition(Repository(session), application, SUBMITTING, authorization=authorization)

    request = ExecutionRequest(
        url=url, build_plan=plan_for, submit=submit_now,
        on_before_submit=before_submit,
        submission_check=lambda frame_url: submission_permitted(frame_url, approved_domains),
    )
    executor = executor or _executor_factory()
    try:
        result = executor.run(request)
    except TransientApplicationError as exc:
        with session_scope() as session:
            repository = Repository(session)
            application = session.get(Application, application_id)
            application.last_error = str(exc)[:2000]
            if application.automation_attempts >= MAX_AUTOMATION_ATTEMPTS:
                _transition(repository, application, FAILED, error=str(exc)[:500])
                return FAILED
            _transition(repository, application, QUEUED, error=str(exc)[:500], retry=True)
        raise  # the task queue retries with backoff
    return _record_result(application_id, result, submit_now, approved_domains)


def _record_result(application_id: int, result: ExecutionResult, submit_requested: bool, approved_domains: list[str] | None = None) -> str:
    with session_scope() as session:
        repository = Repository(session)
        application = session.get(Application, application_id)
        plan = result.plan
        if plan is None and result.outcome != "submitted":
            # e.g. no form / policy: don't keep showing answers from an earlier attempt
            application.answers_json = "[]"
            application.pending_fields_json = "[]"
        if plan is not None:
            application.answers_json = json.dumps(plan.answers_json(), ensure_ascii=False)
            application.pending_fields_json = json.dumps([p.to_dict() for p in plan.pending], ensure_ascii=False)
            if plan.resume is not None:
                _store_document(repository, application, "resume", plan.resume.filename, plan.resume.media_type, plan.resume.content)
                application.resume_filename, application.resume_sha256 = plan.resume.filename, plan.resume.sha256
            if plan.cover_letter_text:
                application.cover_letter_text = plan.cover_letter_text
                _store_document(repository, application, "cover_letter", "cover_letter.txt", "text/plain", plan.cover_letter_text.encode("utf-8"))
        if result.schema is not None:
            _set_progress(application, form=result.schema)
        details = {"steps": result.steps, "outcome": result.outcome}

        if result.outcome == "submitted":
            application.submission_method = "automated"
            application.submitted_at = application.date_applied = _now()
            application.confirmation_reference = result.confirmation_reference
            application.confirmation_text = result.confirmation_text
            application.confirmation_url = result.final_url
            application.human_action_kind = application.human_action_reason = None
            if result.screenshot:
                _store_document(repository, application, "confirmation_screenshot", "confirmation.png", "image/png", result.screenshot)
            _set_progress(application, step="verified")
            _transition(repository, application, APPLIED, verified=True, reference=result.confirmation_reference, **details)
            return APPLIED
        if result.outcome == "ready":
            permission = submission_permitted(application.application_url or "", approved_domains)
            if not permission.allowed:
                application.human_action_kind, application.human_action_reason = "automation_not_permitted", permission.reason
                _transition(repository, application, HUMAN, **details)
                return HUMAN
            application.human_action_kind = application.human_action_reason = None
            _transition(repository, application, READY, **details)
            return READY
        # human / unverified
        application.human_action_kind = result.kind
        application.human_action_reason = result.reason
        if result.screenshot:
            _store_document(repository, application, "confirmation_screenshot", "after_submit.png", "image/png", result.screenshot)
        _transition(repository, application, HUMAN, kind=result.kind, **details)
        return HUMAN


# --------------------------------------------------------------------------- user actions
def _get(repository: Repository, application_id: int) -> Application:
    application = repository.session.get(Application, application_id)
    if application is None:
        raise ApplicationError(f"Unknown application id: {application_id}")
    return application


def provide_answers(application_id: int, answers: dict[str, str], remember: list[str] | None = None) -> dict[str, Any]:
    remember = set(remember or [])
    with session_scope() as session:
        repository = Repository(session)
        application = _get(repository, application_id)
        if application.status not in (HUMAN, READY, FAILED):
            raise ApplicationError(f"Answers can't be changed while the application is {application.status}.")
        if application.human_action_kind == "unverified_submission":
            raise ApplicationError("First confirm whether the earlier submission went through.")
        pending = {p["key"]: p for p in json.loads(application.pending_fields_json or "[]")}
        progress = _progress(application)
        stored = progress.get("user_answers", {})
        stored.update({k: v for k, v in answers.items() if str(v).strip()})
        _set_progress(application, user_answers=stored)
        country = application.snapshot.country if application.snapshot else None
        to_save = [
            make_entry(pending[key]["label"], answers[key], pending[key]["role"], country)
            for key in remember
            if key in pending and key in answers and str(answers[key]).strip()
        ]
        if to_save:
            prefs, profile = _load_preferences(repository)
            for entry in to_save:
                prefs.saved_answers = upsert(prefs.saved_answers, entry)
            profile.profile_json = json.dumps(prefs.to_dict())
        application.human_action_kind = application.human_action_reason = None
        application.automation_attempts = 0
        _transition(repository, application, QUEUED, answered=sorted(answers), remembered=[e["question"] for e in to_save])
        _enqueue(repository, application, "prepare")
        return {"id": application.id, "status": application.status, "remembered": len(to_save)}


def approve_submission(application_id: int) -> dict[str, Any]:
    with session_scope() as session:
        repository = Repository(session)
        application = _get(repository, application_id)
        if application.status != READY:
            raise ApplicationError("Only applications that are Ready to Submit can be approved.")
        application.approved_at = _now()
        _set_progress(application, approved_for_submit=True)
        application.automation_attempts = 0
        _transition(repository, application, QUEUED, authorization="user approved submission")
        _enqueue(repository, application, "submit")
        return {"id": application.id, "status": application.status}


def mark_submitted_manually(application_id: int, reference: str | None = None, note: str | None = None) -> dict[str, Any]:
    """The user applied on the employer's site (e.g. after a CAPTCHA) and confirms it."""
    with session_scope() as session:
        repository = Repository(session)
        application = _get(repository, application_id)
        if application.status in SUBMITTED_STATUSES:
            raise ApplicationError(f"Already recorded as {application.status}.")
        if application.status in (PREPARING, SUBMITTING):
            raise ApplicationError("The agent is working on this application right now; try again in a minute.")
        ensure_snapshot(repository, application)
        application.approved_at = application.approved_at or _now()
        application.submission_method = "manual"
        application.submitted_at = application.date_applied = _now()
        application.confirmation_reference = (reference or "").strip() or None
        application.human_action_kind = application.human_action_reason = None
        if note:
            application.notes = note
        _set_progress(application, step="verified")
        _transition(repository, application, APPLIED, verified="confirmed by user", reference=application.confirmation_reference)
        return {"id": application.id, "status": application.status}


def submission_did_not_go_through(application_id: int) -> dict[str, Any]:
    """After an unverified submit the user checked: nothing was received. Allow a new attempt."""
    with session_scope() as session:
        repository = Repository(session)
        application = _get(repository, application_id)
        if application.human_action_kind != "unverified_submission":
            raise ApplicationError("Only for applications whose submission could not be verified.")
        _set_progress(application, step="user_confirmed_not_received")
        application.human_action_kind = application.human_action_reason = None
        application.automation_attempts = 0
        _transition(repository, application, QUEUED, user_confirmed="not received")
        _enqueue(repository, application, "submit" if application.approved_at else "prepare")
        return {"id": application.id, "status": application.status}


def retry_application(application_id: int) -> dict[str, Any]:
    with session_scope() as session:
        repository = Repository(session)
        application = _get(repository, application_id)
        if application.status not in (FAILED, HUMAN, CANCELLED):
            raise ApplicationError(f"Nothing to retry while the application is {application.status}.")
        if application.human_action_kind == "unverified_submission":
            raise ApplicationError("First confirm whether the earlier submission went through.")
        application.human_action_kind = application.human_action_reason = None
        application.automation_attempts = 0
        _transition(repository, application, QUEUED, retry="requested by user")
        _enqueue(repository, application, "prepare")
        return {"id": application.id, "status": application.status}


ANSWER_KINDS = ("missing_information", "legal", "custom_question", "eeo", "captcha", "assessment")


def requeue_for_new_answers() -> list[int]:
    """New profile answers: prepare again the applications that were waiting for answers
    (and the CAPTCHA ones, so the answers prepared for the user are up to date)."""
    with session_scope() as session:
        repository = Repository(session)
        waiting = session.scalars(select(Application).where(
            Application.status == HUMAN, Application.human_action_kind.in_(ANSWER_KINDS)
        )).all()
        for application in waiting:
            application.human_action_kind = application.human_action_reason = None
            application.automation_attempts = 0
            _transition(repository, application, QUEUED, retry="application profile updated")
            _enqueue(repository, application, "prepare")
        return [a.id for a in waiting]


def cancel_application(application_id: int) -> dict[str, Any]:
    with session_scope() as session:
        repository = Repository(session)
        application = _get(repository, application_id)
        if application.status in SUBMITTED_STATUSES | {SUBMITTING, PREPARING}:
            raise ApplicationError(f"Can't cancel an application that is {application.status}.")
        _transition(repository, application, CANCELLED, by="user")
        return {"id": application.id, "status": application.status}


def record_outcome(application_id: int, outcome: str, note: str | None = None) -> dict[str, Any]:
    if outcome not in (INTERVIEW, REJECTED):
        raise ApplicationError("Outcome must be Interview or Rejected.")
    with session_scope() as session:
        repository = Repository(session)
        application = _get(repository, application_id)
        if application.status not in SUBMITTED_STATUSES:
            raise ApplicationError("Record interviews and rejections only for submitted applications.")
        if outcome == INTERVIEW:
            application.interview_status = note or "Invited"
        if note:
            application.notes = note
        _transition(repository, application, outcome, note=note)
        return {"id": application.id, "status": application.status}
