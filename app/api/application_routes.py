"""My Applications: history, human-action workflow, documents and interview preparation data."""

from __future__ import annotations

import json
import re
from typing import Any

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.core.config import settings
from app.database.database import session_scope
from app.database.models import Application, ApplicationDocument, JobMatch, JobSnapshot
from app.database.repository import Repository
from app.services.applications import pipeline
from app.services.applications.memory import COMMON_QUESTIONS, COUNTRY_SCOPED_ROLES, make_entry, upsert
from app.services.applications.pipeline import ApplicationError
from app.services.profile import CandidatePreferences, ResumeParseError, resume_to_text

router = APIRouter(prefix="/api", tags=["applications"])

GROUPS = {
    "submitted": set(pipeline.SUBMITTED_STATUSES),
    "human": {pipeline.HUMAN},
    "ready": {pipeline.READY},
    "in_progress": {pipeline.QUEUED, pipeline.PREPARING, pipeline.SUBMITTING},
    "failed": {pipeline.FAILED},
    "interview": {pipeline.INTERVIEW},
    "rejected": {pipeline.REJECTED},
    "cancelled": {pipeline.CANCELLED},
}


class AnswersRequest(BaseModel):
    answers: dict[str, str]
    remember: list[str] = Field(default_factory=list)


class ManualSubmission(BaseModel):
    reference: str | None = Field(default=None, max_length=300)
    note: str | None = Field(default=None, max_length=2000)


class OutcomeRequest(BaseModel):
    outcome: str
    note: str | None = Field(default=None, max_length=2000)


class ContactUpdate(BaseModel):
    first_name: str = Field(min_length=1, max_length=100)
    last_name: str = Field(min_length=1, max_length=100)
    preferred_name: str | None = Field(default=None, max_length=100)
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$", max_length=200)
    phone: str = Field(min_length=6, max_length=40)
    linkedin: str | None = Field(default=None, max_length=300)
    github: str | None = Field(default=None, max_length=300)
    website: str | None = Field(default=None, max_length=300)
    city: str | None = Field(default=None, max_length=100)
    verified: bool = False


HOST_RE = r"^\.?[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$"


class AutomationUpdate(BaseModel):
    auto_apply: bool | None = None
    auto_submit: bool | None = None
    approved_domains: list[str] | None = Field(default=None, max_length=50)


def _run(action, *args, **kwargs) -> dict[str, Any]:
    try:
        return action(*args, **kwargs)
    except ApplicationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _summary(application: Application, snapshot: JobSnapshot | None, score: int | None) -> dict[str, Any]:
    job = application.job
    source = snapshot or job
    return {
        "id": application.id,
        "job_id": application.job_id,
        "status": application.status,
        "company": source.company if source else None,
        "title": source.title if source else None,
        "location": source.location if source else None,
        "country": source.country if source else None,
        "score": score,
        "application_url": application.application_url or (job.application_url if job else None),
        "submission_method": application.submission_method,
        "submitted_at": application.submitted_at.isoformat() if application.submitted_at else None,
        "human_action_kind": application.human_action_kind,
        "human_action_reason": application.human_action_reason,
        "confirmation_reference": application.confirmation_reference,
        "updated_at": application.updated_at.isoformat() if application.updated_at else None,
    }


@router.get("/my-applications")
def list_my_applications(
    group: str | None = None,
    status: str | None = None,
    company: str | None = None,
    country: str | None = None,
    title: str | None = None,
) -> list[dict[str, Any]]:
    if group and group not in GROUPS:
        raise HTTPException(status_code=422, detail=f"group must be one of {sorted(GROUPS)}")
    with session_scope() as session:
        snapshots = {s.application_id: s for s in session.scalars(select(JobSnapshot))}
        scores = dict(session.execute(select(JobMatch.job_id, JobMatch.match_score)).all())
        items = []
        for application in session.scalars(select(Application).order_by(Application.updated_at.desc())):
            item = _summary(application, snapshots.get(application.id), scores.get(application.job_id))
            if group and item["status"] not in GROUPS[group]:
                continue
            if status and item["status"] != status:
                continue
            if company and company.lower() not in (item["company"] or "").lower():
                continue
            if country and (item["country"] or "") != country:
                continue
            if title and title.lower() not in (item["title"] or "").lower():
                continue
            items.append(item)
        return items


@router.get("/my-applications/summary")
def applications_summary() -> dict[str, Any]:
    with session_scope() as session:
        repository = Repository(session)
        counts: dict[str, int] = {}
        for status in session.scalars(select(Application.status)):
            counts[status] = counts.get(status, 0) + 1
        prefs = None
        profile = repository.get_profile()
        if profile and profile.profile_json:
            prefs = CandidatePreferences.from_dict(json.loads(profile.profile_json))
        auto_submit = bool(prefs and prefs.auto_submit) or settings.app_mode == "controlled_automatic"
        return {
            "counts": counts,
            "mode": "automatic_submission" if auto_submit else "approval_required",
            "auto_apply": bool(prefs and prefs.auto_apply),
            "auto_submit": auto_submit,
            "contact_verified": bool(prefs and prefs.contact_verified),
            "approved_domains": list(prefs.approved_domains) if prefs else [],
            "allowed_domains": sorted(set(settings.allowed_domain_list) | set(prefs.approved_domains if prefs else [])),
            "max_per_day": settings.max_applications_per_day,
            "automated_last_24h": pipeline.automated_submissions_last_24h(repository),
        }


@router.get("/my-applications/{application_id}")
def application_detail(application_id: int) -> dict[str, Any]:
    with session_scope() as session:
        application = session.get(Application, application_id)
        if application is None:
            raise HTTPException(status_code=404, detail="Application not found")
        snapshot = session.scalars(select(JobSnapshot).where(JobSnapshot.application_id == application_id)).first()
        score = session.scalars(select(JobMatch.match_score).where(JobMatch.job_id == application.job_id)).first()
        documents = session.scalars(
            select(ApplicationDocument).where(ApplicationDocument.application_id == application_id).order_by(ApplicationDocument.id)
        ).all()
        events = Repository(session).application_history(application_id)
        progress = json.loads(application.progress_json or "{}")
        return {
            **_summary(application, snapshot, score),
            "snapshot": {
                "company": snapshot.company, "title": snapshot.title, "location": snapshot.location,
                "country": snapshot.country, "application_url": snapshot.application_url, "source": snapshot.source,
                "salary": snapshot.salary, "description": snapshot.description,
                "content_sha256": snapshot.content_sha256, "captured_at": snapshot.captured_at.isoformat(),
            } if snapshot else None,
            "answers": json.loads(application.answers_json or "[]"),
            "pending_questions": json.loads(application.pending_fields_json or "[]"),
            "user_answers": progress.get("user_answers", {}),
            "cover_letter": application.cover_letter_text,
            "resume": {"filename": application.resume_filename, "sha256": application.resume_sha256},
            "documents": [
                {
                    "id": d.id, "kind": d.kind, "filename": d.filename, "media_type": d.media_type,
                    "sha256": d.sha256, "size": len(d.content), "created_at": d.created_at.isoformat(),
                    "submitted": d.kind == "resume" and d.sha256 == application.resume_sha256,
                }
                for d in documents
            ],
            "confirmation": {
                "reference": application.confirmation_reference,
                "text": application.confirmation_text,
                "url": application.confirmation_url,
            },
            "approved_at": application.approved_at.isoformat() if application.approved_at else None,
            "automation_attempts": application.automation_attempts,
            "last_error": application.last_error,
            "notes": application.notes,
            "events": [
                {
                    "from": e.previous_status, "to": e.status,
                    "details": json.loads(e.details_json or "{}"), "at": e.created_at.isoformat(),
                }
                for e in events
            ],
        }


@router.get("/my-applications/{application_id}/documents/{document_id}")
def download_document(application_id: int, document_id: int) -> Response:
    with session_scope() as session:
        document = session.get(ApplicationDocument, document_id)
        if document is None or document.application_id != application_id:
            raise HTTPException(status_code=404, detail="Document not found")
        return Response(
            content=document.content, media_type=document.media_type,
            headers={"Content-Disposition": f'attachment; filename="{document.filename}"', "X-Content-SHA256": document.sha256},
        )


@router.get("/my-applications/{application_id}/interview-pack")
def interview_pack(application_id: int) -> dict[str, Any]:
    """Everything needed to prepare for this interview, exactly as submitted."""
    detail = application_detail(application_id)
    if detail["status"] not in pipeline.SUBMITTED_STATUSES:
        raise HTTPException(status_code=409, detail="Interview preparation is available for submitted applications.")
    resume_text = None
    with session_scope() as session:
        document = session.scalars(
            select(ApplicationDocument).where(
                ApplicationDocument.application_id == application_id,
                ApplicationDocument.kind == "resume",
                ApplicationDocument.sha256 == detail["resume"]["sha256"],
            )
        ).first()
        if document is not None:
            try:
                resume_text = resume_to_text(document.filename, document.content)
            except ResumeParseError:
                resume_text = None
    snapshot = detail["snapshot"] or {}
    answers = "\n".join(f"- **{a['label']}**: {a['value']}" for a in detail["answers"] if a.get("value"))
    markdown = "\n\n".join(part for part in (
        f"# {snapshot.get('title')} at {snapshot.get('company')}",
        f"Applied {detail['submitted_at']} ({detail['submission_method']}); status {detail['status']}.",
        "## Job description (snapshot taken when applying)\n\n" + (snapshot.get("description") or "(not available)"),
        "## Resume submitted\n\n" + (resume_text or f"(file: {detail['resume']['filename']})"),
        ("## Cover letter\n\n" + detail["cover_letter"]) if detail["cover_letter"] else "",
        ("## Application answers\n\n" + answers) if answers else "",
    ) if part)
    return {
        "application_id": application_id,
        "job_description": snapshot.get("description"),
        "resume_text": resume_text,
        "cover_letter": detail["cover_letter"],
        "answers": detail["answers"],
        "markdown": markdown,
    }


@router.post("/jobs/{job_id}/apply")
def apply_to_job(job_id: int) -> dict[str, Any]:
    return _run(pipeline.queue_application, job_id, "manual")


@router.post("/my-applications/{application_id}/answers")
def answer_questions(application_id: int, request: AnswersRequest) -> dict[str, Any]:
    return _run(pipeline.provide_answers, application_id, request.answers, request.remember)


@router.post("/my-applications/{application_id}/approve")
def approve(application_id: int) -> dict[str, Any]:
    return _run(pipeline.approve_submission, application_id)


@router.post("/my-applications/{application_id}/manual-submitted")
def manual_submitted(application_id: int, request: ManualSubmission) -> dict[str, Any]:
    return _run(pipeline.mark_submitted_manually, application_id, request.reference, request.note)


@router.post("/my-applications/{application_id}/not-received")
def not_received(application_id: int) -> dict[str, Any]:
    return _run(pipeline.submission_did_not_go_through, application_id)


@router.post("/my-applications/{application_id}/retry")
def retry(application_id: int) -> dict[str, Any]:
    return _run(pipeline.retry_application, application_id)


@router.post("/my-applications/{application_id}/cancel")
def cancel(application_id: int) -> dict[str, Any]:
    return _run(pipeline.cancel_application, application_id)


@router.post("/my-applications/{application_id}/outcome")
def outcome(application_id: int, request: OutcomeRequest) -> dict[str, Any]:
    return _run(pipeline.record_outcome, application_id, request.outcome, request.note)


# ----------------------------------------------------------------- profile for applications
def _update_preferences(mutate) -> dict[str, Any]:
    with session_scope() as session:
        profile = Repository(session).get_profile()
        if profile is None or not profile.profile_json:
            raise HTTPException(status_code=409, detail="Upload a resume first")
        prefs = CandidatePreferences.from_dict(json.loads(profile.profile_json))
        mutate(prefs)
        profile.profile_json = json.dumps(prefs.to_dict())
        return prefs.to_dict()


@router.put("/profile/contact")
def update_contact(update: ContactUpdate) -> dict[str, Any]:
    data = update.model_dump()
    verified = data.pop("verified")
    contact = {k: str(v).strip() for k, v in data.items() if v not in (None, "")}

    def mutate(prefs: CandidatePreferences) -> None:
        prefs.contact = contact
        prefs.contact_verified = verified

    prefs = _update_preferences(mutate)
    return {"contact": prefs["contact"], "contact_verified": prefs["contact_verified"]}


@router.put("/profile/automation")
def update_automation(update: AutomationUpdate) -> dict[str, Any]:
    domains = None
    if update.approved_domains is not None:
        domains = list(dict.fromkeys(d.strip().lower() for d in update.approved_domains if d.strip()))
        bad = [d for d in domains if not re.match(HOST_RE, d)]
        if bad:
            raise HTTPException(status_code=422, detail=f"Not a site host name (e.g. jobs.example.com or .example.com): {bad}")

    def mutate(prefs: CandidatePreferences) -> None:
        if update.auto_apply is not None:
            prefs.auto_apply = update.auto_apply
        if update.auto_submit is not None:
            prefs.auto_submit = update.auto_submit
        if domains is not None:
            prefs.approved_domains = domains

    prefs = _update_preferences(mutate)
    return {key: prefs[key] for key in ("auto_apply", "auto_submit", "approved_domains")}


EMAIL_RE = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


def contact_from_application_profile(data: dict[str, Any]) -> dict[str, str]:
    """Contact details stated in the application profile (first/last name: explicit, or split from full_name)."""
    person = data.get("profile") or {}
    contact: dict[str, str] = {}
    first, last = person.get("first_name"), person.get("last_name")
    if not (first and last) and person.get("full_name"):
        parts = str(person["full_name"]).split()
        first, last = first or parts[0], last or " ".join(parts[1:])
    for name, value in (("first_name", first), ("last_name", last), ("email", person.get("email")),
                        ("phone", person.get("phone")), ("linkedin", person.get("linkedin_profile") or person.get("linkedin")),
                        ("github", person.get("github")), ("website", person.get("website")), ("city", person.get("city"))):
        if value and str(value).strip():
            contact[name] = str(value).strip()
    return contact


@router.get("/profile/application-profile")
def get_application_profile() -> dict[str, Any]:
    with session_scope() as session:
        profile = Repository(session).get_profile()
        prefs = CandidatePreferences.from_dict(json.loads(profile.profile_json)) if profile and profile.profile_json else None
        return {"application_profile": prefs.application_profile if prefs else {}}


@router.put("/profile/application-profile")
def put_application_profile(data: dict[str, Any]) -> dict[str, Any]:
    """Store the user's job_application_profile.json; it also confirms the contact details it states."""
    person = data.get("profile")
    if not isinstance(person, dict) or not person.get("full_name") or not person.get("email"):
        raise HTTPException(status_code=422, detail="Expected a JSON object with profile.full_name and profile.email")
    if not re.match(EMAIL_RE, str(person["email"]).strip()):
        raise HTTPException(status_code=422, detail="profile.email is not an email address")
    if len(json.dumps(data)) > 100_000:
        raise HTTPException(status_code=413, detail="Application profile is too large")
    contact = contact_from_application_profile(data)

    def mutate(prefs: CandidatePreferences) -> None:
        prefs.application_profile = data
        prefs.contact = {**prefs.contact, **contact}
        prefs.contact_verified = True  # the user stated these details themselves

    prefs = _update_preferences(mutate)
    with session_scope() as session:
        Repository(session).add_audit("application_profile_saved", "candidate_profile", None, {"sections": sorted(data)})
    requeued = pipeline.requeue_for_new_answers()
    return {"sections": sorted(data), "contact_verified": prefs["contact_verified"],
            "contact_fields": sorted(contact), "requeued_applications": requeued}


@router.delete("/profile/application-profile")
def delete_application_profile() -> dict[str, Any]:
    def mutate(prefs: CandidatePreferences) -> None:
        prefs.application_profile = {}

    _update_preferences(mutate)
    return {"application_profile": {}}


class SavedAnswer(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    answer: str = Field(min_length=1, max_length=5000)
    role: str | None = None
    country: str | None = None
    legal: bool = False


@router.get("/profile/answers")
def saved_answers() -> dict[str, Any]:
    with session_scope() as session:
        profile = Repository(session).get_profile()
        entries = [] if profile is None or not profile.profile_json else CandidatePreferences.from_dict(json.loads(profile.profile_json)).saved_answers
        return {"answers": entries, "common_questions": COMMON_QUESTIONS, "country_scoped_roles": sorted(COUNTRY_SCOPED_ROLES)}


@router.put("/profile/answers")
def save_answer(item: SavedAnswer) -> dict[str, Any]:
    if item.role in COUNTRY_SCOPED_ROLES and not item.country:
        raise HTTPException(status_code=422, detail="Choose the country this answer applies to.")
    entry = make_entry(item.question, item.answer, item.role, item.country, item.legal)

    def mutate(prefs: CandidatePreferences) -> None:
        prefs.saved_answers = upsert(prefs.saved_answers, entry)

    return {"saved_answers": _update_preferences(mutate)["saved_answers"]}


@router.delete("/profile/answers")
def delete_saved_answer(key: str, country: str | None = None) -> dict[str, Any]:
    def mutate(prefs: CandidatePreferences) -> None:
        prefs.saved_answers = [
            a for a in prefs.saved_answers
            if not (a.get("key") == key and (a.get("country") or None) == (country or None))
        ]

    return {"saved_answers": _update_preferences(mutate)["saved_answers"]}
