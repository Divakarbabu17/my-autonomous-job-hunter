"""Phase 3 endpoints: candidate profile, discovery control, matches and review queue."""

import base64
import binascii
import json
import re
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.core.config import settings
from app.database.database import session_scope
from app.database.models import Application, Job, JobMatch
from app.database.repository import DuplicateApplicationError, Repository
from app.services.discovery import NoProfileError, enqueue_discovery_cycle, load_boards, rescore_all
from app.services.normalization import REGIONS, SELECTABLE_COUNTRIES
from app.services.profile import (
    FAMILIES,
    SUPPORTED_RESUME_TYPES,
    CandidatePreferences,
    ResumeParseError,
    extract_resume,
    resume_to_text,
    suggested_titles,
    supported_families,
)

router = APIRouter(prefix="/api")

MAX_RESUME_BYTES = 5 * 1024 * 1024


class ResumeUpload(BaseModel):
    filename: str = Field(min_length=1, max_length=200)
    content_base64: str = Field(min_length=1)
    replace_existing: bool = False


class PreferencesUpdate(BaseModel):
    countries: list[str] = Field(min_length=1)
    target_titles: list[str] = Field(default_factory=list)
    families: list[str] = Field(default_factory=list)
    current_country: str | None = None
    needs_sponsorship: bool = True
    willing_to_relocate: bool = True
    years_experience: int | None = Field(default=None, ge=0, le=60)


def _profile_payload(repository: Repository) -> dict[str, Any] | None:
    profile = repository.get_profile()
    if profile is None or not profile.profile_json:
        return None
    return {
        "name": profile.name,
        "skills": json.loads(profile.skills_json or "[]"),
        "preferences": json.loads(profile.profile_json),
        "updated_at": profile.updated_at.isoformat() if profile.updated_at else None,
    }


def _rescore() -> int:
    try:
        return rescore_all()
    except NoProfileError:
        return 0


@router.get("/options")
def options() -> dict[str, Any]:
    return {
        "countries": SELECTABLE_COUNTRIES,
        "regions": sorted(REGIONS),
        "families": {key: spec["name"] for key, spec in FAMILIES.items()},
        "family_titles": {key: spec["titles"] for key, spec in FAMILIES.items()},
        "resume_types": list(SUPPORTED_RESUME_TYPES),
        "boards": load_boards(),
        "min_match_score": settings.min_match_score,
    }


@router.get("/profile")
def get_profile() -> dict[str, Any]:
    with session_scope() as session:
        return {"profile": _profile_payload(Repository(session))}


@router.post("/profile/resume")
def upload_resume(upload: ResumeUpload) -> dict[str, Any]:
    try:
        data = base64.b64decode(upload.content_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid base64 content: {exc}") from exc
    if len(data) > MAX_RESUME_BYTES:
        raise HTTPException(status_code=413, detail="Resume is larger than 5 MB")
    try:
        text = resume_to_text(upload.filename, data)
    except ResumeParseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    extracted = extract_resume(upload.filename, text)
    if len(extracted.skills) < 3:
        raise HTTPException(
            status_code=422,
            detail="Fewer than 3 recognisable technical skills found; is this the right file?",
        )

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", upload.filename)[-120:]
    upload_dir = settings.data_dir / "resumes" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored = upload_dir / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{safe_name}"
    stored.write_bytes(data)

    with session_scope() as session:
        repository = Repository(session)
        existing = _profile_payload(repository)
        if existing and not upload.replace_existing:
            prefs = CandidatePreferences.from_dict(existing["preferences"])
            skills = list(dict.fromkeys([*existing["skills"], *extracted.skills]))
            prefs.resumes = [*prefs.resumes, {"filename": upload.filename, "path": str(stored), "skills": extracted.skills}]
            prefs.years_experience = max(filter(None, [prefs.years_experience, extracted.years_experience]), default=None)
            new_families = [f for f in supported_families(skills) if f not in prefs.families]
            prefs.families = [*prefs.families, *new_families]
            prefs.target_titles = list(dict.fromkeys([*prefs.target_titles, *suggested_titles(new_families)]))
            if not prefs.contact:
                prefs.contact, prefs.contact_verified = extracted.contact, False
        else:
            skills = extracted.skills
            families = supported_families(skills)
            prefs = CandidatePreferences(
                countries=settings.country_list,
                target_titles=suggested_titles(families),
                families=families,
                current_country=extracted.current_country,
                needs_sponsorship=True,
                willing_to_relocate=extracted.open_to_relocation is not False,
                years_experience=extracted.years_experience,
                headline=extracted.headline,
                resumes=[{"filename": upload.filename, "path": str(stored), "skills": extracted.skills}],
                contact=extracted.contact,
            )
            if existing:  # replacing the resume keeps what the user already confirmed
                previous = CandidatePreferences.from_dict(existing["preferences"])
                if previous.contact_verified:
                    prefs.contact, prefs.contact_verified = previous.contact, True
                for name in ("saved_answers", "auto_apply", "auto_submit", "approved_domains", "application_profile",
                             "target_context"):
                    setattr(prefs, name, getattr(previous, name))
        repository.save_candidate_profile(extracted.name, skills, prefs.to_dict(), str(stored))
        repository.add_audit("resume_uploaded", "candidate_profile", None, {"filename": upload.filename, "skills": len(extracted.skills)})
    rescored = _rescore()
    with session_scope() as session:
        return {"extracted": extracted.to_dict(), "profile": _profile_payload(Repository(session)), "rescored_jobs": rescored}


@router.put("/profile")
def update_preferences(update: PreferencesUpdate) -> dict[str, Any]:
    unknown = [c for c in update.countries if c not in SELECTABLE_COUNTRIES and c not in REGIONS]
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown countries: {unknown}")
    bad_families = [f for f in update.families if f not in FAMILIES]
    if bad_families:
        raise HTTPException(status_code=422, detail=f"Unknown profile families: {bad_families}")
    with session_scope() as session:
        repository = Repository(session)
        existing = _profile_payload(repository)
        if existing is None:
            raise HTTPException(status_code=409, detail="Upload a resume first")
        prefs = CandidatePreferences.from_dict(existing["preferences"])
        for key, value in update.model_dump().items():
            setattr(prefs, key, value)
        repository.save_candidate_profile(None, existing["skills"], prefs.to_dict())
    rescored = _rescore()
    with session_scope() as session:
        return {"profile": _profile_payload(Repository(session)), "rescored_jobs": rescored}


class TargetContextUpdate(BaseModel):
    text: str = Field(default="", max_length=4000)


class PrimaryResumeUpdate(BaseModel):
    filename: str = Field(min_length=1, max_length=300)


def _mutate_preferences(mutate) -> CandidatePreferences:
    with session_scope() as session:
        repository = Repository(session)
        existing = _profile_payload(repository)
        if existing is None:
            raise HTTPException(status_code=409, detail="Upload a resume first")
        prefs = CandidatePreferences.from_dict(existing["preferences"])
        mutate(prefs)
        repository.save_candidate_profile(None, existing["skills"], prefs.to_dict())
        return prefs


@router.put("/profile/target-context")
def update_target_context(update: TargetContextUpdate) -> dict[str, Any]:
    """What you're looking for (role, domain, level, architecture focus); every job is re-scored."""
    from app.services.context_matching import parse_context

    def mutate(prefs: CandidatePreferences) -> None:
        prefs.target_context = update.text.strip()

    prefs = _mutate_preferences(mutate)
    parsed = parse_context(prefs.target_context)
    rescored = _rescore()
    understood = None
    if parsed:
        understood = {"level": parsed.level, "domains": parsed.domains, "focus": parsed.focus, "avoid": parsed.avoid_domains}
    return {"target_context": prefs.target_context, "understood": understood, "rescored_jobs": rescored}


@router.put("/profile/primary-resume")
def update_primary_resume(update: PrimaryResumeUpdate) -> dict[str, Any]:
    def mutate(prefs: CandidatePreferences) -> None:
        if update.filename not in {r.get("filename") for r in prefs.resumes}:
            raise HTTPException(status_code=404, detail="No uploaded resume with that name")
        prefs.primary_resume = update.filename

    return {"primary_resume": _mutate_preferences(mutate).primary_resume}


@router.post("/discovery/run")
def run_discovery_now() -> dict[str, Any]:
    from app.core.lifecycle import AgentLifecycleState, lifecycle

    result = enqueue_discovery_cycle("manual")
    result["agent_running"] = lifecycle.state is AgentLifecycleState.RUNNING
    if result["enqueued"] and not result["agent_running"]:
        result["note"] = "Queued. Press Start Agent to process it."
    return result


@router.get("/discovery/history")
def discovery_history(limit: int = 200) -> dict[str, Any]:
    with session_scope() as session:
        repository = Repository(session)
        last = repository.last_successful_discovery()
        return {
            "last_successful_discovery": last.isoformat() if last else None,
            "tasks": repository.task_counts(),
            "history": [
                {
                    "run_id": h.run_id, "board": h.board, "status": h.status,
                    "jobs_seen": h.jobs_seen, "jobs_in_scope": h.jobs_in_scope, "jobs_new": h.jobs_new,
                    "jobs_updated": h.jobs_updated, "jobs_unchanged": h.jobs_unchanged,
                    "jobs_duplicate": h.jobs_duplicate, "jobs_relevant": h.jobs_relevant, "error": h.error,
                    "started_at": h.started_at.isoformat() if h.started_at else None,
                    "finished_at": h.finished_at.isoformat() if h.finished_at else None,
                }
                for h in repository.list_discovery_history(limit)
            ],
        }


def _job_row(job: Job, match: JobMatch | None, application: Application | None) -> dict[str, Any]:
    return {
        "id": job.id, "title": job.title, "company": job.company, "location": job.location,
        "country": job.country, "work_mode": job.work_mode, "salary": job.salary,
        "application_url": job.application_url, "source": job.source, "board": job.board,
        "posted_at": job.posted_at.isoformat() if job.posted_at else None,
        "date_discovered": job.date_discovered.isoformat() if job.date_discovered else None,
        "experience_years_min": job.experience_years_min,
        "experience_requirements": job.experience_requirements,
        "required_skills": json.loads(job.required_skills_json or "[]"),
        "visa_sponsorship_status": job.visa_sponsorship_status,
        "visa_sponsorship_evidence": job.visa_sponsorship_evidence,
        "visa_sponsorship_source_url": job.visa_sponsorship_source_url,
        "match": None if match is None else {
            "score": match.match_score, "recommendation": match.recommendation,
            "profile_family": match.profile_family,
            "matching_skills": json.loads(match.matching_skills_json or "[]"),
            "missing_skills": json.loads(match.missing_skills_json or "[]"),
            "concerns": json.loads(match.concerns_json or "[]"),
            "seniority_fit": match.seniority_fit, "experience_fit": match.experience_fit,
            "location_fit": match.location_fit, "sponsorship_status": match.sponsorship_status,
            "breakdown": json.loads(match.score_breakdown_json or "{}"),
            "explanation": match.explanation, "ai_explanation": match.ai_explanation,
            "ai_status": match.ai_status,
        },
        "application": None if application is None else {"id": application.id, "status": application.status},
    }


@router.get("/matches")
def list_matches(
    min_score: int = 0,
    country: str | None = None,
    title: str | None = None,
    recommendation: str | None = None,
    sponsorship: str | None = None,
    limit: int = 5000,  # the dashboard counts and filters the full list
) -> list[dict[str, Any]]:
    with session_scope() as session:
        statement = (
            select(Job, JobMatch, Application)
            .join(JobMatch, JobMatch.job_id == Job.id)
            .outerjoin(Application, Application.job_id == Job.id)
            .where(Job.duplicate_of_job_id.is_(None), JobMatch.match_score >= min_score)
            .order_by(JobMatch.match_score.desc(), Job.id.desc())
            .limit(limit)
        )
        if country:
            statement = statement.where(Job.country == country)
        if title:
            statement = statement.where(Job.title.ilike(f"%{title}%"))
        if recommendation:
            statement = statement.where(JobMatch.recommendation == recommendation)
        if sponsorship:
            statement = statement.where(Job.visa_sponsorship_status == sponsorship)
        return [_job_row(job, match, application) for job, match, application in session.execute(statement)]


@router.get("/jobs/{job_id}")
def job_detail(job_id: int) -> dict[str, Any]:
    with session_scope() as session:
        repository = Repository(session)
        job = repository.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job")
        application = session.scalars(select(Application).where(Application.job_id == job_id)).first()
        row = _job_row(job, repository.get_match(job_id), application)
        row["description"] = job.description
        return row


@router.post("/jobs/{job_id}/prepare")
def prepare_for_review(job_id: int) -> dict[str, Any]:
    """Queue a job for your approval (status Ready for Review). Nothing is submitted."""
    try:
        with session_scope() as session:
            repository = Repository(session)
            application, created = repository.create_application(job_id)
            if application.status == "Discovered":
                repository.update_application_status(application.id, "Ready for Review", {"source": "dashboard"})
            return {"id": application.id, "status": application.status, "created": created}
    except DuplicateApplicationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/applications")
def list_applications(limit: int = 200) -> list[dict[str, Any]]:
    with session_scope() as session:
        result = []
        for application in Repository(session).list_applications(limit):
            job = application.job
            match = job.matches[0] if job and job.matches else None
            result.append({
                "id": application.id, "status": application.status, "job_id": application.job_id,
                "title": job.title if job else None, "company": job.company if job else None,
                "country": job.country if job else None,
                "application_url": job.application_url if job else None,
                "score": match.match_score if match else None,
                "approved_at": application.approved_at.isoformat() if application.approved_at else None,
                "updated_at": application.updated_at.isoformat() if application.updated_at else None,
            })
        return result
