"""Qwen3-written match explanations that cannot invent candidate experience.

The deterministic score and its template explanation are always stored first. This adds
an optional, friendlier explanation from the local model under three guards:

1. The model only sees facts already computed (matched/missing skills, fits, notes).
2. JSON-schema enums restrict "strengths" to skills found in BOTH resume and job, and
   "gaps" to skills the job lists that the resume lacks: the model cannot add others.
3. The free-text summary is rejected if it names any known skill outside those lists.

The model never sees or changes the numeric score's inputs.
"""

import asyncio
import json
from typing import Any

from app.core.logging import logger
from app.database.database import session_scope
from app.database.models import Job
from app.database.repository import Repository
from app.services.llm_service import (
    OllamaError,
    OllamaService,
    OllamaTimeoutError,
    OllamaUnavailableError,
)
from app.services.skills import extract_skills

SYSTEM = (
    "You explain job-match results to a job seeker. Use ONLY the facts provided. "
    "Never claim the candidate has a skill, title, employer or number of years that is not "
    "listed in the facts. Be concise and factual."
)


class ExplanationRejected(ValueError):
    pass


def build_schema(matching: list[str], missing: list[str]) -> dict[str, Any]:
    def items(values: list[str]) -> dict[str, Any]:
        # An enum needs at least one value; an empty list is then the only valid array.
        return {"type": "string", "enum": values} if values else {"type": "string", "enum": ["none"]}

    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "strengths": {"type": "array", "items": items(matching), "maxItems": 6},
            "gaps": {"type": "array", "items": items(missing), "maxItems": 6},
        },
        "required": ["summary", "strengths", "gaps"],
    }


def build_prompt(job: Job, facts: dict[str, Any]) -> str:
    return (
        "Write a 2-3 sentence summary of why this job does or does not suit the candidate, "
        "then list strengths and gaps chosen only from the allowed values.\n\n"
        f"Job: {job.title} at {job.company} ({job.location or 'location not stated'})\n"
        f"Deterministic score: {facts['score']}/100, recommendation: {facts['recommendation']}\n"
        f"Skills the job asks for that the resume contains: {', '.join(facts['matching']) or 'none'}\n"
        f"Skills the job asks for that the resume does not contain: {', '.join(facts['missing']) or 'none'}\n"
        f"Seniority: {facts['seniority']}\nExperience: {facts['experience']}\n"
        f"Location: {facts['location']}\nSponsorship: {facts['sponsorship']}\n"
    )


def validate(output: dict[str, Any], matching: list[str], missing: list[str]) -> dict[str, Any]:
    strengths = [s for s in output.get("strengths", []) if s in matching]
    gaps = [g for g in output.get("gaps", []) if g in missing]
    summary = str(output.get("summary") or "").strip()
    if not summary:
        raise ExplanationRejected("empty summary")
    mentioned = set(extract_skills(summary))
    invented = mentioned - set(matching) - set(missing)
    if invented:
        raise ExplanationRejected(f"summary mentions skills not in the facts: {sorted(invented)}")
    return {"summary": summary, "strengths": strengths, "gaps": gaps}


def format_explanation(validated: dict[str, Any]) -> str:
    text = validated["summary"]
    if validated["strengths"]:
        text += "\n\nStrengths: " + ", ".join(validated["strengths"])
    if validated["gaps"]:
        text += "\nGaps: " + ", ".join(validated["gaps"])
    return text


def explain_match(job_id: int, service: OllamaService | None = None) -> str:
    """Task handler. Returns the final ai_status. Re-raises only retryable errors."""
    with session_scope() as session:
        repository = Repository(session)
        job = repository.get_job(job_id)
        match = repository.get_match(job_id)
        if job is None or match is None:
            return "skipped"
        matching = json.loads(match.matching_skills_json or "[]")
        missing = json.loads(match.missing_skills_json or "[]")
        facts = {
            "score": match.match_score, "recommendation": match.recommendation,
            "matching": matching, "missing": missing, "seniority": match.seniority_fit,
            "experience": match.experience_fit, "location": match.location_fit,
            "sponsorship": match.sponsorship_status,
        }
        prompt = build_prompt(job, facts)

    service = service or OllamaService()
    try:
        output = asyncio.run(service.generate_json(prompt, build_schema(matching, missing), SYSTEM))
        validated = validate(output, matching, missing)
        status, text = "done", format_explanation(validated)
    except (OllamaUnavailableError, OllamaTimeoutError) as exc:
        _set_status(job_id, "failed", f"AI unavailable: {exc}")
        raise  # retryable: the task worker retries with backoff, up to the attempt limit
    except (OllamaError, ExplanationRejected) as exc:
        status, text = "failed", f"AI explanation not used: {exc}"
    _set_status(job_id, status, text)
    return status


def _set_status(job_id: int, status: str, text: str | None) -> None:
    with session_scope() as session:
        match = Repository(session).get_match(job_id)
        if match is not None:
            match.ai_status = status
            match.ai_explanation = text if status == "done" else None
    if status == "failed" and text:
        logger.warning("Explanation for job %s: %s", job_id, text)
