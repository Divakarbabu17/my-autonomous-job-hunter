"""End-to-end discovery: fetch → normalise → filter → deduplicate → match → save.

Each job board is processed as its own durable task (``discover_board``), so a slow or
failing board never blocks the others, retries are per board, and Stop can interrupt
between boards without losing finished work. A discovery cycle (``discovery_tick``)
only enqueues one task per board; the lifecycle worker executes them one at a time.
"""

import asyncio
import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from app.core.config import settings
from app.core.logging import logger
from app.database.database import session_scope
from app.database.models import DiscoveryHistory, Job
from app.database.repository import Repository
from app.services.job_sources import SOURCE_ADAPTERS, USER_AGENT, NormalizedJob
from app.services.profile import NON_SCORING_PREFERENCES, CandidatePreferences
from app.services.context_matching import TargetContext, parse_context, resume_text
from app.services.profile_matching import JobFacts, in_country_scope, is_engineering_role, score_job

# Public job-board APIs that these companies publish for exactly this purpose. Verified to
# respond and to list relevant roles in Europe / India / Australia. Override with
# data/job_boards.json (same shape) to change the list without code changes.
DEFAULT_BOARDS: list[dict[str, str]] = [
    {"source": "greenhouse", "slug": "elastic", "company": "Elastic"},
    {"source": "greenhouse", "slug": "canonical", "company": "Canonical"},
    {"source": "greenhouse", "slug": "stripe", "company": "Stripe"},
    {"source": "greenhouse", "slug": "gitlab", "company": "GitLab"},
    {"source": "greenhouse", "slug": "databricks", "company": "Databricks"},
    {"source": "greenhouse", "slug": "togetherai", "company": "Together AI"},
    {"source": "greenhouse", "slug": "mongodb", "company": "MongoDB"},
    {"source": "greenhouse", "slug": "datadog", "company": "Datadog"},
    {"source": "greenhouse", "slug": "adyen", "company": "Adyen"},
    {"source": "greenhouse", "slug": "celonis", "company": "Celonis"},
    {"source": "greenhouse", "slug": "twilio", "company": "Twilio"},
    {"source": "greenhouse", "slug": "dropbox", "company": "Dropbox"},
    {"source": "greenhouse", "slug": "coinbase", "company": "Coinbase"},
    {"source": "greenhouse", "slug": "n26", "company": "N26"},
    {"source": "greenhouse", "slug": "scaleai", "company": "Scale AI"},
    {"source": "lever", "slug": "zeta", "company": "Zeta"},
    {"source": "ashby", "slug": "elevenlabs", "company": "ElevenLabs"},
    {"source": "ashby", "slug": "cohere", "company": "Cohere"},
    {"source": "ashby", "slug": "modal", "company": "Modal"},
    {"source": "ashby", "slug": "deepl", "company": "DeepL"},
    {"source": "ashby", "slug": "perplexity", "company": "Perplexity"},
    {"source": "ashby", "slug": "n8n", "company": "n8n"},
    {"source": "ashby", "slug": "supabase", "company": "Supabase"},
    {"source": "ashby", "slug": "baseten", "company": "Baseten"},
]


class NoProfileError(RuntimeError):
    pass


def load_boards(path: Path | None = None) -> list[dict[str, str]]:
    path = path or settings.data_dir / "job_boards.json"
    if path.is_file():
        boards = json.loads(path.read_text(encoding="utf-8"))
        return [board for board in boards if board.get("source") in SOURCE_ADAPTERS and board.get("slug")]
    return list(DEFAULT_BOARDS)


@dataclass
class LoadedProfile:
    preferences: CandidatePreferences
    skills: list[str]
    version: str
    context: TargetContext | None = None
    resume_text: str = ""

    def score(self, job: Job):
        return score_job(job_facts(job), self.preferences, self.skills, settings.min_match_score,
                         context=self.context, resume_text=self.resume_text)


def load_profile(repository: Repository) -> LoadedProfile:
    profile = repository.get_profile()
    if profile is None or not profile.profile_json:
        raise NoProfileError("No candidate profile yet: upload a resume in the dashboard Profile tab")
    preferences = CandidatePreferences.from_dict(json.loads(profile.profile_json))
    skills = json.loads(profile.skills_json or "[]")
    if not preferences.countries:
        raise NoProfileError("No target countries selected: choose countries in the dashboard Profile tab")
    scoring_inputs = {k: v for k, v in preferences.to_dict().items() if k not in NON_SCORING_PREFERENCES}
    version = hashlib.sha256(
        json.dumps([scoring_inputs, skills], sort_keys=True).encode()
    ).hexdigest()[:16]
    context = parse_context(preferences.target_context)
    return LoadedProfile(preferences, skills, version, context, resume_text(preferences.resumes) if context else "")


def job_facts(job: Job) -> JobFacts:
    return JobFacts(
        title=job.title,
        country=job.country,
        location=job.location,
        work_mode=job.work_mode,
        required_skills=json.loads(job.required_skills_json or "[]"),
        experience_years_min=job.experience_years_min,
        sponsorship_status=job.visa_sponsorship_status or "unknown",
        description=job.description or "",
    )


def _in_scope(normalized: NormalizedJob, preferences: CandidatePreferences) -> bool:
    if not is_engineering_role(normalized.title):
        return False
    facts = JobFacts(
        title=normalized.title, country=normalized.country, location=normalized.location,
        work_mode=normalized.work_mode, required_skills=[], experience_years_min=None,
        sponsorship_status="unknown",
    )
    return in_country_scope(facts, preferences)


async def fetch_board(board: dict[str, str], client: httpx.AsyncClient | None = None) -> list[NormalizedJob]:
    adapter = SOURCE_ADAPTERS[board["source"]]
    if client is not None:
        return await adapter(board["slug"], client=client)
    async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}) as own:
        return await adapter(board["slug"], client=own)


def process_board(
    board: dict[str, str],
    run_id: str,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Fetch one board and persist everything. Returns the discovery-history counters."""
    board_key = f"{board['source']}:{board['slug']}"
    with session_scope() as session:
        repository = Repository(session)
        profile = load_profile(repository)
        history_id = repository.start_discovery(run_id, board_key).id

    try:
        jobs = asyncio.run(fetch_board(board, client))
    except Exception as exc:
        with session_scope() as session:
            entry = session.get(DiscoveryHistory, history_id)
            entry.status = "failed"
            entry.error = f"{type(exc).__name__}: {exc}"[:2000]
            entry.finished_at = datetime.now(timezone.utc)
        raise

    counts = {"jobs_seen": len(jobs), "jobs_in_scope": 0, "jobs_new": 0, "jobs_updated": 0,
              "jobs_unchanged": 0, "jobs_duplicate": 0, "jobs_relevant": 0}
    explain_queue: list[int] = []
    with session_scope() as session:
        repository = Repository(session)
        for normalized in jobs:
            if not _in_scope(normalized, profile.preferences):
                continue
            counts["jobs_in_scope"] += 1
            data = normalized.to_database()
            if board.get("company"):
                data["company"] = board["company"]
            job, status = repository.upsert_discovered_job(data)
            counts[f"jobs_{status}"] += 1
            if status == "duplicate":
                continue
            match = repository.get_match(job.id)
            stored_version = json.loads(match.score_breakdown_json or "{}").get("profile_version") if match else None
            if status == "unchanged" and stored_version == profile.version:
                relevant = match.match_score >= settings.min_match_score
            else:
                result = profile.score(job)
                match = repository.save_match(job.id, result.to_dict(), profile.version)
                relevant = result.match_score >= settings.min_match_score
            if relevant:
                counts["jobs_relevant"] += 1
            if match.recommendation in ("Apply", "Review") and match.ai_status is None:
                explain_queue.append(job.id)

        # Keep at most ai_explanations_per_board explanations open per board, best
        # scores first. Without this cap every cycle (default every 30 min) adds more
        # LLM work than a CPU-only machine can finish, and the backlog grows forever.
        open_for_board = repository.open_explanations_for_board(board_key)
        slots = max(0, settings.ai_explanations_per_board - open_for_board)
        explain_queue.sort(key=lambda job_id: -(repository.get_match(job_id).match_score or 0))
        for job_id in explain_queue[:slots]:
            match = repository.get_match(job_id)
            task, created = repository.enqueue_task(f"explain:{job_id}:{match.match_score}", "explain_match", {"job_id": job_id})
            if created:
                match.ai_status = "pending"

        entry = session.get(DiscoveryHistory, history_id)
        for key, value in counts.items():
            setattr(entry, key, value)
        entry.status = "success"
        entry.finished_at = datetime.now(timezone.utc)

    logger.info("Discovery %s %s: %s", run_id, board_key, counts)
    return counts


def enqueue_discovery_cycle(reason: str = "scheduled") -> dict[str, Any]:
    """Enqueue one ``discover_board`` task per board, unless a cycle is still running."""
    # Unique even for two cycles in the same second (task keys embed the run id).
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    with session_scope() as session:
        repository = Repository(session)
        if repository.has_open_task("discover_board"):
            return {"run_id": None, "enqueued": 0, "reason": "a discovery cycle is already in progress"}
        try:
            load_profile(repository)
        except NoProfileError as exc:
            repository.add_audit("discovery_skipped", details={"reason": str(exc)})
            logger.warning("Discovery skipped: %s", exc)
            return {"run_id": None, "enqueued": 0, "reason": str(exc)}
        boards = load_boards()
        for board in boards:
            repository.enqueue_task(
                f"discover:{board['source']}:{board['slug']}:{run_id}",
                "discover_board",
                {"board": board, "run_id": run_id},
            )
        repository.add_audit("discovery_enqueued", details={"run_id": run_id, "boards": len(boards), "reason": reason})
    logger.info("Discovery cycle %s enqueued for %d boards (%s)", run_id, len(boards), reason)
    return {"run_id": run_id, "enqueued": len(boards), "reason": reason}


def rescore_all() -> int:
    """Re-score every stored job against the current profile (after a profile change)."""
    with session_scope() as session:
        repository = Repository(session)
        profile = load_profile(repository)
        jobs = repository.matchable_jobs()
        for job in jobs:
            repository.save_match(job.id, profile.score(job).to_dict(), profile.version)
        return len(jobs)
