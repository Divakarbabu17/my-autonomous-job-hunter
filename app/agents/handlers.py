"""Registers the agent's task handlers and periodic jobs on the lifecycle.

Called once at API startup, before Start Agent can start the scheduler, so every queued
task type always has a handler.
"""

import time
from typing import Any

from app.core.config import settings
from app.core.lifecycle import ApplicationLifecycle
from app.services.applications.pipeline import APPLY_TASK, auto_apply_cycle, process_application, recover_interrupted
from app.services.discovery import enqueue_discovery_cycle, process_board
from app.services.explanations import explain_match

DISCOVER_BOARD = "discover_board"
EXPLAIN_MATCH = "explain_match"
DISCOVERY_CYCLE_JOB = "discovery-cycle"
AUTO_APPLY_JOB = "auto-apply"
APPLICATIONS_WORKER = "applications"


def handle_discover_board(payload: dict[str, Any]) -> None:
    time.sleep(settings.discovery_board_delay_seconds)  # be polite to public job-board APIs
    process_board(payload["board"], payload["run_id"])


def handle_explain_match(payload: dict[str, Any]) -> None:
    explain_match(int(payload["job_id"]))


def handle_apply_job(payload: dict[str, Any]) -> None:
    process_application(int(payload["application_id"]), payload.get("action", "prepare"))


def register_agent_handlers(lifecycle: ApplicationLifecycle) -> None:
    lifecycle.register_handler(DISCOVER_BOARD, handle_discover_board)
    lifecycle.register_handler(EXPLAIN_MATCH, handle_explain_match)
    # Applications run on their own worker: a slow browser session never delays discovery.
    lifecycle.register_handler(APPLY_TASK, handle_apply_job, worker=APPLICATIONS_WORKER)
    recover_interrupted()  # an application caught mid-submit goes to the user, never resubmitted
    lifecycle.register_periodic(
        AUTO_APPLY_JOB, auto_apply_cycle, minutes=settings.applications_interval_minutes
    )
    lifecycle.register_periodic(
        DISCOVERY_CYCLE_JOB,
        lambda: enqueue_discovery_cycle("scheduled"),
        minutes=settings.discovery_interval_minutes,
    )
