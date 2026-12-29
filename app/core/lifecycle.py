import asyncio
import inspect
import json
import logging
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler

from app.database.database import session_scope
from app.database.repository import Repository

class AgentLifecycleState(str, Enum):
    STOPPED = "Stopped"
    STARTING = "Starting"
    RUNNING = "Running"
    STOPPING = "Stopping"


class ApplicationLifecycle:
    def __init__(
        self,
        scheduler_factory: Callable[[], Any] = BackgroundScheduler,
        poll_interval_seconds: int = 5,
    ) -> None:
        self.state = AgentLifecycleState.STOPPED
        self._scheduler_factory = scheduler_factory
        self._poll_interval_seconds = poll_interval_seconds
        self._scheduler: Any | None = None
        self._handlers: dict[str, Callable[[dict[str, Any]], Any]] = {}
        # Each worker is its own scheduler job, so slow work (browser automation) in one
        # never holds up another (job discovery).
        self._worker_of: dict[str, str] = {}
        self._periodic: dict[str, tuple[Callable[[], Any], float]] = {}
        self._lock = threading.RLock()
        self._logger = logging.getLogger("job_hunter.lifecycle")

    def register_handler(
        self, task_type: str, handler: Callable[[dict[str, Any]], Any], worker: str = "default"
    ) -> None:
        with self._lock:
            self._handlers[task_type] = handler
            self._worker_of[task_type] = worker

    def register_periodic(self, job_id: str, function: Callable[[], Any], minutes: float) -> None:
        """Run ``function`` immediately on start, then every ``minutes`` while running."""
        with self._lock:
            self._periodic[job_id] = (function, minutes)

    @property
    def handler_types(self) -> list[str]:
        with self._lock:
            return sorted(self._handlers)

    def start(self) -> bool:
        with self._lock:
            if self.state is AgentLifecycleState.STOPPING:
                return False
            if self._scheduler is not None and self._scheduler.running:
                self.state = AgentLifecycleState.RUNNING
                return False
            self.state = AgentLifecycleState.STARTING
            try:
                with session_scope() as session:
                    Repository(session).recover_pending_tasks()
                scheduler = self._scheduler_factory()
                for worker in sorted({"default", *self._worker_of.values()}):
                    scheduler.add_job(
                        self._run_pending_tasks,
                        "interval",
                        kwargs={"worker": worker},
                        seconds=self._poll_interval_seconds,
                        id="pending-task-worker" if worker == "default" else f"pending-task-worker-{worker}",
                        replace_existing=True,
                        max_instances=1,
                        coalesce=True,
                    )
                for job_id, (function, minutes) in self._periodic.items():
                    scheduler.add_job(
                        self._run_periodic,
                        "interval",
                        args=[job_id, function],
                        minutes=minutes,
                        id=job_id,
                        replace_existing=True,
                        max_instances=1,
                        coalesce=True,
                        next_run_time=datetime.now(timezone.utc),
                    )
                scheduler.start()
            except Exception:
                self.state = AgentLifecycleState.STOPPED
                raise
            self._scheduler = scheduler
            self.state = AgentLifecycleState.RUNNING
            return True

    def mark_running(self) -> None:
        with self._lock:
            if self._scheduler is not None and self._scheduler.running:
                self.state = AgentLifecycleState.RUNNING

    def stop(self) -> bool:
        with self._lock:
            if self.state is AgentLifecycleState.STOPPING:
                return False
            if self._scheduler is None or not self._scheduler.running:
                self.state = AgentLifecycleState.STOPPED
                self._scheduler = None
                return False
            self.state = AgentLifecycleState.STOPPING
            scheduler = self._scheduler
        scheduler.shutdown(wait=True)
        with self._lock:
            if self._scheduler is scheduler:
                self._scheduler = None
            self.state = AgentLifecycleState.STOPPED
        return True

    def mark_stopped(self) -> None:
        with self._lock:
            if self._scheduler is None:
                self.state = AgentLifecycleState.STOPPED

    def _run_periodic(self, job_id: str, function: Callable[[], Any]) -> None:
        # The first run fires as soon as scheduler.start() is called, while the
        # state is still STARTING, so only skip when the agent is shutting down.
        if self.state not in (AgentLifecycleState.STARTING, AgentLifecycleState.RUNNING):
            return
        try:
            function()
        except Exception:
            self._logger.exception("Periodic job %s failed", job_id)

    def _stopping(self) -> bool:
        return self.state in (AgentLifecycleState.STOPPING, AgentLifecycleState.STOPPED) and self._scheduler is not None

    def _run_pending_tasks(self, max_tasks: int = 100, worker: str = "default") -> None:
        with self._lock:
            handlers = {
                task_type: handler for task_type, handler in self._handlers.items()
                if self._worker_of.get(task_type, "default") == worker
            }
        attempted: set[int] = set()
        for _ in range(max_tasks):
            # Stop requested: leave remaining tasks pending; they resume on the next Start.
            if self._stopping():
                self._logger.info("Stop requested; leaving remaining tasks pending")
                break
            # Re-read the queue before every task so newly enqueued higher-priority
            # work (e.g. a fresh discovery cycle) runs next instead of after a batch.
            with session_scope() as session:
                repository = Repository(session)
                task = next(
                    (
                        task for task in repository.list_pending_tasks(limit=1000)
                        if task.task_type in handlers and task.id not in attempted
                    ),
                    None,
                )
                if task is None:
                    break
                task_id, task_type, payload_json = task.id, task.task_type, task.payload_json
                attempted.add(task_id)
                if not repository.claim_pending_task(task_id):
                    continue
            try:
                handler = handlers[task_type]
                result = handler(json.loads(payload_json))
                if inspect.isawaitable(result):
                    asyncio.run(result)
            except Exception as exc:
                with session_scope() as session:
                    outcome = Repository(session).retry_task(task_id, f"{type(exc).__name__}: {exc}")
                self._logger.warning("Task %s (%s) failed: %s -> %s", task_id, task_type, exc, outcome)
            else:
                with session_scope() as session:
                    Repository(session).finish_task(task_id)


lifecycle = ApplicationLifecycle()

