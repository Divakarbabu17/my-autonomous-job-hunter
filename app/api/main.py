import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.agents.handlers import register_agent_handlers
from app.api.agent_routes import router as agent_router
from app.api.application_routes import router as application_router
from app.api.connection_routes import router as connection_router
from app.core.lifecycle import lifecycle
from app.core.logging import logger
from app.database.database import init_db, session_scope
from app.database.repository import Repository
from app.services.llm_service import (
    ChatResult,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaService,
    OllamaTimeoutError,
    OllamaUnavailableError,
)


async def probe_ollama(service: OllamaService | None = None) -> dict[str, Any] | None:
    """Log whether Ollama is reachable. Never blocks or fails API startup.

    Under Docker the API can start before the Windows-hosted Ollama is up, so this polls for
    a while; inference requests themselves still retry connection failures independently.
    """
    service = service or OllamaService()
    url = service.config.ollama_base_url
    health = await service.wait_until_available()
    if health is None:
        logger.warning("Ollama not reachable at %s; LLM endpoints will return 503 until it is", url)
    elif not health["model_installed"]:
        logger.warning(
            "Ollama reachable at %s but model %s is not installed (run: ollama pull %s)",
            url, health["model"], health["model"],
        )
    else:
        logger.info("Ollama reachable at %s; model %s installed", url, health["model"])
    return health


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    init_db()
    # Handlers must exist before Start Agent can start the scheduler.
    register_agent_handlers(lifecycle)
    with session_scope() as session:
        Repository(session).recover_pending_tasks()
    from app.services.connections.manager import recover_after_restart

    recover_after_restart()
    probe = asyncio.create_task(probe_ollama())
    try:
        yield
    finally:
        probe.cancel()
        lifecycle.stop()


app = FastAPI(title="Autonomous Job Hunter", version="0.1.0", lifespan=lifespan)
app.include_router(agent_router)
app.include_router(application_router)
app.include_router(connection_router)


class StatusResponse(BaseModel):
    state: str
    mode: str


class ApplicationStatusRequest(BaseModel):
    status: str
    submission_confirmed: bool = False


@app.get("/api/status", response_model=StatusResponse)
def status() -> StatusResponse:
    from app.core.config import settings

    return StatusResponse(state=lifecycle.state.value, mode=settings.app_mode)


@app.post("/api/start")
def start() -> dict[str, str]:
    lifecycle.start()
    with session_scope() as session:
        Repository(session).add_audit("agent_start_requested")
    return {"state": lifecycle.state.value}


@app.post("/api/stop")
def stop() -> dict[str, str]:
    lifecycle.stop()
    with session_scope() as session:
        Repository(session).add_audit("agent_stop_requested")
    return {"state": lifecycle.state.value}


@app.get("/api/jobs")
def jobs(limit: int = 100) -> list[dict]:
    with session_scope() as session:
        repository = Repository(session)
        return [
            {
                "id": job.id,
                "title": job.title,
                "company": job.company,
                "location": job.location,
                "country": job.country,
                "application_url": job.application_url,
                "visa_sponsorship_status": job.visa_sponsorship_status,
                "visa_sponsorship_evidence": job.visa_sponsorship_evidence,
                "visa_sponsorship_source_url": job.visa_sponsorship_source_url,
                "date_discovered": job.date_discovered.isoformat(),
            }
            for job in repository.list_jobs(limit)
        ]


@app.post("/api/applications/{application_id}/approve")
def approve_application(application_id: int) -> dict[str, str | int]:
    try:
        with session_scope() as session:
            application = Repository(session).approve_application(application_id)
            return {"id": application.id, "status": application.status}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/applications/{application_id}/status")
def update_application_status(
    application_id: int,
    request: ApplicationStatusRequest,
) -> dict[str, str | int]:
    try:
        with session_scope() as session:
            application = Repository(session).update_application_status(
                application_id,
                request.status,
                submission_confirmed=request.submission_confirmed,
            )
            return {"id": application.id, "status": application.status}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def get_llm_service() -> OllamaService:
    return OllamaService()


class LLMGenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=32_000)
    system: str | None = Field(default=None, max_length=8_000)


class LLMGenerateJSONRequest(LLMGenerateRequest):
    json_schema: dict[str, Any] = Field(alias="schema", min_length=1)


def _llm_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ValueError):
        return HTTPException(status_code=422, detail=str(exc))
    if isinstance(exc, OllamaTimeoutError):
        return HTTPException(status_code=504, detail=str(exc))
    if isinstance(exc, (OllamaUnavailableError, OllamaModelNotFoundError)):
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=502, detail=str(exc))


def _inference_response(result: ChatResult, elapsed_ms: float) -> dict[str, Any]:
    return {
        "model": result.model,
        "api_elapsed_ms": round(elapsed_ms, 2),
        "metrics": result.metrics.to_dict(),
    }


@app.get("/api/llm/status")
async def llm_status(service: OllamaService = Depends(get_llm_service)) -> dict:
    try:
        return await service.health()
    except OllamaError as exc:
        return {
            "available": False,
            "model": service.config.ollama_model,
            "model_installed": False,
            "inference_device": "cpu",
            "error": str(exc),
        }


@app.get("/api/llm/runtime")
async def llm_runtime(service: OllamaService = Depends(get_llm_service)) -> dict:
    """Models currently loaded by Ollama and whether each is CPU-only (size_vram == 0)."""
    try:
        models = await service.running_models()
    except OllamaError as exc:
        raise _llm_http_error(exc) from exc
    configured = [m for m in models if m["name"] == service.config.ollama_model]
    return {
        "model": service.config.ollama_model,
        "loaded": bool(configured),
        "cpu_only": configured[0]["cpu_only"] if configured else None,
        "running_models": models,
    }


@app.post("/api/llm/generate")
async def llm_generate(
    request: LLMGenerateRequest,
    service: OllamaService = Depends(get_llm_service),
) -> dict:
    started = time.perf_counter()
    try:
        result = await service.chat(request.prompt, request.system)
    except (OllamaError, ValueError) as exc:
        raise _llm_http_error(exc) from exc
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {"content": result.content, **_inference_response(result, elapsed_ms)}


@app.post("/api/llm/generate-json")
async def llm_generate_json(
    request: LLMGenerateJSONRequest,
    service: OllamaService = Depends(get_llm_service),
) -> dict:
    started = time.perf_counter()
    try:
        data, result = await service.chat_json(request.prompt, request.json_schema, request.system)
    except (OllamaError, ValueError) as exc:
        raise _llm_http_error(exc) from exc
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {"data": data, **_inference_response(result, elapsed_ms)}
