"""Inference integration tests using a mocked Ollama HTTP server.

These cover the FastAPI inference endpoints, error mapping, metrics parsing, repeated and
concurrent requests, and the benchmark runner itself, without needing a live model.
"""

import asyncio
import json
from collections.abc import Iterator

import httpx
import pytest

from app.api.main import app, get_llm_service
from app.benchmarks.inference import (
    MATCH_SCHEMA,
    render_markdown,
    run_benchmark,
    validate_against_schema,
)
from app.core.config import Settings
from app.services.llm_service import (
    InferenceMetrics,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaService,
    OllamaTimeoutError,
    OllamaUnavailableError,
    strip_reasoning,
)

MATCH_OUTPUT = {
    "match_score": 72,
    "recommendation": "review",
    "matched_skills": ["Python", "FastAPI", "PostgreSQL"],
    "missing_skills": ["Kubernetes", "AWS"],
    "summary": "Strong backend fit; lacks Kubernetes and AWS.",
}

OLLAMA_TIMINGS = {
    "total_duration": 4_000_000_000,
    "load_duration": 1_500_000_000,
    "prompt_eval_count": 30,
    "prompt_eval_duration": 500_000_000,
    "eval_count": 40,
    "eval_duration": 2_000_000_000,
}


def make_settings() -> Settings:
    return Settings(
        _env_file=None,
        ollama_base_url="http://ollama.test",
        ollama_model="qwen3:4b",
        ollama_context_length=2048,
        ollama_max_tokens=128,
        ollama_temperature=0,
    )


class FakeOllama:
    """A minimal, stateful stand-in for the Ollama HTTP API."""

    def __init__(
        self,
        *,
        installed: bool = True,
        size_vram: int = 0,
        json_content: str | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self.installed = installed
        self.size_vram = size_vram
        self.json_content = json_content if json_content is not None else json.dumps(MATCH_OUTPUT)
        self.delay_seconds = delay_seconds
        self.loaded = False
        self.chat_payloads: list[dict] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.0.0-test"})
        if path == "/api/tags":
            models = [{"name": "qwen3:4b"}] if self.installed else []
            return httpx.Response(200, json={"models": models})
        if path == "/api/ps":
            models = (
                [{"name": "qwen3:4b", "size": 3_000_000_000, "size_vram": self.size_vram}]
                if self.loaded
                else []
            )
            return httpx.Response(200, json={"models": models})
        if path == "/api/generate":
            if json.loads(request.content).get("keep_alive") == 0:
                self.loaded = False
            return httpx.Response(200, json={"done": True})
        if path == "/api/chat":
            if not self.installed:
                return httpx.Response(404, json={"error": "model 'qwen3:4b' not found"})
            payload = json.loads(request.content)
            self.chat_payloads.append(payload)
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                if self.delay_seconds:
                    await asyncio.sleep(self.delay_seconds)
            finally:
                self.in_flight -= 1
            timings = dict(OLLAMA_TIMINGS)
            if self.loaded:
                timings["load_duration"] = 10_000_000
            self.loaded = True
            content = self.json_content if "format" in payload else "Generated answer."
            return httpx.Response(
                200, json={"model": "qwen3:4b", "message": {"content": content}, "done": True, **timings}
            )
        return httpx.Response(404, json={"error": "unknown path"})


def connect_refused(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


@pytest.fixture(autouse=True)
def clear_overrides() -> Iterator[None]:
    yield
    app.dependency_overrides.clear()


def use_service(handler) -> None:
    service = OllamaService(make_settings(), transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_llm_service] = lambda: service


def api_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://app", timeout=30)


async def post(path: str, body: dict) -> httpx.Response:
    async with api_client() as client:
        return await client.post(path, json=body)


async def get(path: str) -> httpx.Response:
    async with api_client() as client:
        return await client.get(path)


# ------------------------------------------------------------------ service layer


def test_metrics_convert_nanoseconds_and_compute_token_rates() -> None:
    metrics = InferenceMetrics.from_ollama(OLLAMA_TIMINGS)
    assert metrics.total_ms == 4000.0
    assert metrics.load_ms == 1500.0
    assert metrics.prompt_tokens == 30
    assert metrics.completion_tokens == 40
    assert metrics.prompt_tokens_per_second == 60.0
    assert metrics.completion_tokens_per_second == 20.0


def test_metrics_tolerate_missing_fields() -> None:
    metrics = InferenceMetrics.from_ollama({"eval_count": 5, "eval_duration": 0})
    assert metrics.total_ms is None
    assert metrics.completion_tokens == 5
    assert metrics.completion_tokens_per_second is None


def chat_reply(content: str, **extra) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": content}, "done": True, **extra})

    return httpx.MockTransport(handler)


def test_strip_reasoning_removes_leaked_thinking() -> None:
    assert strip_reasoning("plain answer") == ("plain answer", 0)
    answer, removed = strip_reasoning("Okay, the user wants...\n</think>\n\nFinal answer.")
    assert answer.strip() == "Final answer."
    assert removed == len("Okay, the user wants...\n</think>")


def test_leaked_reasoning_is_not_returned_to_callers() -> None:
    transport = chat_reply("Hmm, let me think about this.\n</think>\n\nTwo sentences here.")
    result = asyncio.run(OllamaService(make_settings(), transport=transport).chat("hi"))
    assert result.content == "Two sentences here."
    assert result.metrics.reasoning_chars_stripped > 0


def test_reasoning_only_output_is_an_error() -> None:
    transport = chat_reply("Still thinking...</think>")
    with pytest.raises(OllamaError, match="empty"):
        asyncio.run(OllamaService(make_settings(), transport=transport).chat("hi"))


def test_truncated_output_is_an_error() -> None:
    transport = chat_reply("Okay, the user wants", done_reason="length", eval_count=128)
    with pytest.raises(OllamaError, match="truncated at num_predict=128"):
        asyncio.run(OllamaService(make_settings(), transport=transport).chat("hi"))


def test_read_timeout_is_reported_as_timeout_not_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    service = OllamaService(make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(OllamaTimeoutError, match="did not respond"):
        asyncio.run(service.chat("hi"))
    use_service(handler)
    assert asyncio.run(post("/api/llm/generate", {"prompt": "hi"})).status_code == 504


def test_connection_failure_raises_unavailable_error() -> None:
    service = OllamaService(make_settings(), transport=httpx.MockTransport(connect_refused))
    with pytest.raises(OllamaUnavailableError):
        asyncio.run(service.chat("hello"))
    with pytest.raises(OllamaUnavailableError):
        asyncio.run(service.health())


def test_missing_model_raises_model_not_found() -> None:
    service = OllamaService(make_settings(), transport=httpx.MockTransport(FakeOllama(installed=False)))
    with pytest.raises(OllamaModelNotFoundError, match="ollama pull qwen3:4b"):
        asyncio.run(service.chat("hello"))


def test_running_models_reports_cpu_placement() -> None:
    fake = FakeOllama(size_vram=0)
    fake.loaded = True
    service = OllamaService(make_settings(), transport=httpx.MockTransport(fake))
    assert asyncio.run(service.running_models())[0]["cpu_only"] is True
    fake.size_vram = 1024
    assert asyncio.run(service.running_models())[0]["cpu_only"] is False


# ----------------------------------------------------------------- API endpoints


def test_generate_endpoint_returns_content_and_metrics() -> None:
    fake = FakeOllama()
    use_service(fake)
    response = asyncio.run(post("/api/llm/generate", {"prompt": "Hi", "system": "Be brief"}))
    assert response.status_code == 200
    body = response.json()
    assert body["content"] == "Generated answer."
    assert body["model"] == "qwen3:4b"
    assert body["metrics"]["load_ms"] == 1500.0
    assert body["metrics"]["completion_tokens_per_second"] == 20.0
    assert body["api_elapsed_ms"] >= 0
    sent = fake.chat_payloads[0]
    assert sent["options"]["num_gpu"] == 0
    assert sent["messages"][0] == {"role": "system", "content": "Be brief"}
    assert "format" not in sent


def test_generate_json_endpoint_forwards_schema_and_returns_object() -> None:
    fake = FakeOllama()
    use_service(fake)
    response = asyncio.run(post("/api/llm/generate-json", {"prompt": "Score it", "schema": MATCH_SCHEMA}))
    assert response.status_code == 200
    assert response.json()["data"] == MATCH_OUTPUT
    assert fake.chat_payloads[0]["format"] == MATCH_SCHEMA
    assert validate_against_schema(response.json()["data"], MATCH_SCHEMA) == []


def test_endpoints_return_503_when_ollama_unreachable() -> None:
    use_service(connect_refused)
    status = asyncio.run(get("/api/llm/status"))
    assert status.status_code == 200
    assert status.json()["available"] is False
    generate = asyncio.run(post("/api/llm/generate", {"prompt": "Hi"}))
    assert generate.status_code == 503
    assert "unavailable" in generate.json()["detail"]
    generate_json = asyncio.run(post("/api/llm/generate-json", {"prompt": "Hi", "schema": MATCH_SCHEMA}))
    assert generate_json.status_code == 503
    assert asyncio.run(get("/api/llm/runtime")).status_code == 503


def test_endpoint_returns_503_with_pull_hint_when_model_missing() -> None:
    use_service(FakeOllama(installed=False))
    response = asyncio.run(post("/api/llm/generate", {"prompt": "Hi"}))
    assert response.status_code == 503
    assert "ollama pull qwen3:4b" in response.json()["detail"]


@pytest.mark.parametrize("content", ['{"match_score": 7', "[1, 2, 3]"])
def test_generate_json_returns_502_for_invalid_model_output(content: str) -> None:
    use_service(FakeOllama(json_content=content))
    response = asyncio.run(post("/api/llm/generate-json", {"prompt": "Hi", "schema": MATCH_SCHEMA}))
    assert response.status_code == 502


def test_generate_rejects_empty_prompts() -> None:
    use_service(FakeOllama())
    assert asyncio.run(post("/api/llm/generate", {"prompt": ""})).status_code == 422
    assert asyncio.run(post("/api/llm/generate", {"prompt": "   "})).status_code == 422
    assert asyncio.run(post("/api/llm/generate-json", {"prompt": "Hi", "schema": {}})).status_code == 422


def test_runtime_endpoint_reports_cpu_only() -> None:
    fake = FakeOllama(size_vram=0)
    use_service(fake)
    before = asyncio.run(get("/api/llm/runtime")).json()
    assert before["loaded"] is False and before["cpu_only"] is None
    asyncio.run(post("/api/llm/generate", {"prompt": "Hi"}))
    after = asyncio.run(get("/api/llm/runtime")).json()
    assert after["loaded"] is True and after["cpu_only"] is True
    fake.size_vram = 2_000_000_000
    assert asyncio.run(get("/api/llm/runtime")).json()["cpu_only"] is False


def test_repeated_requests_all_succeed() -> None:
    fake = FakeOllama()
    use_service(fake)

    async def run() -> list[httpx.Response]:
        async with api_client() as client:
            return [await client.post("/api/llm/generate", json={"prompt": f"Q{i}"}) for i in range(5)]

    responses = asyncio.run(run())
    assert [r.status_code for r in responses] == [200] * 5
    assert len(fake.chat_payloads) == 5
    # Only the first call pays the model-load cost.
    assert responses[0].json()["metrics"]["load_ms"] == 1500.0
    assert all(r.json()["metrics"]["load_ms"] == 10.0 for r in responses[1:])


def _concurrent_run(fake: FakeOllama, max_concurrency: int, requests: int = 6) -> list[httpx.Response]:
    config = make_settings().model_copy(update={"ollama_max_concurrency": max_concurrency})
    service = OllamaService(config, transport=httpx.MockTransport(fake))
    app.dependency_overrides[get_llm_service] = lambda: service

    async def run() -> list[httpx.Response]:
        async with api_client() as client:
            return await asyncio.gather(
                *(client.post("/api/llm/generate", json={"prompt": f"Q{i}"}) for i in range(requests))
            )

    return asyncio.run(run())


def test_concurrent_requests_are_queued_to_one_inference_at_a_time() -> None:
    fake = FakeOllama(delay_seconds=0.05)
    responses = _concurrent_run(fake, max_concurrency=1)
    assert [r.status_code for r in responses] == [200] * 6
    assert fake.max_in_flight == 1


def test_concurrency_limit_is_configurable() -> None:
    fake = FakeOllama(delay_seconds=0.05)
    responses = _concurrent_run(fake, max_concurrency=3)
    assert [r.status_code for r in responses] == [200] * 6
    assert 1 < fake.max_in_flight <= 3


def test_queue_timeout_returns_504_instead_of_waiting_forever() -> None:
    from app.services.llm_service import inference_slots

    config = make_settings().model_copy(update={"ollama_max_concurrency": 7, "ollama_queue_timeout_seconds": 0.2})
    slots = inference_slots(7)
    for _ in range(7):
        slots.acquire()  # simulate seven inferences already running
    try:
        service = OllamaService(config, transport=httpx.MockTransport(FakeOllama()))
        with pytest.raises(OllamaTimeoutError, match="AI queue is busy"):
            asyncio.run(service.chat("hi"))
        app.dependency_overrides[get_llm_service] = lambda: service
        assert asyncio.run(post("/api/llm/generate", {"prompt": "hi"})).status_code == 504
    finally:
        for _ in range(7):
            slots.release()


# -------------------------------------------------------------- benchmark runner


def test_schema_validator_reports_violations() -> None:
    bad = {**MATCH_OUTPUT, "match_score": 150, "recommendation": "maybe"}
    del bad["summary"]
    errors = validate_against_schema(bad, MATCH_SCHEMA)
    assert any("maximum" in e for e in errors)
    assert any("maybe" in e for e in errors)
    assert any("summary" in e for e in errors)
    assert validate_against_schema({**MATCH_OUTPUT, "match_score": True}, MATCH_SCHEMA)


def test_benchmark_passes_against_healthy_mock() -> None:
    fake = FakeOllama()
    use_service(fake)
    report = asyncio.run(
        run_benchmark(
            make_settings(),
            repeats=2,
            concurrency=2,
            api_client_factory=api_client,
            ollama_transport=httpx.MockTransport(fake),
            unavailable_transport=httpx.MockTransport(connect_refused),
        )
    )
    statuses = {check.name: check.status for check in report.checks}
    assert statuses == {
        "ollama_connectivity": "passed",
        "model_available": "passed",
        "cold_inference_via_api": "passed",
        "cpu_only_inference": "passed",
        "structured_json_output": "passed",
        "repeated_requests": "passed",
        "concurrent_requests": "passed",
        "ollama_unavailable_handling": "passed",
    }
    assert report.verified
    cold = next(c for c in report.checks if c.name == "cold_inference_via_api")
    assert cold.data["unloaded_before_request"] is True
    assert cold.data["metrics"]["load_ms"] == 1500.0
    markdown = render_markdown(report)
    assert "VERIFIED" in markdown and "NOT VERIFIED" not in markdown
    assert "Cold start" in markdown and "Warm latency" in markdown


def test_benchmark_is_not_verified_when_health_ok_but_inference_fails() -> None:
    fake = FakeOllama(json_content='{"match_score": "high"}')
    use_service(fake)
    report = asyncio.run(
        run_benchmark(
            make_settings(),
            repeats=1,
            concurrency=1,
            api_client_factory=api_client,
            ollama_transport=httpx.MockTransport(fake),
            unavailable_transport=httpx.MockTransport(connect_refused),
        )
    )
    statuses = {check.name: check.status for check in report.checks}
    assert statuses["ollama_connectivity"] == "passed"
    assert statuses["structured_json_output"] == "failed"
    assert not report.verified


def test_benchmark_reports_unavailable_ollama_without_crashing() -> None:
    report = asyncio.run(
        run_benchmark(
            make_settings(),
            ollama_transport=httpx.MockTransport(connect_refused),
            unavailable_transport=httpx.MockTransport(connect_refused),
        )
    )
    statuses = {check.name: check.status for check in report.checks}
    assert statuses["ollama_connectivity"] == "failed"
    assert statuses["model_available"] == "skipped"
    assert statuses["cold_inference_via_api"] == "skipped"
    assert statuses["ollama_unavailable_handling"] == "passed"
    assert not report.verified
    assert "NOT VERIFIED" in render_markdown(report)


def test_benchmark_flags_missing_model() -> None:
    report = asyncio.run(
        run_benchmark(
            make_settings(),
            ollama_transport=httpx.MockTransport(FakeOllama(installed=False)),
            unavailable_transport=httpx.MockTransport(connect_refused),
        )
    )
    model = next(c for c in report.checks if c.name == "model_available")
    assert model.status == "failed"
    assert "ollama pull qwen3:4b" in model.detail
    assert not report.verified


# ------------------------------------------------------ container startup resilience


def test_chat_retries_connection_failures_until_ollama_is_up() -> None:
    attempts = {"count": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, json={"message": {"content": "up now"}, "done": True})

    config = make_settings().model_copy(update={"ollama_connect_retries": 2, "ollama_retry_backoff_seconds": 0})
    result = asyncio.run(OllamaService(config, transport=httpx.MockTransport(flaky)).chat("hi"))
    assert result.content == "up now"
    assert attempts["count"] == 3


def test_chat_gives_up_after_configured_retries() -> None:
    attempts = {"count": 0}

    def down(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        raise httpx.ConnectError("connection refused", request=request)

    config = make_settings().model_copy(update={"ollama_connect_retries": 1, "ollama_retry_backoff_seconds": 0})
    with pytest.raises(OllamaUnavailableError):
        asyncio.run(OllamaService(config, transport=httpx.MockTransport(down)).chat("hi"))
    assert attempts["count"] == 2


def test_read_timeouts_are_not_retried() -> None:
    attempts = {"count": 0}

    def slow(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        raise httpx.ReadTimeout("timed out", request=request)

    config = make_settings().model_copy(update={"ollama_connect_retries": 3, "ollama_retry_backoff_seconds": 0})
    with pytest.raises(OllamaTimeoutError):
        asyncio.run(OllamaService(config, transport=httpx.MockTransport(slow)).chat("hi"))
    assert attempts["count"] == 1


def test_startup_probe_reports_without_raising() -> None:
    from app.api.main import probe_ollama

    down = OllamaService(make_settings(), transport=httpx.MockTransport(connect_refused))

    async def no_wait(attempts: int = 10, delay_seconds: float = 3.0):
        return await OllamaService.wait_until_available(down, attempts=2, delay_seconds=0)

    down.wait_until_available = no_wait  # type: ignore[method-assign]
    assert asyncio.run(probe_ollama(down)) is None
    up = OllamaService(make_settings(), transport=httpx.MockTransport(FakeOllama()))
    assert asyncio.run(probe_ollama(up))["model_installed"] is True


def test_dashboard_api_url_is_configurable() -> None:
    native = Settings(_env_file=None, host="127.0.0.1", api_port=8000, api_base_url="")
    docker = Settings(_env_file=None, host="0.0.0.0", api_base_url="http://api:8000/")
    assert native.resolved_api_base_url == "http://127.0.0.1:8000"
    assert docker.resolved_api_base_url == "http://api:8000"
