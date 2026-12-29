import asyncio
import json

import httpx

from app.core.config import Settings
from app.services.llm_service import OllamaError, OllamaService


def make_settings() -> Settings:
    return Settings(
        _env_file=None,
        ollama_base_url="http://ollama.test",
        ollama_model="qwen3:4b",
        ollama_context_length=2048,
        ollama_max_tokens=128,
        ollama_temperature=0,
    )


def test_ollama_health_reports_model_availability() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})

    service = OllamaService(make_settings(), transport=httpx.MockTransport(handler))
    result = asyncio.run(service.health())
    assert result["available"]
    assert result["model_installed"]
    assert result["inference_device"] == "cpu"


def test_chat_request_enforces_cpu_and_configured_limits() -> None:
    request_payload = {}

    def handler(request: httpx.Request) -> httpx.Response:
        request_payload.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "Qwen response"}})

    service = OllamaService(make_settings(), transport=httpx.MockTransport(handler))
    result = asyncio.run(service.generate("Evaluate this task"))
    assert result == "Qwen response"
    assert request_payload["model"] == "qwen3:4b"
    assert request_payload["options"]["num_gpu"] == 0
    assert request_payload["options"]["num_ctx"] == 2048
    assert request_payload["options"]["num_predict"] == 128
    assert request_payload["options"]["temperature"] == 0


def test_json_generation_uses_schema_and_parses_object() -> None:
    request_payload = {}
    schema = {"type": "object", "properties": {"score": {"type": "integer"}}}

    def handler(request: httpx.Request) -> httpx.Response:
        request_payload.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"score": 82}'}})

    service = OllamaService(make_settings(), transport=httpx.MockTransport(handler))
    result = asyncio.run(service.generate_json("Return a score", schema))
    assert result == {"score": 82}
    assert request_payload["format"] == schema


def test_ollama_failures_are_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="offline")

    service = OllamaService(make_settings(), transport=httpx.MockTransport(handler))
    try:
        asyncio.run(service.generate("Hello"))
    except OllamaError as exc:
        assert "generation failed" in str(exc)
    else:
        raise AssertionError("Expected OllamaError")
