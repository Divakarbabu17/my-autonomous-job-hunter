import asyncio
import json
import threading
from dataclasses import asdict, dataclass, replace
from typing import Any

import httpx

from app.core.config import Settings, settings

_NS_PER_MS = 1_000_000
_NS_PER_S = 1_000_000_000


class OllamaError(RuntimeError):
    """Any failure talking to Ollama or interpreting its response."""


class OllamaUnavailableError(OllamaError):
    """Ollama could not be reached (connection refused, DNS failure, timeout)."""


class OllamaModelNotFoundError(OllamaError):
    """Ollama is running but the configured model is not installed."""


class OllamaTimeoutError(OllamaError):
    """Ollama accepted the connection but did not answer within the request timeout."""


def strip_reasoning(content: str) -> tuple[str, int]:
    """Remove Qwen3-style reasoning that leaked into the answer.

    Thinking-only models (e.g. the current ``qwen3:4b`` tag) always reason first. With
    ``think=false`` Ollama does not separate that reasoning, so ``content`` arrives as
    ``<reasoning>...</think>

<answer>`` (the opening tag lives in the prompt template).
    Returns the answer and the number of reasoning characters removed.
    """
    marker = "</think>"
    if marker not in content:
        return content, 0
    head, _, answer = content.rpartition(marker)
    return answer, len(head) + len(marker)


_SLOTS_LOCK = threading.Lock()
_SLOTS: dict[int, threading.BoundedSemaphore] = {}


def inference_slots(limit: int) -> threading.BoundedSemaphore:
    """Process-wide queue: at most ``limit`` inferences reach Ollama at once.

    Shared by the API endpoints and the agent worker (both run in the API process), so
    background explanations and interactive requests never overload the CPU together.
    """
    with _SLOTS_LOCK:
        if limit not in _SLOTS:
            _SLOTS[limit] = threading.BoundedSemaphore(limit)
        return _SLOTS[limit]


async def _acquire_slot(slots: threading.BoundedSemaphore, timeout: float) -> bool:
    waiter = asyncio.ensure_future(asyncio.to_thread(slots.acquire, True, timeout))
    try:
        return await asyncio.shield(waiter)
    except asyncio.CancelledError:
        # The caller gave up while queued: release the slot if the thread still gets it.
        waiter.add_done_callback(
            lambda done: slots.release() if not done.cancelled() and done.result() else None
        )
        raise


@dataclass(frozen=True)
class InferenceMetrics:
    """Timing data reported by Ollama for a single non-streaming chat call.

    Ollama reports durations in nanoseconds; they are converted to milliseconds here.
    """

    total_ms: float | None = None
    load_ms: float | None = None
    prompt_eval_ms: float | None = None
    eval_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_tokens_per_second: float | None = None
    completion_tokens_per_second: float | None = None
    done_reason: str | None = None
    reasoning_chars_stripped: int = 0

    @classmethod
    def from_ollama(cls, payload: dict[str, Any]) -> "InferenceMetrics":
        def ms(key: str) -> float | None:
            value = payload.get(key)
            return round(value / _NS_PER_MS, 2) if isinstance(value, (int, float)) else None

        def rate(count_key: str, duration_key: str) -> float | None:
            count = payload.get(count_key)
            duration = payload.get(duration_key)
            if not isinstance(count, int) or not isinstance(duration, (int, float)) or duration <= 0:
                return None
            return round(count / (duration / _NS_PER_S), 2)

        prompt_tokens = payload.get("prompt_eval_count")
        completion_tokens = payload.get("eval_count")
        return cls(
            total_ms=ms("total_duration"),
            load_ms=ms("load_duration"),
            prompt_eval_ms=ms("prompt_eval_duration"),
            eval_ms=ms("eval_duration"),
            prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
            completion_tokens=completion_tokens if isinstance(completion_tokens, int) else None,
            prompt_tokens_per_second=rate("prompt_eval_count", "prompt_eval_duration"),
            completion_tokens_per_second=rate("eval_count", "eval_duration"),
            done_reason=payload.get("done_reason") if isinstance(payload.get("done_reason"), str) else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChatResult:
    content: str
    model: str
    metrics: InferenceMetrics


class OllamaService:
    def __init__(
        self,
        config: Settings = settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.transport = transport

    def _client(self, timeout: float | None = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.config.ollama_base_url.rstrip("/"),
            timeout=timeout if timeout is not None else self.config.ollama_request_timeout_seconds,
            transport=self.transport,
        )

    def _unavailable(self, exc: Exception) -> OllamaError:
        if isinstance(exc, httpx.TimeoutException) and not isinstance(exc, httpx.ConnectTimeout):
            return OllamaTimeoutError(
                f"Ollama at {self.config.ollama_base_url} did not respond within "
                f"{self.config.ollama_request_timeout_seconds}s ({type(exc).__name__}). "
                "The model may be busy with queued requests."
            )
        return OllamaUnavailableError(
            f"Ollama is unavailable at {self.config.ollama_base_url}: {type(exc).__name__}: {exc}"
        )

    async def version(self) -> str:
        try:
            async with self._client(timeout=10) as client:
                response = await client.get("/api/version")
                response.raise_for_status()
                payload = response.json()
        except (httpx.TransportError,) as exc:
            raise self._unavailable(exc) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(f"Ollama /api/version failed: {exc}") from exc
        version = payload.get("version") if isinstance(payload, dict) else None
        if not isinstance(version, str):
            raise OllamaError("Ollama returned an invalid /api/version response")
        return version

    async def health(self) -> dict[str, Any]:
        try:
            async with self._client(timeout=10) as client:
                response = await client.get("/api/tags")
                response.raise_for_status()
                payload = response.json()
        except httpx.TransportError as exc:
            raise self._unavailable(exc) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(f"Ollama is unavailable at {self.config.ollama_base_url}: {exc}") from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("models", []), list):
            raise OllamaError("Ollama returned an invalid /api/tags response")
        model_names = [
            str(model.get("name") or model.get("model") or "")
            for model in payload.get("models", [])
            if isinstance(model, dict)
        ]
        installed = self.config.ollama_model in model_names
        return {
            "available": True,
            "model": self.config.ollama_model,
            "model_installed": installed,
            "installed_models": model_names,
            # What we *request*. Whether Ollama honoured it is reported by running_models().
            "inference_device": "cpu",
        }

    async def running_models(self) -> list[dict[str, Any]]:
        """Models currently loaded in memory (``/api/ps``).

        Each entry includes ``size`` (total bytes) and ``size_vram`` (bytes offloaded to a
        GPU). ``size_vram == 0`` is Ollama's own confirmation that a model runs on CPU only.
        """
        try:
            async with self._client(timeout=10) as client:
                response = await client.get("/api/ps")
                response.raise_for_status()
                payload = response.json()
        except httpx.TransportError as exc:
            raise self._unavailable(exc) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(f"Ollama /api/ps failed: {exc}") from exc
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            raise OllamaError("Ollama returned an invalid /api/ps response")
        result = []
        for model in models:
            if not isinstance(model, dict):
                continue
            size = int(model.get("size") or 0)
            size_vram = int(model.get("size_vram") or 0)
            result.append(
                {
                    "name": str(model.get("name") or model.get("model") or ""),
                    "size_bytes": size,
                    "size_vram_bytes": size_vram,
                    "cpu_only": size_vram == 0,
                    "context_length": model.get("context_length"),
                    "expires_at": model.get("expires_at"),
                }
            )
        return result

    async def unload(self) -> None:
        """Evict the configured model from memory so the next call measures a cold load."""
        payload = {"model": self.config.ollama_model, "keep_alive": 0}
        try:
            async with self._client() as client:
                response = await client.post("/api/generate", json=payload)
                response.raise_for_status()
        except httpx.TransportError as exc:
            raise self._unavailable(exc) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama unload failed: {exc}") from exc

    def _chat_payload(
        self,
        prompt: str,
        system: str | None,
        schema: dict[str, Any] | None,
    ) -> dict[str, Any]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": self.config.ollama_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": self.config.ollama_keep_alive,
            "options": {
                "num_gpu": 0,
                "num_ctx": self.config.ollama_context_length,
                "num_predict": self.config.ollama_max_tokens,
                "temperature": self.config.ollama_temperature,
                "seed": 0,
            },
        }
        if schema is not None:
            payload["format"] = schema
        return payload

    async def _post_with_connect_retry(
        self,
        client: httpx.AsyncClient,
        path: str,
        payload: dict[str, Any],
    ) -> httpx.Response:
        """POST, retrying only when the connection itself fails.

        Covers Ollama still starting (e.g. when Docker comes up before the Windows host
        service). Read timeouts are not retried: the request reached Ollama and repeating
        it would queue duplicate CPU work.
        """
        attempts = self.config.ollama_connect_retries + 1
        for attempt in range(attempts):
            try:
                return await client.post(path, json=payload)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if attempt == attempts - 1:
                    raise
                await asyncio.sleep(self.config.ollama_retry_backoff_seconds * (2**attempt))
        raise AssertionError("unreachable")

    async def wait_until_available(self, attempts: int = 10, delay_seconds: float = 3.0) -> dict[str, Any] | None:
        """Poll ``/api/tags`` until Ollama answers. Returns its health, or None if it never did."""
        for attempt in range(attempts):
            try:
                return await self.health()
            except OllamaError:
                if attempt < attempts - 1:
                    await asyncio.sleep(delay_seconds)
        return None

    async def chat(
        self,
        prompt: str,
        system: str | None = None,
        schema: dict[str, Any] | None = None,
    ) -> ChatResult:
        if not prompt.strip():
            raise ValueError("Prompt must not be empty")
        payload = self._chat_payload(prompt, system, schema)
        label = "JSON generation" if schema is not None else "generation"
        slots = inference_slots(self.config.ollama_max_concurrency)
        if not await _acquire_slot(slots, self.config.ollama_queue_timeout_seconds):
            raise OllamaTimeoutError(
                f"AI queue is busy: no inference slot became free within "
                f"{self.config.ollama_queue_timeout_seconds:g}s (OLLAMA_MAX_CONCURRENCY="
                f"{self.config.ollama_max_concurrency})"
            )
        try:
            return await self._chat_unqueued(payload, label, schema)
        finally:
            slots.release()

    async def _chat_unqueued(
        self,
        payload: dict[str, Any],
        label: str,
        schema: dict[str, Any] | None,
    ) -> ChatResult:
        try:
            async with self._client() as client:
                response = await self._post_with_connect_retry(client, "/api/chat", payload)
                if response.status_code == 404:
                    raise OllamaModelNotFoundError(
                        f"Model '{self.config.ollama_model}' is not installed in Ollama. "
                        f"Run: ollama pull {self.config.ollama_model}"
                    )
                response.raise_for_status()
                result = response.json()
        except OllamaError:
            raise
        except httpx.TransportError as exc:
            raise self._unavailable(exc) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(f"Ollama {label} failed: {exc}") from exc

        content = result.get("message", {}).get("content") if isinstance(result, dict) else None
        if not isinstance(content, str):
            raise OllamaError(f"Ollama returned a malformed {label} response")
        metrics = InferenceMetrics.from_ollama(result)
        answer, stripped = strip_reasoning(content)
        if stripped:
            metrics = replace(metrics, reasoning_chars_stripped=stripped)
        if metrics.done_reason == "length":
            raise OllamaError(
                f"Ollama {label} was truncated at num_predict={self.config.ollama_max_tokens} "
                f"({metrics.completion_tokens} tokens, including any model reasoning). "
                "Increase OLLAMA_MAX_TOKENS or shorten the request."
            )
        if not answer.strip():
            kind = "JSON " if schema is not None else ""
            raise OllamaError(f"Ollama returned an empty or malformed {kind}response")
        return ChatResult(
            content=answer.strip(),
            model=str(result.get("model") or self.config.ollama_model),
            metrics=metrics,
        )

    async def generate(self, prompt: str, system: str | None = None) -> str:
        return (await self.chat(prompt, system)).content

    async def chat_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        system: str | None = None,
    ) -> tuple[dict[str, Any], ChatResult]:
        if not schema:
            raise ValueError("A JSON schema is required")
        result = await self.chat(prompt, system, schema)
        try:
            value = json.loads(result.content)
        except ValueError as exc:
            raise OllamaError(f"Ollama JSON generation failed: {exc}") from exc
        if not isinstance(value, dict):
            raise OllamaError("Ollama JSON response must be an object")
        return value, result

    async def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        system: str | None = None,
    ) -> dict[str, Any]:
        value, _ = await self.chat_json(prompt, schema, system)
        return value
