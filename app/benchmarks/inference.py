"""Live inference validation and benchmarking for the Ollama integration.

Run against a real Ollama install:

    python -m app.benchmarks.inference

The benchmark starts the FastAPI application in a uvicorn subprocess (with an isolated,
temporary data directory), sends real inference requests through its HTTP endpoints, and
writes Markdown and JSON reports to ``data/benchmarks``. A health endpoint responding is
never treated as proof of inference: every inference check requires generated content.

Exit code 0 means every check passed; 1 means at least one check failed or was skipped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from app.core.config import Settings, settings as default_settings
from app.services.llm_service import OllamaError, OllamaService

GENERATE_PROMPT = (
    "In exactly two sentences, explain what an automated job-matching system does."
)

MATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "match_score": {"type": "integer", "minimum": 0, "maximum": 100},
        "recommendation": {"type": "string", "enum": ["apply", "review", "skip"]},
        "matched_skills": {"type": "array", "items": {"type": "string"}},
        "missing_skills": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": ["match_score", "recommendation", "matched_skills", "missing_skills", "summary"],
}

JSON_PROMPT = (
    "Evaluate this candidate for the job and respond only with JSON.\n"
    "Job: Senior Backend Engineer. Requires Python, FastAPI, PostgreSQL, Kubernetes, AWS.\n"
    "Candidate: 7 years of Python, 3 years FastAPI, PostgreSQL and Docker experience, "
    "no Kubernetes, some GCP."
)


# --------------------------------------------------------------------------- results


@dataclass
class CheckResult:
    name: str
    status: str  # "passed" | "failed" | "skipped"
    detail: str
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "passed"


@dataclass
class BenchmarkReport:
    started_at: str
    finished_at: str
    environment: dict[str, Any]
    checks: list[CheckResult]

    @property
    def verified(self) -> bool:
        return bool(self.checks) and all(check.passed for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "verified": self.verified,
            "environment": self.environment,
            "checks": [asdict(check) for check in self.checks],
        }


# --------------------------------------------------------------------- statistics


def latency_stats(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {}
    ordered = sorted(values_ms)
    return {
        "count": len(ordered),
        "min_ms": round(ordered[0], 1),
        "mean_ms": round(statistics.fmean(ordered), 1),
        "median_ms": round(statistics.median(ordered), 1),
        "max_ms": round(ordered[-1], 1),
        "stdev_ms": round(statistics.stdev(ordered), 1) if len(ordered) > 1 else 0.0,
    }


def validate_against_schema(value: Any, schema: dict[str, Any]) -> list[str]:
    """Minimal JSON-schema validation covering the keywords used by our prompts."""
    errors: list[str] = []
    expected = schema.get("type")
    type_map = {
        "object": dict,
        "array": list,
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
    }
    if expected in type_map:
        python_type = type_map[expected]
        is_bool = isinstance(value, bool)
        if not isinstance(value, python_type) or (is_bool and expected in {"integer", "number"}):
            return [f"expected {expected}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{value!r} not in {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{value} > maximum {schema['maximum']}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"missing required key '{key}'")
        for key, sub_schema in schema.get("properties", {}).items():
            if key in value:
                errors.extend(f"{key}: {err}" for err in validate_against_schema(value[key], sub_schema))
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            errors.extend(f"[{index}]: {err}" for err in validate_against_schema(item, schema["items"]))
    return errors


# ------------------------------------------------------------------ resource sampling


class ResourceSampler:
    """Samples Ollama process CPU/RSS and system-wide CPU/memory in a background thread.

    CPU percentages are normalised to the whole machine (100% = every logical core busy).
    """

    def __init__(self, interval_seconds: float = 0.5) -> None:
        import psutil  # optional dev dependency; imported lazily

        self._psutil = psutil
        self._interval = interval_seconds
        self._cpu_count = psutil.cpu_count() or 1
        self._processes: dict[int, Any] = {}
        self._samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _ollama_processes(self) -> list[Any]:
        """The Ollama server plus its model runners (e.g. ``llama-server.exe``)."""
        found: dict[int, Any] = {}
        for proc in self._psutil.process_iter(["name"]):
            name = (proc.info.get("name") or "").lower()
            if name.startswith("ollama") or "llama-server" in name or "llama_server" in name:
                found[proc.pid] = proc
                try:
                    for child in proc.children(recursive=True):
                        found.setdefault(child.pid, child)
                except self._psutil.Error:
                    pass
        seen = set(found)
        for pid, proc in found.items():
            if pid not in self._processes:
                self._processes[pid] = proc
                try:
                    proc.cpu_percent(None)  # prime the per-process counter
                except self._psutil.Error:
                    pass
        for pid in list(self._processes):
            if pid not in seen:
                del self._processes[pid]
        return list(self._processes.values())

    def _sample(self) -> None:
        cpu = 0.0
        rss = 0
        for proc in self._ollama_processes():
            try:
                cpu += proc.cpu_percent(None)
                rss += proc.memory_info().rss
            except self._psutil.Error:
                continue
        memory = self._psutil.virtual_memory()
        self._samples.append(
            {
                "ollama_cpu_percent": cpu / self._cpu_count,
                "ollama_rss_mb": rss / 1_048_576,
                "system_cpu_percent": self._psutil.cpu_percent(None),
                "system_memory_used_mb": (memory.total - memory.available) / 1_048_576,
                "system_memory_percent": memory.percent,
            }
        )

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._sample()

    def start(self) -> None:
        self._samples.clear()
        self._stop.clear()
        self._ollama_processes()
        self._psutil.cpu_percent(None)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._sample()
        return summarise_samples(self._samples)


def summarise_samples(samples: list[dict[str, float]]) -> dict[str, Any]:
    if not samples:
        return {}

    def column(key: str) -> list[float]:
        return [sample[key] for sample in samples]

    return {
        "samples": len(samples),
        "ollama_cpu_percent_mean": round(statistics.fmean(column("ollama_cpu_percent")), 1),
        "ollama_cpu_percent_peak": round(max(column("ollama_cpu_percent")), 1),
        "ollama_rss_mb_peak": round(max(column("ollama_rss_mb")), 1),
        "system_cpu_percent_mean": round(statistics.fmean(column("system_cpu_percent")), 1),
        "system_cpu_percent_peak": round(max(column("system_cpu_percent")), 1),
        "system_memory_used_mb_peak": round(max(column("system_memory_used_mb")), 1),
        "system_memory_percent_peak": round(max(column("system_memory_percent")), 1),
    }


@asynccontextmanager
async def measured(sampler: ResourceSampler | None, sink: dict[str, Any]) -> AsyncIterator[None]:
    if sampler is not None:
        sampler.start()
    try:
        yield
    finally:
        if sampler is not None:
            sink["resources"] = sampler.stop()


# ------------------------------------------------------------------- API server


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ApiServer:
    """Runs ``app.api.main:app`` in a uvicorn subprocess with an isolated data directory."""

    def __init__(self, config: Settings) -> None:
        self.config = config
        self.port = free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._process: subprocess.Popen[bytes] | None = None
        self._data_dir: tempfile.TemporaryDirectory[str] | None = None

    def start(self, timeout_seconds: float = 60) -> None:
        self._data_dir = tempfile.TemporaryDirectory(prefix="job_hunter_bench_")
        env = {
            **os.environ,
            "DATA_DIR": self._data_dir.name,
            "DATABASE_URL": "",
            "OLLAMA_BASE_URL": self.config.ollama_base_url,
            "OLLAMA_MODEL": self.config.ollama_model,
        }
        self._process = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn", "app.api.main:app",
                "--host", "127.0.0.1", "--port", str(self.port), "--log-level", "warning",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                stderr = self._process.stderr.read().decode(errors="replace") if self._process.stderr else ""
                raise RuntimeError(f"API server exited during startup: {stderr[-2000:]}")
            try:
                if httpx.get(f"{self.base_url}/api/status", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        self.stop()
        raise RuntimeError(f"API server did not become ready within {timeout_seconds}s")

    def stop(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None
        if self._data_dir is not None:
            self._data_dir.cleanup()
            self._data_dir = None

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, timeout=900)


# ----------------------------------------------------------------------- checks


async def _timed_post(client: httpx.AsyncClient, path: str, body: dict[str, Any]) -> tuple[httpx.Response, float]:
    started = time.perf_counter()
    response = await client.post(path, json=body)
    return response, (time.perf_counter() - started) * 1000


def _inference_ok(response: httpx.Response, key: str) -> tuple[bool, str]:
    if response.status_code != 200:
        return False, f"HTTP {response.status_code}: {response.text[:300]}"
    payload = response.json()
    value = payload.get(key)
    if key == "content" and (not isinstance(value, str) or not value.strip()):
        return False, "API returned 200 but no generated content"
    if key == "content" and ("<think>" in value or "</think>" in value):
        return False, "Model reasoning leaked into the API response"
    if key == "data" and not isinstance(value, dict):
        return False, "API returned 200 but no JSON object"
    return True, ""


async def check_connectivity(service: OllamaService) -> CheckResult:
    try:
        version = await service.version()
    except OllamaError as exc:
        return CheckResult("ollama_connectivity", "failed", str(exc))
    return CheckResult(
        "ollama_connectivity", "passed", f"Ollama {version} reachable at {service.config.ollama_base_url}",
        {"version": version, "base_url": service.config.ollama_base_url},
    )


async def check_model(service: OllamaService) -> CheckResult:
    try:
        health = await service.health()
    except OllamaError as exc:
        return CheckResult("model_available", "failed", str(exc))
    model = service.config.ollama_model
    if not health["model_installed"]:
        return CheckResult(
            "model_available", "failed",
            f"'{model}' is not installed (installed: {health['installed_models'] or 'none'}). "
            f"Run: ollama pull {model}",
            health,
        )
    return CheckResult("model_available", "passed", f"'{model}' is installed", health)


async def check_cold_inference(service: OllamaService, client: httpx.AsyncClient, sampler: ResourceSampler | None) -> CheckResult:
    data: dict[str, Any] = {}
    try:
        await service.unload()
        data["unloaded_before_request"] = True
    except OllamaError as exc:
        data["unloaded_before_request"] = False
        data["unload_error"] = str(exc)
    async with measured(sampler, data):
        response, elapsed = await _timed_post(client, "/api/llm/generate", {"prompt": GENERATE_PROMPT})
    ok, reason = _inference_ok(response, "content")
    data["client_latency_ms"] = round(elapsed, 1)
    if not ok:
        return CheckResult("cold_inference_via_api", "failed", reason, data)
    payload = response.json()
    data.update(metrics=payload["metrics"], api_elapsed_ms=payload["api_elapsed_ms"], content=payload["content"])
    load_ms = payload["metrics"].get("load_ms")
    return CheckResult(
        "cold_inference_via_api", "passed",
        f"Generated {payload['metrics'].get('completion_tokens')} tokens; "
        f"model load {load_ms} ms; end-to-end {elapsed:.0f} ms",
        data,
    )


async def check_cpu_only(service: OllamaService, client: httpx.AsyncClient, cold: CheckResult | None) -> CheckResult:
    response = await client.get("/api/llm/runtime")
    if response.status_code != 200:
        return CheckResult("cpu_only_inference", "failed", f"HTTP {response.status_code}: {response.text[:300]}")
    runtime = response.json()
    data: dict[str, Any] = {"runtime": runtime, "requested_num_gpu": 0}
    if not runtime.get("loaded"):
        return CheckResult(
            "cpu_only_inference", "failed",
            "Model not resident after inference; cannot read Ollama's processor placement", data,
        )
    resources = (cold.data.get("resources") if cold else None) or {}
    if resources:
        data["ollama_cpu_percent_peak_during_inference"] = resources.get("ollama_cpu_percent_peak")
    if runtime.get("cpu_only"):
        model = next(m for m in runtime["running_models"] if m["name"] == runtime["model"])
        return CheckResult(
            "cpu_only_inference", "passed",
            f"Ollama reports size_vram=0 (100% CPU) for {runtime['model']}; "
            f"resident size {model['size_bytes'] / 1_048_576:.0f} MB",
            data,
        )
    return CheckResult("cpu_only_inference", "failed", "Ollama reports part of the model in GPU memory", data)


async def check_structured_json(client: httpx.AsyncClient, sampler: ResourceSampler | None) -> CheckResult:
    data: dict[str, Any] = {}
    async with measured(sampler, data):
        response, elapsed = await _timed_post(
            client, "/api/llm/generate-json", {"prompt": JSON_PROMPT, "schema": MATCH_SCHEMA},
        )
    ok, reason = _inference_ok(response, "data")
    data["client_latency_ms"] = round(elapsed, 1)
    if not ok:
        return CheckResult("structured_json_output", "failed", reason, data)
    payload = response.json()
    errors = validate_against_schema(payload["data"], MATCH_SCHEMA)
    data.update(output=payload["data"], metrics=payload["metrics"], schema_errors=errors)
    if errors:
        return CheckResult("structured_json_output", "failed", f"Schema violations: {errors}", data)
    return CheckResult(
        "structured_json_output", "passed",
        f"Valid schema-conformant object in {elapsed:.0f} ms "
        f"(score={payload['data']['match_score']}, recommendation={payload['data']['recommendation']})",
        data,
    )


async def check_repeated(client: httpx.AsyncClient, sampler: ResourceSampler | None, repeats: int) -> CheckResult:
    data: dict[str, Any] = {"requests": repeats}
    latencies: list[float] = []
    speeds: list[float] = []
    load_times: list[float] = []
    failures: list[str] = []
    async with measured(sampler, data):
        for _ in range(repeats):
            response, elapsed = await _timed_post(client, "/api/llm/generate", {"prompt": GENERATE_PROMPT})
            ok, reason = _inference_ok(response, "content")
            if not ok:
                failures.append(reason)
                continue
            metrics = response.json()["metrics"]
            latencies.append(elapsed)
            if metrics.get("completion_tokens_per_second"):
                speeds.append(metrics["completion_tokens_per_second"])
            if metrics.get("load_ms") is not None:
                load_times.append(metrics["load_ms"])
    data.update(
        latency=latency_stats(latencies),
        completion_tokens_per_second_mean=round(statistics.fmean(speeds), 2) if speeds else None,
        warm_load_ms_max=max(load_times) if load_times else None,
        failures=failures,
    )
    if failures:
        return CheckResult("repeated_requests", "failed", f"{len(failures)}/{repeats} failed: {failures[0]}", data)
    return CheckResult(
        "repeated_requests", "passed",
        f"{repeats}/{repeats} succeeded; mean {data['latency']['mean_ms']:.0f} ms, "
        f"{data['completion_tokens_per_second_mean']} tok/s",
        data,
    )


async def check_concurrent(client: httpx.AsyncClient, sampler: ResourceSampler | None, concurrency: int) -> CheckResult:
    data: dict[str, Any] = {"concurrency": concurrency}

    async def one(index: int) -> tuple[int, httpx.Response | None, float, str]:
        try:
            response, elapsed = await _timed_post(
                client, "/api/llm/generate", {"prompt": f"{GENERATE_PROMPT} (request {index})"},
            )
            return index, response, elapsed, ""
        except httpx.HTTPError as exc:
            return index, None, 0.0, f"{type(exc).__name__}: {exc}"

    async with measured(sampler, data):
        started = time.perf_counter()
        results = await asyncio.gather(*(one(i) for i in range(concurrency)))
        wall_ms = (time.perf_counter() - started) * 1000
    failures = []
    latencies = []
    for _, response, elapsed, error in results:
        if response is None:
            failures.append(error)
            continue
        ok, reason = _inference_ok(response, "content")
        if ok:
            latencies.append(elapsed)
        else:
            failures.append(reason)
    data.update(wall_ms=round(wall_ms, 1), latency=latency_stats(latencies), failures=failures)
    if failures:
        return CheckResult("concurrent_requests", "failed", f"{len(failures)}/{concurrency} failed: {failures[0]}", data)
    return CheckResult(
        "concurrent_requests", "passed",
        f"{concurrency}/{concurrency} succeeded; wall {wall_ms:.0f} ms, "
        f"slowest request {data['latency']['max_ms']:.0f} ms",
        data,
    )


async def check_unavailable_handling(config: Settings, transport: httpx.AsyncBaseTransport | None = None) -> CheckResult:
    """Points the real FastAPI app at an Ollama URL with nothing listening and checks it degrades cleanly."""
    from app.api.main import app, get_llm_service

    dead_config = config.model_copy(
        update={"ollama_base_url": f"http://127.0.0.1:{free_port()}", "ollama_request_timeout_seconds": 10}
    )
    app.dependency_overrides[get_llm_service] = lambda: OllamaService(dead_config, transport=transport)
    data: dict[str, Any] = {"ollama_base_url": dead_config.ollama_base_url}
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://app") as client:
            status = await client.get("/api/llm/status")
            generate = await client.post("/api/llm/generate", json={"prompt": "hello"})
            generate_json = await client.post(
                "/api/llm/generate-json", json={"prompt": "hello", "schema": MATCH_SCHEMA},
            )
    finally:
        app.dependency_overrides.pop(get_llm_service, None)
    data.update(
        status_code=status.status_code,
        status_available=status.json().get("available"),
        generate_status_code=generate.status_code,
        generate_detail=generate.json().get("detail"),
        generate_json_status_code=generate_json.status_code,
    )
    problems = []
    if status.status_code != 200 or status.json().get("available") is not False:
        problems.append("/api/llm/status did not report available=false")
    if generate.status_code != 503:
        problems.append(f"/api/llm/generate returned {generate.status_code}, expected 503")
    if generate_json.status_code != 503:
        problems.append(f"/api/llm/generate-json returned {generate_json.status_code}, expected 503")
    if problems:
        return CheckResult("ollama_unavailable_handling", "failed", "; ".join(problems), data)
    return CheckResult(
        "ollama_unavailable_handling", "passed",
        "Status reports available=false; inference endpoints return 503 with a clear error", data,
    )


# ------------------------------------------------------------------------- runner


def environment_info(config: Settings) -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "model": config.ollama_model,
        "ollama_base_url": config.ollama_base_url,
        "num_ctx": config.ollama_context_length,
        "num_predict": config.ollama_max_tokens,
        "temperature": config.ollama_temperature,
        "requested_num_gpu": 0,
        "ollama_num_parallel_env": os.environ.get("OLLAMA_NUM_PARALLEL"),
    }
    try:
        import psutil

        info.update(
            physical_cores=psutil.cpu_count(logical=False),
            logical_cores=psutil.cpu_count(),
            total_memory_gb=round(psutil.virtual_memory().total / 1_073_741_824, 1),
        )
    except ImportError:
        info["psutil"] = "not installed; resource metrics unavailable"
    return info


def _skipped(names: list[str], reason: str) -> list[CheckResult]:
    return [CheckResult(name, "skipped", reason) for name in names]


INFERENCE_CHECKS = [
    "cold_inference_via_api",
    "cpu_only_inference",
    "structured_json_output",
    "repeated_requests",
    "concurrent_requests",
]


async def run_benchmark(
    config: Settings = default_settings,
    *,
    repeats: int = 3,
    concurrency: int = 3,
    api_client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ollama_transport: httpx.AsyncBaseTransport | None = None,
    unavailable_transport: httpx.AsyncBaseTransport | None = None,
    sampler: ResourceSampler | None = None,
) -> BenchmarkReport:
    """Run every check. ``api_client_factory`` defaults to a real uvicorn subprocess."""
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    service = OllamaService(config, transport=ollama_transport)
    checks: list[CheckResult] = []

    connectivity = await check_connectivity(service)
    checks.append(connectivity)
    if connectivity.passed:
        model = await check_model(service)
        checks.append(model)
    else:
        model = None
        checks.extend(_skipped(["model_available"], "Ollama is not reachable"))

    if model is not None and model.passed:
        server: ApiServer | None = None
        if api_client_factory is None:
            server = ApiServer(config)
            server.start()
            api_client_factory = server.client
        try:
            async with api_client_factory() as client:
                cold = await check_cold_inference(service, client, sampler)
                checks.append(cold)
                if cold.passed:
                    checks.append(await check_cpu_only(service, client, cold))
                    checks.append(await check_structured_json(client, sampler))
                    checks.append(await check_repeated(client, sampler, repeats))
                    checks.append(await check_concurrent(client, sampler, concurrency))
                else:
                    checks.extend(_skipped(INFERENCE_CHECKS[1:], "Cold inference failed"))
        finally:
            if server is not None:
                server.stop()
    else:
        checks.extend(_skipped(INFERENCE_CHECKS, "Ollama or the model is unavailable"))

    checks.append(await check_unavailable_handling(config, unavailable_transport))
    return BenchmarkReport(
        started_at=started_at,
        finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        environment=environment_info(config),
        checks=checks,
    )


# ------------------------------------------------------------------------- report


def _fmt(value: Any, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value}{suffix}"


def render_markdown(report: BenchmarkReport) -> str:
    env = report.environment
    by_name = {check.name: check for check in report.checks}
    icon = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}
    lines = [
        "# Inference Validation Report",
        "",
        f"- **Result:** {'VERIFIED' if report.verified else 'NOT VERIFIED'}",
        f"- **Run:** {report.started_at} to {report.finished_at}",
        f"- **Model:** `{env['model']}` at {env['ollama_base_url']}",
        f"- **Host:** {env.get('processor') or env['platform']}; "
        f"{_fmt(env.get('physical_cores'))} cores / {_fmt(env.get('logical_cores'))} threads; "
        f"{_fmt(env.get('total_memory_gb'), ' GB')} RAM",
        f"- **Options:** num_ctx={env['num_ctx']}, num_predict={env['num_predict']}, "
        f"temperature={env['temperature']}, num_gpu={env['requested_num_gpu']}",
        "",
        "## Checks",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for check in report.checks:
        detail = check.detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {check.name} | {icon[check.status]} | {detail} |")

    cold = by_name.get("cold_inference_via_api")
    if cold and cold.passed:
        metrics = cold.data["metrics"]
        lines += [
            "",
            "## Cold start (model unloaded first)",
            "",
            f"- Model load time (Ollama `load_duration`): **{_fmt(metrics.get('load_ms'), ' ms')}**",
            f"- End-to-end latency through FastAPI: **{_fmt(cold.data.get('client_latency_ms'), ' ms')}**",
            f"- Prompt processing: {_fmt(metrics.get('prompt_tokens'))} tokens in "
            f"{_fmt(metrics.get('prompt_eval_ms'), ' ms')} ({_fmt(metrics.get('prompt_tokens_per_second'), ' tok/s')})",
            f"- Generation: {_fmt(metrics.get('completion_tokens'))} tokens in "
            f"{_fmt(metrics.get('eval_ms'), ' ms')} (**{_fmt(metrics.get('completion_tokens_per_second'), ' tok/s')}**)",
            f"- Reasoning stripped from answer: {metrics.get('reasoning_chars_stripped', 0)} characters "
            f"(answer returned to caller: {len(cold.data.get('content', ''))} characters)",
        ]

    rows = []
    for name, label in [
        ("cold_inference_via_api", "Cold inference"),
        ("structured_json_output", "Structured JSON"),
        ("repeated_requests", "Repeated (sequential)"),
        ("concurrent_requests", "Concurrent"),
    ]:
        check = by_name.get(name)
        resources = check.data.get("resources") if check else None
        if resources:
            rows.append(
                f"| {label} | {resources['ollama_cpu_percent_mean']}% / {resources['ollama_cpu_percent_peak']}% "
                f"| {resources['ollama_rss_mb_peak']} MB | {resources['system_cpu_percent_peak']}% "
                f"| {resources['system_memory_used_mb_peak']} MB ({resources['system_memory_percent_peak']}%) |"
            )
    if rows:
        lines += [
            "",
            "## Resource usage",
            "",
            "CPU % is of the whole machine (100% = all logical cores).",
            "",
            "| Phase | Ollama CPU mean / peak | Ollama RSS peak | System CPU peak | System RAM peak |",
            "|---|---|---|---|---|",
            *rows,
        ]

    repeated = by_name.get("repeated_requests")
    concurrent = by_name.get("concurrent_requests")
    if (repeated and repeated.passed) or (concurrent and concurrent.passed):
        lines += ["", "## Warm latency", "", "| Scenario | n | min | median | mean | max | notes |", "|---|---|---|---|---|---|---|"]
        if repeated and repeated.passed:
            lat = repeated.data["latency"]
            lines.append(
                f"| Sequential | {lat['count']} | {lat['min_ms']} | {lat['median_ms']} | {lat['mean_ms']} | {lat['max_ms']} "
                f"| {_fmt(repeated.data['completion_tokens_per_second_mean'], ' tok/s')}; max reload {_fmt(repeated.data['warm_load_ms_max'], ' ms')} |"
            )
        if concurrent and concurrent.passed:
            lat = concurrent.data["latency"]
            lines.append(
                f"| Concurrent x{concurrent.data['concurrency']} | {lat['count']} | {lat['min_ms']} | {lat['median_ms']} "
                f"| {lat['mean_ms']} | {lat['max_ms']} | wall {concurrent.data['wall_ms']} ms |"
            )
        lines.append("")
        lines.append("All latencies in ms, measured by the client through the FastAPI HTTP API.")

    structured = by_name.get("structured_json_output")
    if structured and structured.data.get("output") is not None:
        lines += ["", "## Structured JSON sample", "", "```json", json.dumps(structured.data["output"], indent=2), "```"]
    return "\n".join(lines) + "\n"


def write_report(report: BenchmarkReport, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"inference_{stamp}.json"
    md_path = output_dir / f"inference_{stamp}.md"
    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return md_path, json_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and benchmark local Ollama inference")
    parser.add_argument("--repeats", type=int, default=3, help="sequential warm requests")
    parser.add_argument("--concurrency", type=int, default=3, help="simultaneous requests")
    parser.add_argument("--output-dir", type=Path, default=default_settings.data_dir / "benchmarks")
    parser.add_argument("--no-resources", action="store_true", help="skip psutil resource sampling")
    args = parser.parse_args(argv)

    sampler = None
    if not args.no_resources:
        try:
            sampler = ResourceSampler()
        except ImportError:
            print("psutil not installed; resource metrics disabled (pip install -r requirements-dev.txt)")

    report = asyncio.run(
        run_benchmark(default_settings, repeats=args.repeats, concurrency=args.concurrency, sampler=sampler)
    )
    md_path, json_path = write_report(report, args.output_dir)
    print(render_markdown(report))
    print(f"Report: {md_path}\nRaw data: {json_path}")
    return 0 if report.verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
