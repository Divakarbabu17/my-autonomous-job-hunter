"""Compare locally installed Ollama models on this app's real AI workloads.

    python -m app.benchmarks.model_comparison qwen3:4b qwen3:4b-instruct-2507-q4_K_M qwen3:1.7b

For each model: one cold load, then N runs of (a) the match-explanation JSON task the agent
actually uses, and (b) a short free-text answer. Reports latency, tokens/s, whether each
answer passed the app's own validation (no invented skills, not truncated), and memory.
Writes data/benchmarks/models_<timestamp>.md. It never changes the configured model.
"""

import argparse
import asyncio
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from app.core.config import settings
from app.services.explanations import SYSTEM, ExplanationRejected, build_schema, validate
from app.services.llm_service import OllamaError, OllamaService

MATCHING = ["Go", "Kafka", "Kubernetes", "PostgreSQL", "Distributed Systems"]
MISSING = ["Rust", "Terraform"]
EXPLAIN_PROMPT = (
    "Write a 2-3 sentence summary of why this job does or does not suit the candidate, then list "
    "strengths and gaps chosen only from the allowed values.\n\n"
    "Job: Senior Platform Engineer at Example (Berlin, Germany)\n"
    "Deterministic score: 78/100, recommendation: Apply\n"
    f"Skills the job asks for that the resume contains: {', '.join(MATCHING)}\n"
    f"Skills the job asks for that the resume does not contain: {', '.join(MISSING)}\n"
    "Seniority: Good fit: senior role for a candidate with 11 years\n"
    "Experience: Requires 5+ years; you have 11\nLocation: Germany is in your selected countries (hybrid)\n"
    "Sponsorship: Posting states visa sponsorship is available\n"
)
TEXT_PROMPT = "In exactly two sentences, explain what a distributed job scheduler does."


async def run_model(model: str, runs: int) -> dict:
    config = settings.model_copy(update={"ollama_model": model, "ollama_connect_retries": 0})
    service = OllamaService(config)
    result: dict = {"model": model, "json": [], "text": [], "errors": []}
    try:
        await service.unload()
    except OllamaError:
        pass
    for index in range(runs):
        started = time.perf_counter()
        try:
            data, chat = await service.chat_json(EXPLAIN_PROMPT, build_schema(MATCHING, MISSING), SYSTEM)
            try:
                validate(data, MATCHING, MISSING)
                valid = True
            except ExplanationRejected:
                valid = False
            result["json"].append({
                "seconds": time.perf_counter() - started, "valid": valid,
                "tok_s": chat.metrics.completion_tokens_per_second, "load_ms": chat.metrics.load_ms,
                "tokens": chat.metrics.completion_tokens, "summary": data.get("summary", "")[:300],
            })
        except OllamaError as exc:
            result["errors"].append(f"json run {index + 1}: {exc}")
        started = time.perf_counter()
        try:
            chat = await service.chat(TEXT_PROMPT)
            result["text"].append({
                "seconds": time.perf_counter() - started, "tok_s": chat.metrics.completion_tokens_per_second,
                "tokens": chat.metrics.completion_tokens, "reasoning_chars": chat.metrics.reasoning_chars_stripped,
                "answer": chat.content[:300],
            })
        except OllamaError as exc:
            result["errors"].append(f"text run {index + 1}: {exc}")
    try:
        loaded = [m for m in await service.running_models() if m["name"] == model]
        result["resident_mb"] = round(loaded[0]["size_bytes"] / 1_048_576) if loaded else None
        result["cpu_only"] = loaded[0]["cpu_only"] if loaded else None
        await service.unload()
    except OllamaError:
        pass
    return result


def summarise(result: dict) -> dict:
    def mean(rows, key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return round(statistics.fmean(values), 1) if values else None

    warm_json = result["json"][1:] or result["json"]
    return {
        "model": result["model"],
        "cold_load_ms": result["json"][0]["load_ms"] if result["json"] else None,
        "json_seconds": mean(warm_json, "seconds"),
        "json_valid": f"{sum(r['valid'] for r in result['json'])}/{len(result['json'])}",
        "json_tok_s": mean(result["json"], "tok_s"),
        "text_seconds": mean(result["text"], "seconds"),
        "text_tokens": mean(result["text"], "tokens"),
        "text_reasoning_chars": mean(result["text"], "reasoning_chars"),
        "resident_mb": result.get("resident_mb"),
        "cpu_only": result.get("cpu_only"),
        "errors": len(result["errors"]),
    }


def render(results: list[dict], runs: int) -> str:
    rows = [summarise(r) for r in results]
    lines = [
        "# Model comparison", "", f"Run {datetime.now():%Y-%m-%d %H:%M}, {runs} runs per task, CPU only, "
        f"num_ctx={settings.ollama_context_length}, num_predict={settings.ollama_max_tokens}.", "",
        "| Model | Cold load | Explanation JSON (warm) | JSON valid | JSON tok/s | Free text | Text tokens | Reasoning chars | RAM | Errors |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['model']}` | {row['cold_load_ms']} ms | {row['json_seconds']} s | {row['json_valid']} | "
            f"{row['json_tok_s']} | {row['text_seconds']} s | {row['text_tokens']} | {row['text_reasoning_chars']} | "
            f"{row['resident_mb']} MB | {row['errors']} |"
        )
    lines += ["", "## Sample outputs", ""]
    for result in results:
        lines.append(f"### `{result['model']}`")
        if result["json"]:
            lines.append(f"- Explanation: {result['json'][-1]['summary']}")
        if result["text"]:
            lines.append(f"- Free text: {result['text'][-1]['answer']}")
        for error in result["errors"]:
            lines.append(f"- Error: {error}")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args(argv)
    results = [asyncio.run(run_model(model, args.runs)) for model in args.models]
    report = render(results, args.runs)
    out = settings.data_dir / "benchmarks" / f"models_{datetime.now():%Y%m%d_%H%M%S}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    (out.with_suffix(".json")).write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(report)
    print(f"\nReport: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
