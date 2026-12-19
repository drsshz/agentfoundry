"""Measure configured Ollama streaming latency and bounded request concurrency."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, median
from time import perf_counter
from urllib.request import Request, urlopen

from agentfoundry.settings import Settings


def percentile(values: list[float], percentile_value: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] * (1 - fraction) + ordered[upper] * fraction, 3)


def benchmark(settings: Settings, role: str, prompt: str) -> dict[str, object]:
    coding = role == "code"
    model = settings.ollama_code_model if coding else settings.ollama_chat_model
    context = (
        settings.coding_context_tokens
        if coding
        else settings.ollama_context_tokens
    )
    limit = (
        settings.coding_max_generation_tokens
        if coding
        else settings.ollama_max_generation_tokens
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "options": {
            "temperature": 0,
            "num_thread": settings.ollama_num_threads,
            "num_ctx": context,
            "num_predict": limit,
        },
    }
    request = Request(
        settings.ollama_api_base_url + "/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    timestamps: list[float] = []
    final: dict[str, object] | None = None
    started = perf_counter()
    # The URL is the same configured local Ollama endpoint used by the app.
    with urlopen(  # nosec B310
        request, timeout=settings.ollama_timeout_seconds
    ) as response:
        for line in response:
            if not line.strip():
                continue
            item = json.loads(line)
            arrived = perf_counter()
            if item.get("error"):
                raise RuntimeError(str(item["error"]))
            if item.get("message", {}).get("content"):
                timestamps.append(arrived)
            if item.get("done"):
                final = item
                break
    elapsed = perf_counter() - started
    if final is None:
        raise RuntimeError("The streaming response ended without final metrics")

    metrics = final

    def count(name: str) -> int:
        value = metrics.get(name)
        return value if isinstance(value, int) else 0

    generated = count("eval_count")
    prompt_tokens = count("prompt_eval_count")
    decode = count("eval_duration") / 1e9
    prefill = count("prompt_eval_duration") / 1e9
    intervals = [(b - a) * 1000 for a, b in zip(timestamps, timestamps[1:])]
    return {
        "model": model,
        "role": role,
        "context_tokens": context,
        "output_limit": limit,
        "threads": settings.ollama_num_threads,
        "latency_s": round(elapsed, 4),
        "ttft_visible_ms": (
            round((timestamps[0] - started) * 1000, 3) if timestamps else None
        ),
        "inter_chunk_latency_median_ms": (
            round(median(intervals), 3) if intervals else None
        ),
        "inter_chunk_latency_p95_ms": percentile(intervals, 95),
        "inter_chunk_latency_p99_ms": percentile(intervals, 99),
        "inter_chunk_latency_max_ms": round(max(intervals), 3) if intervals else None,
        "inter_chunk_latency_samples": len(intervals),
        "content_chunks": len(timestamps),
        "prompt_tokens": prompt_tokens,
        "output_tokens": generated,
        "model_load_s": count("load_duration") / 1e9,
        "prefill_s": prefill,
        "decode_s": decode,
        "server_total_s": count("total_duration") / 1e9,
        "prefill_tokens_per_s": round(prompt_tokens / prefill, 3) if prefill else None,
        "decode_tokens_per_s": round(generated / decode, 3) if decode else None,
        "mean_decode_tpot_ms": (
            round(decode * 1000 / generated, 3) if generated and decode else None
        ),
        "effective_output_tokens_per_s": round(generated / elapsed, 3),
    }


def benchmark_concurrency(
    settings: Settings,
    role: str,
    prompt: str,
    request_count: int,
    concurrency_levels: list[int],
    generation_limit: int,
) -> list[dict[str, object]]:
    coding = role == "code"
    model = settings.ollama_code_model if coding else settings.ollama_chat_model
    context = (
        settings.coding_context_tokens
        if coding
        else settings.ollama_context_tokens
    )

    def request_one() -> dict[str, object]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_thread": settings.ollama_num_threads,
                "num_ctx": context,
                "num_predict": generation_limit,
            },
        }
        request = Request(
            settings.ollama_api_base_url + "/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = perf_counter()
        try:
            with urlopen(  # nosec B310
                request, timeout=settings.ollama_timeout_seconds
            ) as response:
                result = json.load(response)
            message = result.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            prompt_tokens = result.get("prompt_eval_count")
            output_tokens = result.get("eval_count")
            success = (
                result.get("done") is True
                and isinstance(content, str)
                and bool(content.strip())
                and isinstance(prompt_tokens, int)
                and isinstance(output_tokens, int)
                and output_tokens > 0
                and not result.get("error")
            )
            return {
                "success": success,
                "latency_s": perf_counter() - started,
                "prompt_tokens": prompt_tokens if isinstance(prompt_tokens, int) else 0,
                "output_tokens": output_tokens if isinstance(output_tokens, int) else 0,
                "error": "invalid_or_incomplete_response" if not success else None,
            }
        except Exception as error:
            return {
                "success": False,
                "latency_s": perf_counter() - started,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "error": type(error).__name__,
            }

    warmup = request_one()
    reports: list[dict[str, object]] = [
        {
            "kind": "warmup",
            "scope": "direct_ollama",
            "role": role,
            "model": model,
            "context_tokens": context,
            "generation_limit": generation_limit,
            "success": warmup["success"],
            "prompt_tokens": warmup["prompt_tokens"],
            "output_tokens": warmup["output_tokens"],
            "latency_s": round(float(warmup["latency_s"]), 4),
        }
    ]

    for concurrency in concurrency_levels:
        started = perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(request_one) for _ in range(request_count)]
            results = [future.result() for future in futures]
        wall_s = perf_counter() - started
        completed = [result for result in results if result["success"] is True]
        latencies = [float(result["latency_s"]) for result in completed]
        input_tokens = [int(result["prompt_tokens"]) for result in completed]
        output_tokens = [int(result["output_tokens"]) for result in completed]
        failures = len(results) - len(completed)
        reports.append(
            {
                "kind": "load",
                "scope": "direct_ollama",
                "role": role,
                "model": model,
                "requests": request_count,
                "completed": len(completed),
                "failed": failures,
                "all_requests_succeeded": failures == 0,
                "concurrency": concurrency,
                "context_tokens": context,
                "generation_limit": generation_limit,
                "prompt_tokens_min": min(input_tokens) if input_tokens else None,
                "prompt_tokens_max": max(input_tokens) if input_tokens else None,
                "prompt_tokens_mean": (
                    round(mean(input_tokens), 2) if input_tokens else None
                ),
                "output_tokens_min": min(output_tokens) if output_tokens else None,
                "output_tokens_max": max(output_tokens) if output_tokens else None,
                "output_tokens_mean": (
                    round(mean(output_tokens), 2) if output_tokens else None
                ),
                "wall_s": round(wall_s, 4),
                "requests_per_s": round(len(completed) / wall_s, 3),
                "latency_p50_ms": (
                    round(float(percentile(latencies, 50)) * 1000, 3)
                    if latencies
                    else None
                ),
                "latency_p95_ms": (
                    round(float(percentile(latencies, 95)) * 1000, 3)
                    if latencies
                    else None
                ),
                "latency_p99_ms": (
                    round(float(percentile(latencies, 99)) * 1000, 3)
                    if latencies
                    else None
                ),
                "threads_per_request": settings.ollama_num_threads,
                "ollama_parallelism": 1,
            }
        )
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("stream", "concurrency"), default="stream")
    parser.add_argument("--role", choices=("chat", "code"), default="chat")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--generation-limit", type=int, default=8)
    parser.add_argument("--prompt")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.requests < 1 or args.generation_limit < 1:
        parser.error("--requests and --generation-limit must be positive")
    if any(value < 1 for value in args.concurrency):
        parser.error("--concurrency values must be positive")
    if args.mode == "concurrency":
        prompt = args.prompt or "Reply with exactly the word OK."
        settings = Settings()
        for report in benchmark_concurrency(
            settings,
            args.role,
            prompt,
            args.requests,
            args.concurrency,
            args.generation_limit,
        ):
            print(json.dumps(report))
        return
    prompt = args.prompt or (
        "Write a Python function that adds two numbers and include a docstring."
        if args.role == "code"
        else "Explain pessimistic locking in three short sentences."
    )
    settings = Settings()
    for run in range(1, args.runs + 1):
        print(json.dumps({"run": run, **benchmark(settings, args.role, prompt)}))


if __name__ == "__main__":
    main()
