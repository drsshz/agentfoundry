import re
from math import isfinite
from time import perf_counter

import pytest

from agentfoundry.inference.decider import DeciderClient
from agentfoundry.inference.ollama import OllamaChatResult, OllamaClient
from agentfoundry.settings import Settings

pytestmark = [pytest.mark.integration, pytest.mark.model_integration]


def _report_chat(label: str, result: OllamaChatResult, elapsed: float) -> None:
    prompt_tokens = result.prompt_eval_count
    generated_tokens = result.eval_count
    evaluation_ns = result.eval_duration
    tokens_per_second = (
        generated_tokens * 1_000_000_000 / evaluation_ns
        if generated_tokens and evaluation_ns
        else None
    )
    print(
        f"{label}: elapsed={elapsed:.2f}s prompt_tokens={prompt_tokens} "
        f"generated_tokens={generated_tokens} tokens_per_second={tokens_per_second}"
    )


def test_required_ollama_tags_report_digests_sizes_and_quantization() -> None:
    settings = Settings()
    with OllamaClient(settings) as client:
        models = client.list_models()
    by_name = {model.name: model for model in models}
    required = {
        settings.ollama_chat_model,
        settings.ollama_embedding_model,
        settings.ollama_code_model,
    }
    assert required <= set(by_name)
    for name in sorted(required):
        model = by_name[name]
        assert model.digest is not None
        assert re.fullmatch(r"[0-9a-f]{64}", model.digest)
        assert model.size is not None and model.size > 0
        assert model.details.quantization_level
        print(
            f"model={name} size_bytes={model.size} digest={model.digest} "
            f"quantization={model.details.quantization_level}"
        )


def test_mistral_cold_and_warm_chat_inference() -> None:
    settings = Settings()
    with OllamaClient(settings) as client:
        cold_start = perf_counter()
        cold = client.chat(
            "Explain a local model in one short sentence.",
            model=settings.ollama_chat_model,
        )
        cold_elapsed = perf_counter() - cold_start
        assert cold.message.content.strip()
        _report_chat("mistral cold", cold, cold_elapsed)

        warm_start = perf_counter()
        warm = client.chat(
            "Reply with the single word ready.",
            model=settings.ollama_chat_model,
        )
        warm_elapsed = perf_counter() - warm_start
        assert warm.message.content.strip()
        _report_chat("mistral warm", warm, warm_elapsed)


def test_nomic_single_and_batch_embeddings() -> None:
    settings = Settings()
    inputs = ["AgentFoundry stores durable state.", "A second embedding input."]
    with OllamaClient(settings) as client:
        cold_start = perf_counter()
        first = client.embed(inputs[0])
        cold_elapsed = perf_counter() - cold_start
        batch_start = perf_counter()
        batch = client.embed_many(inputs)
        batch_elapsed = perf_counter() - batch_start
    assert len(first) == settings.embedding_dimensions
    assert len(batch) == len(inputs)
    assert all(
        len(vector) == settings.embedding_dimensions
        and all(isfinite(value) for value in vector)
        for vector in [first, *batch]
    )
    print(
        f"nomic single cold={cold_elapsed:.2f}s batch_warm={batch_elapsed:.2f}s "
        f"dimensions={len(first)} batch_count={len(batch)}"
    )


def test_qwen_coder_inference() -> None:
    settings = Settings()
    with OllamaClient(settings) as client:
        started = perf_counter()
        result = client.chat(
            "Write sum_values(values) to return sum(values).",
            model=settings.ollama_code_model,
            system="Return only Python code. Start with the function definition.",
        )
        elapsed = perf_counter() - started
    assert "def sum_values" in result.message.content
    _report_chat("qwen coder cold", result, elapsed)


def test_strands_decider_intent_choice() -> None:
    settings = Settings()
    with DeciderClient(settings) as client:
        started = perf_counter()
        decision = client.choose_intent("Write a Python function that sorts a list")
        elapsed = perf_counter() - started
    assert decision.category == "code"
    assert 0 <= decision.confidence <= 1
    assert set(decision.probabilities) == {"chat", "rag", "code"}
    print(
        f"decider first_request={elapsed:.2f}s category={decision.category} "
        f"confidence={decision.confidence:.4f} probabilities={decision.probabilities}"
    )
