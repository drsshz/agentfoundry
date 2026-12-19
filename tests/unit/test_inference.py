import asyncio
import json
from math import nan
from typing import cast

import httpx
import pytest
from pydantic import ValidationError

from agentfoundry.inference.decider import DeciderClient, IntentDecision
from agentfoundry.inference.errors import InferenceServiceError
from agentfoundry.inference.ollama import OllamaClient
from agentfoundry.settings import Settings


class SlowAsyncTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.1)
        return httpx.Response(200, json={"models": []}, request=request)


def make_client(
    handler: httpx.MockTransport,
    *,
    settings: Settings | None = None,
) -> httpx.Client:
    return httpx.Client(
        transport=handler,
        base_url="http://local.test",
    )


def test_ollama_list_verify_require_and_close() -> None:
    request_paths: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        request_paths.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "chat:v1",
                        "digest": "sha256:test",
                        "details": {
                            "families": ["llama"],
                            "context_length": 4096,
                            "quantization_level": "Q4_K_M",
                        },
                    }
                ]
            },
        )

    raw_http = make_client(httpx.MockTransport(handle))
    client = OllamaClient(Settings(), http_client=raw_http)
    client.verify_connection()
    models = client.list_models()
    assert [model.name for model in models] == ["chat:v1"]
    assert models[0].details.quantization_level == "Q4_K_M"
    assert models[0].details.context_length == 4096
    client.require_models({"chat:v1"})
    with pytest.raises(InferenceServiceError, match="missing required models"):
        client.require_models({"missing:v1"})
    client.close()
    assert not raw_http.is_closed
    assert request_paths == ["/api/tags"] * 4
    raw_http.close()


def test_ollama_model_inventory_validation_and_http_failures() -> None:
    def invalid(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": []})

    client = OllamaClient(Settings(), http_client=make_client(httpx.MockTransport(invalid)))
    with pytest.raises(InferenceServiceError, match="invalid model inventory"):
        client.list_models()

    def failed(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="private detail")

    client = OllamaClient(Settings(), http_client=make_client(httpx.MockTransport(failed)))
    with pytest.raises(InferenceServiceError, match="HTTPStatusError") as raised:
        client.verify_connection()
    assert "private detail" not in str(raised.value)


def test_ollama_connection_error_and_invalid_json_are_safe() -> None:
    def offline(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("private host detail")

    client = OllamaClient(Settings(), http_client=make_client(httpx.MockTransport(offline)))
    with pytest.raises(InferenceServiceError, match="ConnectError") as raised:
        client.verify_connection()
    assert "private host detail" not in str(raised.value)

    def invalid_json(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json")

    client = OllamaClient(Settings(), http_client=make_client(httpx.MockTransport(invalid_json)))
    with pytest.raises(InferenceServiceError, match="JSONDecodeError"):
        client.list_models()


def test_ollama_pull_and_chat_build_expected_requests() -> None:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api/pull":
            return httpx.Response(200, json={"status": "success"})
        chunks = [
            {"model": "chat:v1", "message": {"role": "assistant", "content": "Hel"}},
            {"model": "chat:v1", "message": {"role": "assistant", "content": "lo"}},
            {
                "model": "chat:v1",
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "load_duration": 5,
                "prompt_eval_count": 4,
                "prompt_eval_duration": 6,
                "eval_count": 2,
                "total_duration": 3,
                "eval_duration": 2,
            },
        ]
        return httpx.Response(
            200,
            content=("\n".join(json.dumps(chunk) for chunk in chunks) + "\n").encode(),
        )

    settings = Settings(ollama_chat_model="chat:v1")
    client = OllamaClient(settings, http_client=make_client(httpx.MockTransport(handle)))
    client.pull_model("chat:v1")
    result = client.chat("Hi", system="Be concise")
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    client.chat("Return the requested schema.", format=schema)
    assert result.message.content == "Hello"
    assert result.eval_count == 2
    assert result.load_duration == 5
    assert result.prompt_eval_duration == 6
    assert json.loads(requests[0].content) == {"name": "chat:v1", "stream": False}
    chat_payload = json.loads(requests[1].content)
    assert chat_payload["model"] == "chat:v1"
    assert chat_payload["stream"] is True
    assert chat_payload["messages"] == [
        {"role": "system", "content": "Be concise"},
        {"role": "user", "content": "Hi"},
    ]
    assert chat_payload["options"] == {
        "temperature": 0,
        "num_thread": 4,
        "num_ctx": 2048,
        "num_predict": 256,
    }
    assert "format" not in chat_payload
    structured_payload = json.loads(requests[2].content)
    assert structured_payload["format"] == schema


def test_ollama_chat_validation_and_custom_model() -> None:
    request_models: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        request_models.append(cast(str, json.loads(request.content)["model"]))
        event = {
            "model": "override",
            "message": {"role": "assistant", "content": "ok"},
            "done": True,
        }
        return httpx.Response(200, content=(json.dumps(event) + "\n").encode())

    client = OllamaClient(Settings(), http_client=make_client(httpx.MockTransport(handle)))
    client.chat("prompt", model="override")
    assert request_models == ["override"]

    invalid = OllamaClient(
        Settings(),
        http_client=make_client(
            httpx.MockTransport(
                lambda _request: httpx.Response(
                    200,
                    content=(
                        json.dumps(
                            {
                                "message": {"role": "assistant", "content": "ok"},
                                "done": True,
                            }
                        )
                        + "\n"
                    ).encode(),
                )
            )
        ),
    )
    with pytest.raises(InferenceServiceError, match="invalid chat completion"):
        invalid.chat("prompt")


def test_ollama_chat_streams_with_async_transport() -> None:
    request_payloads: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        request_payloads.append(cast(dict[str, object], json.loads(request.content)))
        events = [
            {"model": "mistral:v1", "message": {"content": "Hi"}},
            {
                "model": "mistral:v1",
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "load_duration": 10,
                "prompt_eval_count": 3,
                "prompt_eval_duration": 20,
                "eval_count": 1,
                "eval_duration": 30,
                "total_duration": 60,
            },
        ]
        return httpx.Response(
            200,
            content=("\n".join(json.dumps(event) for event in events) + "\n").encode(),
            request=request,
        )

    client = OllamaClient(
        Settings(ollama_chat_model="mistral:v1"),
        async_transport=httpx.MockTransport(handle),
    )
    result = client.chat("Say hi")
    assert result.message.content == "Hi"
    assert result.eval_count == 1
    assert request_payloads[0]["stream"] is True


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (b"not-json\n", "JSONDecodeError"),
        (b'{"message":{"content":"partial"}}\n', "incomplete chat stream"),
    ],
)
def test_ollama_chat_rejects_malformed_and_incomplete_streams(
    body: bytes, error: str
) -> None:
    client = OllamaClient(
        Settings(),
        http_client=make_client(
            httpx.MockTransport(lambda request: httpx.Response(200, content=body, request=request))
        ),
    )
    with pytest.raises(InferenceServiceError, match=error):
        client.chat("prompt")


def test_ollama_chat_stream_timeout_is_bounded() -> None:
    client = OllamaClient(
        Settings(ollama_timeout_seconds=0.01),
        async_transport=SlowAsyncTransport(),
    )
    with pytest.raises(InferenceServiceError, match="TimeoutError"):
        client.chat("prompt")


def test_ollama_embeddings_validate_single_batch_and_finite_values() -> None:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        texts = json.loads(request.content)["input"]
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3] for _ in texts]})

    client = OllamaClient(
        Settings(embedding_dimensions=3, ollama_embedding_model="embed:v1"),
        http_client=make_client(httpx.MockTransport(handle)),
    )
    assert client.embed("one") == [0.1, 0.2, 0.3]
    assert client.embed_many(["one", "two"]) == [[0.1, 0.2, 0.3]] * 2
    assert json.loads(requests[0].content) == {
        "model": "embed:v1",
        "input": ["one"],
        "options": {"num_thread": 4, "num_ctx": 2048},
    }
    assert json.loads(requests[1].content) == {
        "model": "embed:v1",
        "input": ["one", "two"],
        "options": {"num_thread": 4, "num_ctx": 2048},
    }
    with pytest.raises(ValueError, match="At least one input"):
        client.embed_many([])

    def wrong_count(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[1, 2, 3]]})

    mismatch = OllamaClient(
        Settings(embedding_dimensions=3),
        http_client=make_client(httpx.MockTransport(wrong_count)),
    )
    with pytest.raises(InferenceServiceError, match="number of embeddings"):
        mismatch.embed_many(["one", "two"])


@pytest.mark.parametrize(
    ("vector", "message"),
    [([1.0, 2.0], "unexpected dimension"), ([1.0, nan, 3.0], "non-finite")],
)
def test_ollama_embedding_rejects_invalid_vector(
    vector: list[float],
    message: str,
) -> None:
    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=json.dumps({"embeddings": [vector]}, allow_nan=True),
        )

    client = OllamaClient(
        Settings(embedding_dimensions=3),
        http_client=make_client(httpx.MockTransport(handle)),
    )
    with pytest.raises(InferenceServiceError, match=message):
        client.embed("input")


def test_ollama_context_manager_marks_client_closed() -> None:
    client = OllamaClient(Settings())
    with client:
        pass
    with pytest.raises(RuntimeError, match="client has been closed"):
        client.verify_connection()


def test_ollama_requests_enforce_end_to_end_timeout() -> None:
    client = OllamaClient(
        Settings(ollama_timeout_seconds=0.01),
        async_transport=SlowAsyncTransport(),
    )
    with pytest.raises(InferenceServiceError, match="TimeoutError"):
        client.verify_connection()


def test_decider_ping_supports_empty_body_and_json_body() -> None:
    responses = [httpx.Response(200), httpx.Response(200, json={"status": "ready"})]

    def handle(_request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    client = DeciderClient(Settings(), http_client=make_client(httpx.MockTransport(handle)))
    client.verify_connection()
    client.verify_connection()


def test_decider_intent_request_and_response_validation() -> None:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "answers": {
                    "intent": {
                        "type": "choice",
                        "choice": "code",
                        "probabilities": {"chat": 0.1, "rag": 0.2, "code": 0.7},
                        "confidence": 0.55,
                    }
                }
            },
        )

    client = DeciderClient(Settings(), http_client=make_client(httpx.MockTransport(handle)))
    decision = client.choose_intent("Write a Python function")
    assert decision == IntentDecision(
        category="code",
        confidence=0.55,
        probabilities={"chat": 0.1, "rag": 0.2, "code": 0.7},
    )
    payload = json.loads(requests[0].content)
    assert payload["state"] == "Write a Python function"
    assert payload["questions"]["intent"]["type"] == "choice"
    assert set(payload["questions"]["intent"]["criteria"]) == {
        "chat",
        "rag",
        "code",
    }


@pytest.mark.parametrize(
    "body",
    [
        {"answers": {}},
        {
            "answers": {
                "intent": {
                    "type": "choice",
                    "choice": "unknown",
                    "confidence": 0.5,
                    "probabilities": {"chat": 0.2, "rag": 0.2, "code": 0.6},
                }
            }
        },
        {
            "answers": {
                "intent": {
                    "type": "choice",
                    "choice": "chat",
                    "confidence": 2,
                    "probabilities": {"chat": 0.2, "rag": 0.2, "code": 0.6},
                }
            }
        },
        {
            "answers": {
                "intent": {
                    "type": "choice",
                    "choice": "chat",
                    "confidence": 0.5,
                    "probabilities": {"chat": 0.2, "rag": 0.2, "code": 0.2},
                }
            }
        },
    ],
)
def test_decider_rejects_invalid_choice_payloads(body: dict[str, object]) -> None:
    client = DeciderClient(
        Settings(),
        http_client=make_client(
            httpx.MockTransport(lambda _request: httpx.Response(200, json=body))
        ),
    )
    with pytest.raises(InferenceServiceError, match="invalid choice response"):
        client.choose_intent("input")


def test_decider_http_timeout_and_invalid_json_fail_safely() -> None:
    def offline(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("private endpoint")

    client = DeciderClient(Settings(), http_client=make_client(httpx.MockTransport(offline)))
    with pytest.raises(InferenceServiceError, match="ReadTimeout") as raised:
        client.verify_connection()
    assert "private endpoint" not in str(raised.value)

    failed = DeciderClient(
        Settings(),
        http_client=make_client(
            httpx.MockTransport(lambda _request: httpx.Response(500, text="secret"))
        ),
    )
    with pytest.raises(InferenceServiceError, match="HTTPStatusError"):
        failed.verify_connection()

    invalid_json = DeciderClient(
        Settings(),
        http_client=make_client(
            httpx.MockTransport(lambda _request: httpx.Response(200, content=b"broken"))
        ),
    )
    with pytest.raises(InferenceServiceError, match="JSONDecodeError"):
        invalid_json.choose_intent("input")


def test_decider_requests_enforce_end_to_end_timeout() -> None:
    client = DeciderClient(
        Settings(decider_timeout_seconds=0.01),
        async_transport=SlowAsyncTransport(),
    )
    with pytest.raises(InferenceServiceError, match="TimeoutError"):
        client.verify_connection()


def test_decider_rejects_missing_probability_categories() -> None:
    with pytest.raises(ValidationError):
        IntentDecision(
            category="chat",
            confidence=0.5,
            probabilities={"chat": 1.0},
        )


def test_decider_context_manager_marks_client_closed() -> None:
    client = DeciderClient(Settings())
    with client:
        pass
    with pytest.raises(RuntimeError, match="client has been closed"):
        client.verify_connection()

