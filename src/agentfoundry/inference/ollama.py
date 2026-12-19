from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from math import isfinite
from time import perf_counter
from typing import Literal, NoReturn, cast

import httpx
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentfoundry.inference.errors import InferenceServiceError
from agentfoundry.inference.http import request_json
from agentfoundry.metrics import (
    OLLAMA_CHUNK_GAP_SECONDS,
    OLLAMA_FIRST_TOKEN_SECONDS,
    record_ollama_runtime,
)
from agentfoundry.settings import Settings


class OllamaMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class OllamaModelDetails(BaseModel):
    model_config = ConfigDict(extra="ignore")

    family: str | None = None
    families: list[str] | None = None
    parameter_size: str | None = None
    quantization_level: str | None = None
    context_length: int | None = None
    embedding_length: int | None = None


class OllamaModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1)
    digest: str | None = None
    size: int | None = Field(default=None, ge=0)
    details: OllamaModelDetails = Field(default_factory=OllamaModelDetails)


class OllamaModelList(BaseModel):
    models: list[OllamaModel]


class OllamaChatResult(BaseModel):
    model: str
    message: OllamaMessage
    done: bool
    load_duration: int | None = Field(default=None, ge=0)
    prompt_eval_count: int | None = Field(default=None, ge=0)
    prompt_eval_duration: int | None = Field(default=None, ge=0)
    eval_count: int | None = Field(default=None, ge=0)
    eval_duration: int | None = Field(default=None, ge=0)
    total_duration: int | None = Field(default=None, ge=0)


class OllamaEmbeddings(BaseModel):
    embeddings: list[list[float]]
    load_duration: int | None = Field(default=None, ge=0)
    prompt_eval_count: int | None = Field(default=None, ge=0)
    prompt_eval_duration: int | None = Field(default=None, ge=0)
    total_duration: int | None = Field(default=None, ge=0)


class OllamaClient:
    """Synchronous typed client for Ollama's local HTTP API."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        if http_client is not None and async_transport is not None:
            raise ValueError("Provide either an HTTP client or an async transport")
        self._http = http_client
        self._async_transport = async_transport
        self._closed = False

    def close(self) -> None:
        """Mark the client closed; asynchronous request pools are per-call."""
        self._closed = True

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def verify_connection(self, *, timeout_seconds: float | None = None) -> None:
        """Verify the daemon serves its model inventory API."""
        self.list_models(timeout_seconds=timeout_seconds)

    def list_models(
        self,
        *,
        timeout_seconds: float | None = None,
    ) -> list[OllamaModel]:
        payload = self._request(
            "GET", "/api/tags", timeout_seconds=timeout_seconds
        )
        try:
            return OllamaModelList.model_validate(payload).models
        except ValidationError:
            self._invalid_response("model inventory")

    def require_models(self, names: set[str]) -> None:
        """Raise unless each required model tag is installed."""
        installed = {model.name for model in self.list_models()}
        missing = sorted(names - installed)
        if missing:
            raise InferenceServiceError(
                f"Ollama is missing required models: {', '.join(missing)}"
            )

    def pull_model(self, name: str) -> None:
        """Pull a model, waiting for the server to finish the download."""
        self._request(
            "POST",
            "/api/pull",
            {"name": name, "stream": False},
            timeout_seconds=self._settings.ollama_pull_timeout_seconds,
        )

    def chat(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str | None = None,
        history: Sequence[OllamaMessage] = (),
        context_tokens: int | None = None,
        max_generation_tokens: int | None = None,
        format: Mapping[str, object] | None = None,
    ) -> OllamaChatResult:
        """Collect one bounded Ollama streaming completion."""
        messages: list[OllamaMessage] = []
        if system is not None:
            messages.append(OllamaMessage(role="system", content=system))
        messages.extend(history)
        messages.append(OllamaMessage(role="user", content=prompt))
        model_name = model or self._settings.ollama_chat_model
        request_payload: dict[str, object] = {
            "model": model_name,
            "messages": [message.model_dump() for message in messages],
            "stream": True,
            "options": {
                "temperature": 0,
                "num_thread": self._settings.ollama_num_threads,
                "num_ctx": context_tokens or self._settings.ollama_context_tokens,
                "num_predict": (
                    max_generation_tokens
                    or self._settings.ollama_max_generation_tokens
                ),
            },
        }
        if format is not None:
            request_payload["format"] = dict(format)
        start = perf_counter()
        try:
            payload = self._chat_stream(request_payload, model_name, start)
            result = OllamaChatResult.model_validate(payload)
        except Exception as error:
            record_ollama_runtime(
                "chat", model_name, perf_counter() - start, outcome="error"
            )
            if isinstance(error, ValidationError):
                self._invalid_response("chat completion")
            raise
        record_ollama_runtime(
            "chat",
            model_name,
            perf_counter() - start,
            load_ns=result.load_duration,
            prompt_tokens=result.prompt_eval_count,
            prompt_eval_ns=result.prompt_eval_duration,
            generated_tokens=result.eval_count,
            eval_ns=result.eval_duration,
            total_ns=result.total_duration,
        )
        return result

    def _chat_stream(
        self, payload: Mapping[str, object], model: str, started: float
    ) -> dict[str, object]:
        """Collect Ollama's streamed response while recording first-token timing."""
        content: list[str] = []
        final: dict[str, object] | None = None
        previous_content_at: float | None = None

        def consume(line: str) -> bool:
            nonlocal final, previous_content_at
            if not line:
                return False
            parsed: object = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError("Ollama returned an invalid chat stream")
            event = cast(dict[str, object], parsed)
            message_value = event.get("message")
            if isinstance(message_value, dict):
                message = cast(dict[str, object], message_value)
                fragment = message.get("content")
                if isinstance(fragment, str) and fragment:
                    now = perf_counter()
                    if previous_content_at is None:
                        OLLAMA_FIRST_TOKEN_SECONDS.labels(model=model).observe(now - started)
                    else:
                        OLLAMA_CHUNK_GAP_SECONDS.labels(model=model).observe(
                            now - previous_content_at
                        )
                    previous_content_at = now
                    content.append(fragment)
            if event.get("error"):
                raise ValueError("Ollama returned an error in the chat stream")
            if event.get("done") is True:
                final = event
                return True
            return False

        timeout_seconds = self._settings.ollama_timeout_seconds
        timeout = httpx.Timeout(
            timeout_seconds,
            connect=min(self._settings.ollama_connect_timeout_seconds, timeout_seconds),
        )

        async def stream_request() -> None:
            async with asyncio.timeout(timeout_seconds):
                async with httpx.AsyncClient(
                    base_url=self._settings.ollama_api_base_url,
                    timeout=timeout,
                    transport=self._async_transport,
                ) as client, client.stream(
                    "POST", "/api/chat", json=payload
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if consume(line):
                            break

        try:
            if self._http is not None:
                with self._http.stream(
                    "POST", "/api/chat", json=payload, timeout=timeout
                ) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if consume(line):
                            break
            else:
                asyncio.run(stream_request())
        except (httpx.HTTPError, TimeoutError, ValueError) as error:
            logger.error("Ollama request failed ({})", type(error).__name__)
            raise InferenceServiceError(
                f"Ollama request failed ({type(error).__name__})"
            ) from None

        if final is None:
            raise InferenceServiceError("Ollama returned an incomplete chat stream")
        final_message = final.get("message")
        role = (
            cast(dict[str, object], final_message).get("role")
            if isinstance(final_message, dict)
            else None
        )
        final["message"] = {
            "role": role if isinstance(role, str) else "assistant",
            "content": "".join(content),
        }
        return final

    def embed(self, text: str, *, model: str | None = None) -> list[float]:
        """Create one embedding and validate its dimension and values."""
        return self.embed_many([text], model=model)[0]

    def embed_many(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        """Create embeddings for a batch of input strings."""
        if not texts:
            raise ValueError("At least one input is required for embedding")
        model_name = model or self._settings.ollama_embedding_model
        start = perf_counter()
        try:
            payload = self._request(
                "POST",
                "/api/embed",
                {
                    "model": model_name,
                    "input": texts,
                    "options": {
                        "num_thread": self._settings.ollama_num_threads,
                        "num_ctx": self._settings.ollama_context_tokens,
                    },
                },
            )
            response = OllamaEmbeddings.model_validate(payload)
            embeddings = response.embeddings
            if len(embeddings) != len(texts):
                raise InferenceServiceError(
                    "Ollama returned an unexpected number of embeddings"
                )
            for embedding in embeddings:
                if len(embedding) != self._settings.embedding_dimensions:
                    raise InferenceServiceError(
                        "Ollama returned an embedding with an unexpected dimension"
                    )
                if not all(isfinite(value) for value in embedding):
                    raise InferenceServiceError(
                        "Ollama returned an embedding with a non-finite value"
                    )
        except Exception as error:
            record_ollama_runtime(
                "embedding", model_name, perf_counter() - start, outcome="error"
            )
            if isinstance(error, ValidationError):
                self._invalid_response("embeddings")
            raise
        record_ollama_runtime(
            "embedding",
            model_name,
            perf_counter() - start,
            load_ns=response.load_duration,
            prompt_tokens=response.prompt_eval_count,
            prompt_eval_ns=response.prompt_eval_duration,
            total_ns=response.total_duration,
        )
        return embeddings

    def _request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, object] | None = None,
        *,
        timeout_seconds: float | None = None,
    ) -> object:
        if self._closed:
            raise RuntimeError("client has been closed")
        request_timeout = timeout_seconds or self._settings.ollama_timeout_seconds
        try:
            if self._http is not None:
                response = self._http.request(
                    method,
                    path,
                    json=payload,
                    timeout=httpx.Timeout(
                        request_timeout,
                        connect=min(
                            self._settings.ollama_connect_timeout_seconds,
                            request_timeout,
                        ),
                    ),
                )
                response.raise_for_status()
                return response.json()
            return asyncio.run(
                request_json(
                    self._settings.ollama_api_base_url,
                    method,
                    path,
                    payload,
                    timeout_seconds=request_timeout,
                    connect_timeout_seconds=(
                        self._settings.ollama_connect_timeout_seconds
                    ),
                    transport=self._async_transport,
                )
            )
        except (httpx.HTTPError, TimeoutError, ValueError) as error:
            logger.error("Ollama request failed ({})", type(error).__name__)
            raise InferenceServiceError(
                f"Ollama request failed ({type(error).__name__})"
            ) from None

    @staticmethod
    def _invalid_response(operation: str) -> NoReturn:
        logger.error("Ollama returned an invalid {} response", operation)
        raise InferenceServiceError(f"Ollama returned an invalid {operation} response")
