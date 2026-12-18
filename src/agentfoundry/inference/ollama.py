from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Literal, NoReturn

import httpx
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentfoundry.inference.errors import InferenceServiceError
from agentfoundry.inference.http import request_json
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
        """Run one non-streaming chat completion."""
        messages: list[OllamaMessage] = []
        if system is not None:
            messages.append(OllamaMessage(role="system", content=system))
        messages.extend(history)
        messages.append(OllamaMessage(role="user", content=prompt))
        request_payload: dict[str, object] = {
            "model": model or self._settings.ollama_chat_model,
            "messages": [message.model_dump() for message in messages],
            "stream": False,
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
        payload = self._request("POST", "/api/chat", request_payload)
        try:
            return OllamaChatResult.model_validate(payload)
        except ValidationError:
            self._invalid_response("chat completion")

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
        payload = self._request(
            "POST",
            "/api/embed",
            {
                "model": model or self._settings.ollama_embedding_model,
                "input": texts,
                "options": {
                    "num_thread": self._settings.ollama_num_threads,
                    "num_ctx": self._settings.ollama_context_tokens,
                },
            },
        )
        try:
            embeddings = OllamaEmbeddings.model_validate(payload).embeddings
        except ValidationError:
            self._invalid_response("embeddings")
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
