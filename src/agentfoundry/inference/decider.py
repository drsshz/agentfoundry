from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Literal

import httpx
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agentfoundry.inference.errors import InferenceServiceError
from agentfoundry.inference.http import request_json
from agentfoundry.settings import Settings

type IntentCategory = Literal["chat", "rag", "code"]

INTENT_CRITERIA: dict[IntentCategory, str] = {
    "chat": (
        "General conversation, factual questions, and explanations or comparisons "
        "of concepts that do not ask the agent to use indexed documents or create, "
        "change, debug, or inspect software."
    ),
    "rag": (
        "Answer, summarize, compare, or reason using information explicitly requested "
        "from uploaded documents, indexed files, or the user's knowledge base. "
        "Do not choose this merely because documents or explanatory text appear in "
        "a message when the requested action is to write or modify software."
    ),
    "code": (
        "The user asks to create or implement software, write source code, create or "
        "edit a named file, build an API or application, or modify, debug, or inspect "
        "a software repository. Choose this when the main requested action is coding, "
        "even if the message also contains documents, examples, or explanatory text."
    ),
}


class IntentDecision(BaseModel):
    category: IntentCategory
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[IntentCategory, float]

    @field_validator("probabilities")
    @classmethod
    def validate_probabilities(
        cls, value: dict[IntentCategory, float]
    ) -> dict[IntentCategory, float]:
        if value.keys() != INTENT_CRITERIA.keys():
            raise ValueError("probabilities must include all intent categories")
        if not all(0 <= probability <= 1 for probability in value.values()):
            raise ValueError("probabilities must be between zero and one")
        if not 0.98 <= sum(value.values()) <= 1.02:
            raise ValueError("probabilities must sum to one")
        return value


class ChoiceAnswer(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["choice"]
    choice: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[str, float]


class SystemOneResponse(BaseModel):
    answers: dict[str, ChoiceAnswer]


class DeciderClient:
    """HTTP client for the Strands Decider SystemOne service."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if http_client is not None and async_transport is not None:
            raise ValueError("Provide either an HTTP client or an async transport")
        self._settings = settings
        self._http = http_client
        self._async_transport = async_transport
        self._closed = False

    def close(self) -> None:
        """Mark the client closed; asynchronous request pools are per-call."""
        self._closed = True

    def __enter__(self) -> DeciderClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def verify_connection(self) -> None:
        """Check readiness without loading or running the model."""
        self._request("GET", "/ping")

    def choose_intent(self, state: str) -> IntentDecision:
        """Classify a request as chat, rag, or code."""
        payload: Mapping[str, object] = {
            "state": state,
            "questions": {
                "intent": {
                    "type": "choice",
                    "instructions": (
                        "Choose the category that matches the user's primary requested "
                        "action. A request to create or edit source code or a software "
                        "file is code; use rag only when the requested answer itself "
                        "must be grounded in indexed documents."
                    ),
                    "criteria": INTENT_CRITERIA,
                }
            },
        }
        raw_response = self._request("POST", "/v1/systemone", payload)
        try:
            response = SystemOneResponse.model_validate(raw_response)
            answer = response.answers["intent"]
            return IntentDecision.model_validate(
                {
                    "category": answer.choice,
                    "confidence": answer.confidence,
                    "probabilities": answer.probabilities,
                }
            )
        except (KeyError, ValidationError) as error:
            logger.error("Decider returned an invalid choice response ({})", type(error).__name__)
            raise InferenceServiceError(
                f"Decider returned an invalid choice response ({type(error).__name__})"
            ) from None

    def _request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, object] | None = None,
    ) -> object:
        if self._closed:
            raise RuntimeError("client has been closed")
        try:
            if self._http is not None:
                response = self._http.request(
                    method,
                    path,
                    json=payload,
                    timeout=httpx.Timeout(
                        self._settings.decider_timeout_seconds,
                        connect=min(
                            self._settings.decider_connect_timeout_seconds,
                            self._settings.decider_timeout_seconds,
                        ),
                    ),
                )
                response.raise_for_status()
                if method == "GET" and not response.content:
                    return {}
                return response.json()
            return asyncio.run(
                request_json(
                    f"http://{self._settings.decider_host}:{self._settings.decider_port}",
                    method,
                    path,
                    payload,
                    timeout_seconds=self._settings.decider_timeout_seconds,
                    connect_timeout_seconds=(
                        self._settings.decider_connect_timeout_seconds
                    ),
                    transport=self._async_transport,
                )
            )
        except (httpx.HTTPError, TimeoutError, ValueError) as error:
            logger.error("Decider request failed ({})", type(error).__name__)
            raise InferenceServiceError(
                f"Decider request failed ({type(error).__name__})"
            ) from None
