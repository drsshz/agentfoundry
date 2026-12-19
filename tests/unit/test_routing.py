from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agentfoundry import main
from agentfoundry.inference.decider import DeciderClient
from agentfoundry.inference.errors import InferenceServiceError
from agentfoundry.routing import route_request
from agentfoundry.settings import Settings


@pytest.mark.parametrize("label", ["chat", "rag", "code"])
def test_route_request(label: str) -> None:
    decision = SimpleNamespace(category=label, confidence=0.25)
    with (
        DeciderClient(Settings()) as client,
        patch.object(client, "choose_intent", return_value=decision) as choose,
    ):
        assert route_request("Example request", client) == (label, 0.25)
        choose.assert_called_once_with("Example request")


@pytest.mark.parametrize(
    ("label", "confidence"),
    [("other", 0.5), ("chat", float("nan")), ("chat", -0.1), ("chat", 1.1)],
)
def test_invalid_decision(label: str, confidence: float) -> None:
    decision = SimpleNamespace(category=label, confidence=confidence)
    with (
        DeciderClient(Settings()) as client,
        patch.object(client, "choose_intent", return_value=decision),
        pytest.raises(InferenceServiceError),
    ):
        route_request("Example request", client)


def test_route_failure() -> None:
    failure = InferenceServiceError("unavailable")
    with (
        patch.object(DeciderClient, "choose_intent", side_effect=failure),
        pytest.raises(SystemExit, match="Intent classification failed: unavailable"),
    ):
        main(["--route", "Hi"])
