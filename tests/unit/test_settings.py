import pytest
from pydantic import ValidationError

from agentfoundry.settings import Settings


def test_default_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(
        "AGENTFOUNDRY_ENVIRONMENT", raising=False
    )
    monkeypatch.delenv(
        "AGENTFOUNDRY_LOG_LEVEL", raising=False
    )
    monkeypatch.delenv(
        "AGENTFOUNDRY_LOG_JSON", raising=False
    )

    settings = Settings(_env_file=None)  # pyright: ignore[reportCallIssue]

    assert settings.environment == "development"
    assert settings.log_level == "INFO"
    assert settings.log_json is False


def test_environment_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "AGENTFOUNDRY_LOG_LEVEL", "DEBUG"
    )
    monkeypatch.setenv(
        "AGENTFOUNDRY_LOG_JSON", "true"
    )

    settings = Settings(_env_file=None) # pyright: ignore[reportCallIssue]

    assert settings.log_level == "DEBUG"
    assert settings.log_json is True


def test_invalid_log_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "AGENTFOUNDRY_LOG_LEVEL", "INVALID"
    )

    with pytest.raises(ValidationError):
        Settings(_env_file=None) # pyright: ignore[reportCallIssue]