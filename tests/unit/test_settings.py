from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from agentfoundry.settings import Settings


def test_default_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in (
        "ENVIRONMENT",
        "LOG_LEVEL",
        "LOG_JSON",
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "QDRANT_HOST",
        "QDRANT_PORT",
        "QDRANT_API_KEY",
    ):
        monkeypatch.delenv(f"AGENTFOUNDRY_{name}", raising=False)

    settings = Settings()

    assert settings.environment == "development"
    assert settings.log_level == "INFO"
    assert settings.log_json is False
    assert settings.postgres_host == "postgres"
    assert settings.postgres_port == 5432
    assert settings.postgres_db == "agentfoundry"
    assert settings.postgres_user == "agentfoundry"
    assert settings.postgres_password == SecretStr("agentfoundry-dev-only")
    assert settings.qdrant_host == "qdrant"
    assert settings.qdrant_port == 6333
    assert settings.qdrant_api_key == SecretStr("agentfoundry-dev-qdrant-key")


def test_environment_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENTFOUNDRY_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("AGENTFOUNDRY_LOG_JSON", "true")
    monkeypatch.setenv("AGENTFOUNDRY_POSTGRES_HOST", "db.internal")
    monkeypatch.setenv("AGENTFOUNDRY_POSTGRES_PORT", "55432")
    monkeypatch.setenv("AGENTFOUNDRY_POSTGRES_DB", "foundry")
    monkeypatch.setenv("AGENTFOUNDRY_POSTGRES_USER", "service-user")
    monkeypatch.setenv("AGENTFOUNDRY_POSTGRES_PASSWORD", "override-db-secret")
    monkeypatch.setenv("AGENTFOUNDRY_QDRANT_HOST", "vectors.internal")
    monkeypatch.setenv("AGENTFOUNDRY_QDRANT_PORT", "6334")
    monkeypatch.setenv("AGENTFOUNDRY_QDRANT_API_KEY", "override-vector-secret")

    settings = Settings()

    assert settings.log_level == "DEBUG"
    assert settings.log_json is True
    assert settings.postgres_host == "db.internal"
    assert settings.postgres_port == 55432
    assert settings.postgres_db == "foundry"
    assert settings.postgres_user == "service-user"
    assert settings.postgres_password.get_secret_value() == "override-db-secret"
    assert settings.qdrant_host == "vectors.internal"
    assert settings.qdrant_port == 6334
    assert settings.qdrant_api_key.get_secret_value() == "override-vector-secret"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AGENTFOUNDRY_LOG_LEVEL", "INVALID"),
        ("AGENTFOUNDRY_POSTGRES_PORT", "0"),
        ("AGENTFOUNDRY_POSTGRES_HOST", ""),
        ("AGENTFOUNDRY_QDRANT_PORT", "70000"),
        ("AGENTFOUNDRY_QDRANT_TIMEOUT_SECONDS", "0"),
    ],
)
def test_invalid_configuration_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    value: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings()


def test_secrets_are_redacted_from_settings_representation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENTFOUNDRY_POSTGRES_PASSWORD", "private-db")
    monkeypatch.setenv("AGENTFOUNDRY_QDRANT_API_KEY", "private-vector")

    settings = Settings()

    assert "private-db" not in repr(settings)
    assert "private-vector" not in repr(settings)
