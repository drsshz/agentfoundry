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
        "OLLAMA_HOST",
        "OLLAMA_PORT",
        "OLLAMA_BASE_URL",
        "OLLAMA_CHAT_MODEL",
        "OLLAMA_EMBEDDING_MODEL",
        "OLLAMA_CODE_MODEL",
        "OLLAMA_CONNECT_TIMEOUT_SECONDS",
        "OLLAMA_TIMEOUT_SECONDS",
        "OLLAMA_PULL_TIMEOUT_SECONDS",
        "OLLAMA_STARTUP_TIMEOUT_SECONDS",
        "OLLAMA_NUM_THREADS",
        "OLLAMA_CONTEXT_TOKENS",
        "OLLAMA_MAX_GENERATION_TOKENS",
        "OLLAMA_PROXY_LISTEN_HOST",
        "OLLAMA_PROXY_LISTEN_PORT",
        "OLLAMA_PROXY_TARGET_HOST",
        "OLLAMA_PROXY_TARGET_PORT",
        "DECIDER_HOST",
        "DECIDER_PORT",
        "DECIDER_MODEL_REVISION",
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
    assert settings.ollama_host == "ollama"
    assert settings.ollama_port == 11434
    assert settings.ollama_api_base_url == "http://ollama:11434"
    assert settings.ollama_timeout_seconds == 600
    assert settings.ollama_num_threads == 4
    assert settings.ollama_context_tokens == 2048
    assert settings.ollama_max_generation_tokens == 256
    assert settings.ollama_chat_model == "mistral:7b-instruct-v0.3-q4_K_M"
    assert settings.ollama_embedding_model == "nomic-embed-text:v1.5"
    assert settings.ollama_code_model == "qwen2.5-coder:7b-instruct-q4_K_M"
    assert settings.embedding_dimensions == 768
    assert settings.decider_host == "decider"
    assert settings.decider_port == 8000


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
    monkeypatch.setenv("AGENTFOUNDRY_OLLAMA_HOST", "local-models")
    monkeypatch.setenv("AGENTFOUNDRY_OLLAMA_PORT", "11435")
    monkeypatch.setenv(
        "AGENTFOUNDRY_OLLAMA_BASE_URL", "http://alternate-ollama-host:11434"
    )
    monkeypatch.setenv("AGENTFOUNDRY_OLLAMA_CHAT_MODEL", "chat-model:tag")
    monkeypatch.setenv("AGENTFOUNDRY_OLLAMA_NUM_THREADS", "2")
    monkeypatch.setenv("AGENTFOUNDRY_OLLAMA_CONTEXT_TOKENS", "1024")
    monkeypatch.setenv("AGENTFOUNDRY_OLLAMA_MAX_GENERATION_TOKENS", "64")
    monkeypatch.setenv("AGENTFOUNDRY_DECIDER_HOST", "local-decider")
    monkeypatch.setenv("AGENTFOUNDRY_DECIDER_PORT", "8001")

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
    assert settings.ollama_host == "local-models"
    assert settings.ollama_port == 11435
    assert settings.ollama_api_base_url == "http://alternate-ollama-host:11434"
    assert settings.ollama_chat_model == "chat-model:tag"
    assert settings.ollama_num_threads == 2
    assert settings.ollama_context_tokens == 1024
    assert settings.ollama_max_generation_tokens == 64
    assert settings.decider_host == "local-decider"
    assert settings.decider_port == 8001


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AGENTFOUNDRY_LOG_LEVEL", "INVALID"),
        ("AGENTFOUNDRY_POSTGRES_PORT", "0"),
        ("AGENTFOUNDRY_POSTGRES_HOST", ""),
        ("AGENTFOUNDRY_QDRANT_PORT", "70000"),
        ("AGENTFOUNDRY_QDRANT_TIMEOUT_SECONDS", "0"),
        ("AGENTFOUNDRY_OLLAMA_PORT", "65536"),
        ("AGENTFOUNDRY_OLLAMA_CONNECT_TIMEOUT_SECONDS", "0"),
        ("AGENTFOUNDRY_OLLAMA_BASE_URL", "not a URL"),
        ("AGENTFOUNDRY_OLLAMA_NUM_THREADS", "0"),
        ("AGENTFOUNDRY_OLLAMA_CONTEXT_TOKENS", "127"),
        ("AGENTFOUNDRY_OLLAMA_MAX_GENERATION_TOKENS", "0"),
        ("AGENTFOUNDRY_EMBEDDING_DIMENSIONS", "0"),
        ("AGENTFOUNDRY_DECIDER_PORT", "0"),
        ("AGENTFOUNDRY_DECIDER_MODEL_REVISION", "not-a-commit"),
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
