from pathlib import Path
from typing import Self, cast
from unittest.mock import patch

import pytest
from loguru import logger
from pytest import CaptureFixture, MonkeyPatch
from qdrant_client import QdrantClient

import agentfoundry
from agentfoundry import main
from agentfoundry.inference.decider import DeciderClient
from agentfoundry.inference.errors import InferenceServiceError
from agentfoundry.inference.ollama import OllamaClient
from agentfoundry.settings import Settings
from agentfoundry.storage.errors import StorageConnectionError
from agentfoundry.storage.postgres import PostgresConnectionPool


class FakePool:
    closed = False

    def close(self) -> None:
        self.closed = True


class FakeQdrantClient:
    closed = False

    def close(self) -> None:
        self.closed = True


class FakeOllamaClient:
    closed = False
    models: set[str] | None = None
    failure = False

    def verify_connection(self) -> None:
        return None

    def require_models(self, models: set[str]) -> None:
        self.models = models
        if self.failure:
            raise InferenceServiceError("Ollama is missing required models: sample")

    def close(self) -> None:
        self.closed = True


class FakeDeciderClient:
    closed = False

    def verify_connection(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def test_main(
    capsys: CaptureFixture[str],
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    pool = FakePool()
    qdrant = FakeQdrantClient()
    ollama = FakeOllamaClient()
    decider = FakeDeciderClient()

    def fake_create_pool(_settings: Settings) -> PostgresConnectionPool:
        return cast(PostgresConnectionPool, pool)

    def fake_verify_postgres(
        _pool: PostgresConnectionPool,
        _settings: Settings,
    ) -> None:
        return None

    def fake_create_qdrant(_settings: Settings) -> QdrantClient:
        return cast(QdrantClient, qdrant)

    def fake_verify_qdrant(_client: QdrantClient) -> None:
        return None

    def fake_create_ollama(_settings: Settings) -> OllamaClient:
        return cast(OllamaClient, ollama)

    def fake_create_decider(_settings: Settings) -> DeciderClient:
        return cast(DeciderClient, decider)

    monkeypatch.setattr(
        agentfoundry,
        "create_connection_pool",
        fake_create_pool,
    )
    monkeypatch.setattr(
        agentfoundry,
        "verify_postgres_connection",
        fake_verify_postgres,
    )
    monkeypatch.setattr(
        agentfoundry,
        "create_qdrant_client",
        fake_create_qdrant,
    )
    monkeypatch.setattr(
        agentfoundry,
        "verify_qdrant_connection",
        fake_verify_qdrant,
    )
    monkeypatch.setattr(agentfoundry, "OllamaClient", fake_create_ollama)
    monkeypatch.setattr(agentfoundry, "DeciderClient", fake_create_decider)

    try:
        main([])

        captured = capsys.readouterr()

        assert captured.out == "Hello from agentfoundry!\n"
        assert pool.closed is True
        assert qdrant.closed is True
        assert ollama.closed is True
        assert decider.closed is True
        assert ollama.models == {
            "mistral:7b-instruct-v0.3-q4_K_M",
            "nomic-embed-text:v1.5",
            "qwen2.5-coder:7b-instruct-q4_K_M",
        }
    finally:
        logger.remove()


def test_main_storage_failure_closes_resources_without_greeting(
    capsys: CaptureFixture[str],
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    pool = FakePool()
    qdrant = FakeQdrantClient()
    ollama = FakeOllamaClient()

    def fake_create_pool(_settings: Settings) -> PostgresConnectionPool:
        return cast(PostgresConnectionPool, pool)

    def fake_verify_postgres(
        _pool: PostgresConnectionPool,
        _settings: Settings,
    ) -> None:
        return None

    def fake_create_qdrant(_settings: Settings) -> QdrantClient:
        return cast(QdrantClient, qdrant)

    def fake_create_ollama(_settings: Settings) -> OllamaClient:
        return cast(OllamaClient, ollama)

    monkeypatch.setattr(
        agentfoundry,
        "create_connection_pool",
        fake_create_pool,
    )
    monkeypatch.setattr(
        agentfoundry,
        "verify_postgres_connection",
        fake_verify_postgres,
    )
    monkeypatch.setattr(
        agentfoundry,
        "create_qdrant_client",
        fake_create_qdrant,
    )

    def fail_qdrant_check(_client: QdrantClient) -> None:
        raise StorageConnectionError("Qdrant connectivity check failed (Unauthorized)")

    monkeypatch.setattr(
        agentfoundry,
        "verify_qdrant_connection",
        fail_qdrant_check,
    )
    monkeypatch.setattr(agentfoundry, "OllamaClient", fake_create_ollama)

    try:
        with pytest.raises(SystemExit) as raised:
            main([])

        captured = capsys.readouterr()
        assert raised.value.code == 1
        assert captured.out == ""
        assert "Unauthorized" in captured.err
        assert pool.closed is True
        assert qdrant.closed is True
        assert ollama.closed is False
    finally:
        logger.remove()


def test_route_cli_uses_only_decider(
    capsys: CaptureFixture[str], monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    class FakeDecider:
        def __init__(self, _settings: Settings) -> None:
            return None

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agentfoundry, "DeciderClient", FakeDecider)
    with patch.object(agentfoundry, "route_request", return_value=("chat", 0.91)) as route:
        main(["--route", "Explain a database index."])
    assert capsys.readouterr().out.startswith("route=chat confidence=0.91")
    route.assert_called_once()
    logger.remove()


def test_workflow_cli_uses_shared_workflow_entry_point(
    capsys: CaptureFixture[str], monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    with patch("agentfoundry.workflow.run_workflow", return_value="Approval pending") as run:
        main(["--run", "Modify pricing.py", "--thread-id", "cli-demo"])
    assert capsys.readouterr().out == "Approval pending\n"
    assert run.call_args.args[1:] == ("cli-demo", "Modify pricing.py", None)
    logger.remove()


def test_main_inference_failure_closes_every_initialized_client(
    capsys: CaptureFixture[str],
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    pool = FakePool()
    qdrant = FakeQdrantClient()
    ollama = FakeOllamaClient()

    def fake_create_pool(_settings: Settings) -> PostgresConnectionPool:
        return cast(PostgresConnectionPool, pool)

    def fake_verify_postgres(
        _pool: PostgresConnectionPool,
        _settings: Settings,
    ) -> None:
        return None

    def fake_create_qdrant(_settings: Settings) -> QdrantClient:
        return cast(QdrantClient, qdrant)

    def fake_verify_qdrant(_client: QdrantClient) -> None:
        return None

    def fake_create_ollama(_settings: Settings) -> OllamaClient:
        return cast(OllamaClient, ollama)

    monkeypatch.setattr(
        agentfoundry,
        "create_connection_pool",
        fake_create_pool,
    )
    monkeypatch.setattr(
        agentfoundry, "verify_postgres_connection", fake_verify_postgres
    )
    monkeypatch.setattr(
        agentfoundry,
        "create_qdrant_client",
        fake_create_qdrant,
    )
    monkeypatch.setattr(
        agentfoundry, "verify_qdrant_connection", fake_verify_qdrant
    )
    monkeypatch.setattr(agentfoundry, "OllamaClient", fake_create_ollama)
    ollama.failure = True

    try:
        with pytest.raises(SystemExit) as raised:
            main([])

        assert raised.value.code == 1
        assert capsys.readouterr().out == ""
        assert pool.closed is True
        assert qdrant.closed is True
        assert ollama.closed is True
    finally:
        logger.remove()
