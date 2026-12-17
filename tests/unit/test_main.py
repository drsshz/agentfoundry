from pathlib import Path
from typing import cast

import pytest
from loguru import logger
from pytest import CaptureFixture, MonkeyPatch
from qdrant_client import QdrantClient

import agentfoundry
from agentfoundry import main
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


def test_main(
    capsys: CaptureFixture[str],
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    pool = FakePool()
    qdrant = FakeQdrantClient()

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

    try:
        main()

        captured = capsys.readouterr()

        assert captured.out == "Hello from agentfoundry!\n"
        assert pool.closed is True
        assert qdrant.closed is True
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

    def fake_create_pool(_settings: Settings) -> PostgresConnectionPool:
        return cast(PostgresConnectionPool, pool)

    def fake_verify_postgres(
        _pool: PostgresConnectionPool,
        _settings: Settings,
    ) -> None:
        return None

    def fake_create_qdrant(_settings: Settings) -> QdrantClient:
        return cast(QdrantClient, qdrant)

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

    try:
        with pytest.raises(SystemExit) as raised:
            main()

        captured = capsys.readouterr()
        assert raised.value.code == 1
        assert captured.out == ""
        assert "Unauthorized" in captured.err
        assert pool.closed is True
        assert qdrant.closed is True
    finally:
        logger.remove()
