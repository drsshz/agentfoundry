from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import psycopg
import pytest
from psycopg_pool import PoolTimeout
from pydantic import SecretStr
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from agentfoundry.constants import (
    APPLICATION_NAME,
    POSTGRES_POOL_MAX_SIZE,
    POSTGRES_POOL_MIN_SIZE,
    QDRANT_PREFER_GRPC,
    QDRANT_USE_HTTPS,
)
from agentfoundry.settings import Settings
from agentfoundry.storage import postgres, qdrant
from agentfoundry.storage.errors import StorageConnectionError
from agentfoundry.storage.postgres import PostgresConnectionPool


class FakeResult:
    def __init__(self, value: tuple[int] | None) -> None:
        self.value = value

    def fetchone(self) -> tuple[int] | None:
        return self.value


class FakeConnection:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.statement: str | None = None

    def execute(self, statement: str) -> FakeResult:
        self.statement = statement
        if self.error is not None:
            raise self.error
        return FakeResult((1,))


class FakePool:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection_value = connection
        self.open_options: dict[str, object] | None = None
        self.closed = False

    def open(self, *, wait: bool, timeout: float) -> None:
        self.open_options = {"wait": wait, "timeout": timeout}

    def close(self) -> None:
        self.closed = True

    @contextmanager
    def connection(self, *, timeout: float) -> Generator[FakeConnection]:
        del timeout
        yield self.connection_value


class FakeQdrantClient:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.called = False

    def get_collections(self) -> None:
        self.called = True
        if self.error is not None:
            raise self.error


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Settings:
    monkeypatch.chdir(tmp_path)
    for name in (
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_CONNECT_TIMEOUT_SECONDS",
        "POSTGRES_POOL_TIMEOUT_SECONDS",
        "QDRANT_HOST",
        "QDRANT_PORT",
        "QDRANT_API_KEY",
        "QDRANT_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(f"AGENTFOUNDRY_{name}", raising=False)
    return Settings()


def test_postgres_pool_opens_with_explicit_timeouts_and_closes(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
) -> None:
    pool = FakePool(FakeConnection())
    kwargs: dict[str, object] = {}

    def fake_pool_factory(*args: object, **options: object) -> FakePool:
        kwargs.update(options)
        return pool

    monkeypatch.setattr(
        postgres,
        "ConnectionPool",
        cast(type[PostgresConnectionPool], fake_pool_factory),
    )

    result = postgres.create_connection_pool(settings)

    assert result is pool
    assert kwargs["open"] is False
    assert kwargs["timeout"] == settings.postgres_pool_timeout_seconds
    assert kwargs["min_size"] == POSTGRES_POOL_MIN_SIZE
    assert kwargs["max_size"] == POSTGRES_POOL_MAX_SIZE
    connection_options = cast(dict[str, object], kwargs["kwargs"])
    assert connection_options["application_name"] == APPLICATION_NAME
    assert pool.open_options == {
        "wait": True,
        "timeout": settings.postgres_pool_timeout_seconds,
    }
    pool.close()
    assert pool.closed is True


def test_postgres_pool_failure_is_safe_and_closes(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
) -> None:
    pool = FakePool(FakeConnection())

    def failing_open(*, wait: bool, timeout: float) -> None:
        del wait, timeout
        raise PoolTimeout("private-database-password")

    pool.open = failing_open

    def fake_pool_factory(*args: object, **kwargs: object) -> FakePool:
        del args, kwargs
        return pool

    monkeypatch.setattr(
        postgres,
        "ConnectionPool",
        cast(type[PostgresConnectionPool], fake_pool_factory),
    )

    with pytest.raises(StorageConnectionError) as raised:
        postgres.create_connection_pool(settings)

    assert "private-database-password" not in str(raised.value)
    assert pool.closed is True


def test_postgres_connectivity_runs_a_sql_query(settings: Settings) -> None:
    connection = FakeConnection()
    pool = cast(PostgresConnectionPool, FakePool(connection))

    postgres.verify_postgres_connection(pool, settings)

    assert connection.statement == "SELECT 1"


def test_postgres_connectivity_failure_hides_driver_message(
    settings: Settings,
) -> None:
    connection = FakeConnection(psycopg.OperationalError("secret-value"))
    pool = cast(PostgresConnectionPool, FakePool(connection))

    with pytest.raises(StorageConnectionError) as raised:
        postgres.verify_postgres_connection(pool, settings)

    assert "secret-value" not in str(raised.value)
    assert raised.value.__cause__ is None


def test_postgres_unexpected_query_result_is_an_error(settings: Settings) -> None:
    class EmptyResultConnection(FakeConnection):
        def execute(self, statement: str) -> FakeResult:
            self.statement = statement
            return FakeResult(None)

    pool = cast(PostgresConnectionPool, FakePool(EmptyResultConnection()))

    with pytest.raises(StorageConnectionError, match="unexpected result"):
        postgres.verify_postgres_connection(pool, settings)


def test_qdrant_client_uses_configured_auth_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        qdrant_host="vectors",
        qdrant_port=6334,
        qdrant_api_key=SecretStr("private-vector-key"),
        qdrant_timeout_seconds=3,
    )
    client = FakeQdrantClient()
    options: dict[str, object] = {}

    def fake_client_factory(**kwargs: object) -> FakeQdrantClient:
        options.update(kwargs)
        return client

    monkeypatch.setattr(
        qdrant,
        "QdrantClient",
        cast(type[QdrantClient], fake_client_factory),
    )

    result = qdrant.create_qdrant_client(settings)

    assert result is client
    assert options["host"] == "vectors"
    assert options["port"] == 6334
    assert options["https"] is QDRANT_USE_HTTPS
    assert options["api_key"] == "private-vector-key"
    assert options["timeout"] == 3.0
    assert options["prefer_grpc"] is QDRANT_PREFER_GRPC


def test_qdrant_connectivity_verifies_authenticated_access() -> None:
    client = FakeQdrantClient()

    qdrant.verify_qdrant_connection(cast(QdrantClient, client))

    assert client.called is True


def test_qdrant_connectivity_failure_hides_client_message() -> None:
    client = FakeQdrantClient(ApiException("private-api-key"))

    with pytest.raises(StorageConnectionError) as raised:
        qdrant.verify_qdrant_connection(cast(QdrantClient, client))

    assert "private-api-key" not in str(raised.value)
    assert raised.value.__cause__ is None
