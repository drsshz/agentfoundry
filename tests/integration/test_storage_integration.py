import os
import re
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from agentfoundry.constants import QDRANT_PREFER_GRPC, QDRANT_USE_HTTPS
from agentfoundry.settings import Settings
from agentfoundry.storage.postgres import (
    PostgresConnectionPool,
    create_connection_pool,
    verify_postgres_connection,
)
from agentfoundry.storage.qdrant import (
    create_qdrant_client,
    verify_qdrant_connection,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def pool(settings: Settings) -> Iterator[PostgresConnectionPool]:
    connection_pool = create_connection_pool(settings)
    yield connection_pool
    connection_pool.close()


@pytest.fixture
def client(settings: Settings) -> Iterator[QdrantClient]:
    qdrant_client = create_qdrant_client(settings)
    yield qdrant_client
    qdrant_client.close()


def _resource_suffix() -> str:
    run_id = os.environ["AGENTFOUNDRY_TEST_RUN_ID"]
    return re.sub(r"[^a-zA-Z0-9_]", "_", run_id)


def test_postgres_authenticated_tcp_and_sql(
    pool: PostgresConnectionPool,
    settings: Settings,
) -> None:
    verify_postgres_connection(pool, settings)

    with pool.connection(timeout=settings.postgres_pool_timeout_seconds) as connection:
        connection.execute(
            "CREATE TEMP TABLE agentfoundry_integration "
            "(record_id TEXT PRIMARY KEY, payload TEXT NOT NULL) ON COMMIT DROP"
        )
        connection.execute(
            "INSERT INTO agentfoundry_integration (record_id, payload) "
            "VALUES (%s, %s)",
            ("synthetic-record", "stored-value"),
        )
        result = connection.execute(
            "SELECT payload FROM agentfoundry_integration "
            "WHERE record_id = %s",
            ("synthetic-record",),
        ).fetchone()

    assert result == ("stored-value",)


def test_postgres_rejects_incorrect_credentials(settings: Settings) -> None:
    with pytest.raises(psycopg.OperationalError):
        psycopg.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            dbname=settings.postgres_db,
            user=settings.postgres_user,
            password="".join(("intentionally", "incorrect", "password")),
            connect_timeout=settings.postgres_connect_timeout_seconds,
        )


def test_postgres_persistence_after_container_recreation(
    pool: PostgresConnectionPool,
) -> None:
    table = sql.Identifier(f"agentfoundry_persist_{_resource_suffix()}")
    phase = os.environ["AGENTFOUNDRY_TEST_PHASE"]

    with pool.connection() as connection:
        if phase == "seed":
            connection.execute(
                sql.SQL(
                    "CREATE TABLE {} (run_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
                ).format(table)
            )
            connection.execute(
                sql.SQL("INSERT INTO {} (run_id, payload) VALUES (%s, %s)").format(
                    table
                ),
                (_resource_suffix(), "postgres-volume-survived-recreation"),
            )
        elif phase == "verify":
            result = connection.execute(
                sql.SQL("SELECT payload FROM {} WHERE run_id = %s").format(table),
                (_resource_suffix(),),
            ).fetchone()
            assert result == ("postgres-volume-survived-recreation",)
            connection.execute(sql.SQL("DROP TABLE {}").format(table))
        else:
            pytest.fail(f"unsupported integration phase: {phase}")


def test_qdrant_authenticated_client_vector_search_and_cleanup(
    client: QdrantClient,
    settings: Settings,
) -> None:
    verify_qdrant_connection(client)
    collection_name = f"agentfoundry_it_{_resource_suffix()}_search"

    try:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=3,
                distance=models.Distance.COSINE,
            ),
        )
        client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=1,
                    vector=[1.0, 0.0, 0.0],
                    payload={"label": "nearest", "run_id": _resource_suffix()},
                ),
                models.PointStruct(
                    id=2,
                    vector=[0.0, 1.0, 0.0],
                    payload={"label": "other", "run_id": _resource_suffix()},
                ),
            ],
            wait=True,
        )
        result = client.query_points(
            collection_name=collection_name,
            query=[1.0, 0.0, 0.0],
            limit=1,
            with_payload=True,
            timeout=settings.qdrant_timeout_seconds,
        )
        assert result.points[0].payload == {
            "label": "nearest",
            "run_id": _resource_suffix(),
        }
    finally:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)


def test_qdrant_rejects_incorrect_api_key(settings: Settings) -> None:
    invalid_client = QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        https=QDRANT_USE_HTTPS,
        api_key="intentionally-incorrect-api-key",
        timeout=settings.qdrant_timeout_seconds,
        prefer_grpc=QDRANT_PREFER_GRPC,
    )

    try:
        with pytest.raises(ApiException):
            invalid_client.get_collections()
    finally:
        invalid_client.close()


def test_qdrant_persistence_after_container_recreation(
    client: QdrantClient,
    settings: Settings,
) -> None:
    collection_name = f"agentfoundry_it_{_resource_suffix()}_persist"
    phase = os.environ["AGENTFOUNDRY_TEST_PHASE"]

    if phase == "seed":
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=3,
                distance=models.Distance.COSINE,
            ),
        )
        client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=1,
                    vector=[0.0, 0.0, 1.0],
                    payload={
                        "run_id": _resource_suffix(),
                        "payload": "qdrant-volume-survived-recreation",
                    },
                )
            ],
            wait=True,
        )
    elif phase == "verify":
        result = client.query_points(
            collection_name=collection_name,
            query=[0.0, 0.0, 1.0],
            limit=1,
            with_payload=True,
            timeout=settings.qdrant_timeout_seconds,
        )
        assert result.points[0].payload == {
            "run_id": _resource_suffix(),
            "payload": "qdrant-volume-survived-recreation",
        }
        client.delete_collection(collection_name)
    else:
        pytest.fail(f"unsupported integration phase: {phase}")
