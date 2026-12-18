import psycopg
from loguru import logger
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool, PoolTimeout

from agentfoundry.constants import (
    APPLICATION_NAME,
    POSTGRES_POOL_MAX_SIZE,
    POSTGRES_POOL_MIN_SIZE,
)
from agentfoundry.settings import Settings
from agentfoundry.storage.errors import StorageConnectionError

type PostgresConnectionPool = ConnectionPool[Connection[TupleRow]]


def connection_options(settings: Settings) -> dict[str, str | int]:
    return {
        "host": settings.postgres_host,
        "port": settings.postgres_port,
        "dbname": settings.postgres_db,
        "user": settings.postgres_user,
        "password": settings.postgres_password.get_secret_value(),
        "connect_timeout": settings.postgres_connect_timeout_seconds,
        "application_name": APPLICATION_NAME,
    }


def create_connection_pool(settings: Settings) -> PostgresConnectionPool:
    """Create and open a bounded PostgreSQL connection pool."""
    pool: PostgresConnectionPool = ConnectionPool(
        conninfo="",
        kwargs=connection_options(settings),
        min_size=POSTGRES_POOL_MIN_SIZE,
        max_size=POSTGRES_POOL_MAX_SIZE,
        timeout=settings.postgres_pool_timeout_seconds,
        reconnect_timeout=settings.postgres_pool_timeout_seconds,
        open=False,
    )

    try:
        pool.open(
            wait=True,
            timeout=settings.postgres_pool_timeout_seconds,
        )
    except (psycopg.Error, PoolTimeout) as error:
        pool.close()
        error_name = type(error).__name__
        logger.error("PostgreSQL connection pool startup failed ({})", error_name)
        raise StorageConnectionError(
            f"PostgreSQL connection pool startup failed ({error_name})"
        ) from None

    return pool


def verify_postgres_connection(
    pool: PostgresConnectionPool,
    settings: Settings,
) -> None:
    """Run a bounded SQL query to verify authenticated database access."""
    try:
        with pool.connection(
            timeout=settings.postgres_pool_timeout_seconds,
        ) as connection:
            result = connection.execute("SELECT 1").fetchone()
    except (psycopg.Error, PoolTimeout) as error:
        error_name = type(error).__name__
        logger.error("PostgreSQL connectivity check failed ({})", error_name)
        raise StorageConnectionError(
            f"PostgreSQL connectivity check failed ({error_name})"
        ) from None

    if result != (1,):
        logger.error("PostgreSQL connectivity check returned an unexpected result")
        raise StorageConnectionError(
            "PostgreSQL connectivity check returned an unexpected result"
        )
