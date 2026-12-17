from loguru import logger

from agentfoundry.logging import configure_logging
from agentfoundry.settings import Settings
from agentfoundry.storage.errors import StorageConnectionError
from agentfoundry.storage.postgres import (
    PostgresConnectionPool,
    create_connection_pool,
    verify_postgres_connection,
)
from agentfoundry.storage.qdrant import (
    create_qdrant_client,
    verify_qdrant_connection,
)


def main() -> None:
    settings = Settings()
    configure_logging(settings)
    logger.info("Starting AgentFoundry")

    pool: PostgresConnectionPool | None = None
    qdrant_client = None
    try:
        pool = create_connection_pool(settings)
        verify_postgres_connection(pool, settings)

        qdrant_client = create_qdrant_client(settings)
        verify_qdrant_connection(qdrant_client)

        logger.info("PostgreSQL and Qdrant connectivity verified")
    except StorageConnectionError as error:
        logger.error("Storage startup check failed: {}", error)
        raise SystemExit(1) from error
    finally:
        if qdrant_client is not None:
            qdrant_client.close()
        if pool is not None:
            pool.close()

    print("Hello from agentfoundry!")
