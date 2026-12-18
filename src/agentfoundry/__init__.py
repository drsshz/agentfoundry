from argparse import ArgumentParser
from time import perf_counter

from loguru import logger

from agentfoundry.inference.decider import DeciderClient
from agentfoundry.inference.errors import InferenceServiceError
from agentfoundry.inference.ollama import OllamaClient
from agentfoundry.logging import configure_logging
from agentfoundry.routing import route_request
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


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser(prog="agentfoundry")
    parser.add_argument(
        "--route", metavar="TEXT", help="Classify a request as chat, rag, or code"
    )
    args = parser.parse_args(argv)
    settings = Settings()
    configure_logging(settings)
    if args.route is not None:
        try:
            with DeciderClient(settings) as client:
                start = perf_counter()
                route, confidence = route_request(args.route, client)
                elapsed = perf_counter() - start
        except InferenceServiceError as error:
            raise SystemExit(f"Intent classification failed: {error}") from None
        print(f"route={route} confidence={confidence} latency={elapsed:.3f}s")
        return

    logger.info("Starting AgentFoundry")

    pool: PostgresConnectionPool | None = None
    qdrant_client = None
    ollama_client: OllamaClient | None = None
    decider_client: DeciderClient | None = None
    try:
        pool = create_connection_pool(settings)
        verify_postgres_connection(pool, settings)

        qdrant_client = create_qdrant_client(settings)
        verify_qdrant_connection(qdrant_client)

        ollama_client = OllamaClient(settings)
        ollama_client.verify_connection()
        ollama_client.require_models(
            {
                settings.ollama_chat_model,
                settings.ollama_embedding_model,
                settings.ollama_code_model,
            }
        )

        decider_client = DeciderClient(settings)
        decider_client.verify_connection()

        logger.info("Storage and local inference connectivity verified")
    except (StorageConnectionError, InferenceServiceError) as error:
        logger.error("Startup check failed: {}", error)
        raise SystemExit(1) from error
    finally:
        if decider_client is not None:
            decider_client.close()
        if ollama_client is not None:
            ollama_client.close()
        if qdrant_client is not None:
            qdrant_client.close()
        if pool is not None:
            pool.close()

    print("Hello from agentfoundry!")
