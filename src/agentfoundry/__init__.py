from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from time import perf_counter

import psycopg
from loguru import logger
from pypdf.errors import DependencyError, PyPdfError
from qdrant_client.http.exceptions import ApiException

from agentfoundry.inference.decider import DeciderClient
from agentfoundry.inference.errors import InferenceServiceError
from agentfoundry.inference.ollama import OllamaClient
from agentfoundry.logging import configure_logging
from agentfoundry.rag import ask, ingest_pdf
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--route", metavar="TEXT", help="Classify a request as chat, rag, or code"
    )
    mode.add_argument("--ingest", type=Path, metavar="PDF", help="Index a PDF")
    mode.add_argument("--ask", metavar="QUESTION", help="Ask about indexed PDFs")
    mode.add_argument("--run", metavar="TEXT", help="Route and execute a workflow request")
    mode.add_argument(
        "--resume",
        choices=("approve", "apply", "reject"),
        help="Approve proposal generation, apply the reviewed patch, or reject either step",
    )
    parser.add_argument("--thread-id", help="Persistent thread for --run or --resume")
    args = parser.parse_args(argv)
    settings = Settings()
    configure_logging(settings)
    if args.run is not None or args.resume is not None:
        from agentfoundry.workflow import run_workflow

        if not args.thread_id or not args.thread_id.strip():
            parser.error("--run and --resume require a non-empty --thread-id")
        try:
            print(run_workflow(settings, args.thread_id.strip(), args.run, args.resume))
        except (psycopg.Error, ApiException) as error:
            raise SystemExit(f"Workflow storage failed ({type(error).__name__})") from None
        except (ValueError, InferenceServiceError) as error:
            raise SystemExit(f"Workflow failed: {error}") from None
        return
    if args.thread_id is not None:
        parser.error("--thread-id requires --run or --resume")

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

    if args.ingest is not None or args.ask is not None:
        start = perf_counter()
        try:
            with (
                closing(create_qdrant_client(settings)) as qdrant,
                OllamaClient(settings) as ollama,
            ):
                if args.ingest is not None:
                    result = ingest_pdf(args.ingest, settings, qdrant, ollama)
                else:
                    result = ask(args.ask, settings, qdrant, ollama)
        except ApiException as error:
            raise SystemExit(f"Qdrant failed ({type(error).__name__})") from None
        except (OSError, PyPdfError, DependencyError) as error:
            raise SystemExit(f"Could not read PDF: {error}") from None
        except (ValueError, InferenceServiceError) as error:
            raise SystemExit(f"Document request failed: {error}") from None
        logger.info("Document request total={:.3f}s", perf_counter() - start)
        print(result)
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
