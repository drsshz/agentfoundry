from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from agentfoundry.constants import QDRANT_PREFER_GRPC, QDRANT_USE_HTTPS
from agentfoundry.settings import Settings
from agentfoundry.storage.errors import StorageConnectionError


def create_qdrant_client(settings: Settings) -> QdrantClient:
    """Create a Qdrant client without connecting during module import."""
    return QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        https=QDRANT_USE_HTTPS,
        api_key=settings.qdrant_api_key.get_secret_value(),
        timeout=settings.qdrant_timeout_seconds,
        prefer_grpc=QDRANT_PREFER_GRPC,
    )


def verify_qdrant_connection(client: QdrantClient) -> None:
    """Make an authenticated, bounded request to Qdrant."""
    try:
        client.get_collections()
    except ApiException as error:
        error_name = type(error).__name__
        logger.error("Qdrant connectivity check failed ({})", error_name)
        raise StorageConnectionError(
            f"Qdrant connectivity check failed ({error_name})"
        ) from None
