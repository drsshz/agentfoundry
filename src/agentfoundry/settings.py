from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENTFOUNDRY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal[
        "development", "production", "test"
    ] = "development"

    log_level: Literal[
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    ] = "INFO"

    log_json: bool = False

    postgres_host: str = Field(default="postgres", min_length=1)
    postgres_port: int = Field(default=5432, gt=0, le=65535)
    postgres_db: str = Field(default="agentfoundry", min_length=1)
    postgres_user: str = Field(default="agentfoundry", min_length=1)
    postgres_password: SecretStr = Field(
        default=SecretStr("agentfoundry-dev-only"), min_length=1
    )
    postgres_connect_timeout_seconds: int = Field(
        default=5, gt=0, le=60
    )
    postgres_pool_timeout_seconds: float = Field(
        default=5.0, gt=0, le=60
    )

    qdrant_host: str = Field(default="qdrant", min_length=1)
    qdrant_port: int = Field(default=6333, gt=0, le=65535)
    qdrant_api_key: SecretStr = Field(
        default=SecretStr("agentfoundry-dev-qdrant-key"), min_length=1
    )
    qdrant_timeout_seconds: int = Field(default=5, gt=0, le=60)
