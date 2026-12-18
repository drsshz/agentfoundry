from pathlib import Path
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr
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

    ollama_host: str = Field(default="ollama", min_length=1)
    ollama_port: int = Field(default=11434, gt=0, le=65535)
    ollama_base_url: AnyHttpUrl | None = None
    ollama_chat_model: str = Field(
        default="mistral:7b-instruct-v0.3-q4_K_M", min_length=1
    )
    ollama_embedding_model: str = Field(
        default="nomic-embed-text:v1.5", min_length=1
    )
    ollama_code_model: str = Field(
        default="qwen2.5-coder:7b-instruct-q4_K_M", min_length=1
    )
    ollama_connect_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    ollama_timeout_seconds: float = Field(default=600.0, gt=0, le=3600)
    ollama_pull_timeout_seconds: float = Field(
        default=7200.0, gt=0, le=86400
    )
    ollama_startup_timeout_seconds: float = Field(
        default=300.0, gt=0, le=3600
    )
    ollama_num_threads: int = Field(default=4, gt=0, le=64)
    ollama_context_tokens: int = Field(default=2048, ge=128, le=131072)
    ollama_max_generation_tokens: int = Field(default=256, gt=0, le=8192)
    embedding_dimensions: int = Field(default=768, gt=0, le=8192)

    decider_host: str = Field(default="decider", min_length=1)
    decider_port: int = Field(default=8000, gt=0, le=65535)
    decider_model_name: str = Field(
        default="StrandsAgents/strands-decider-2B-qwen3.5-v1-2610",
        min_length=1,
    )
    decider_model_revision: str = Field(
        default="4d27d8d7edcfd6616806c8684e20e2673684e283",
        pattern=r"^[0-9a-f]{40}$",
    )
    decider_base_model_name: str = Field(
        default="Qwen/Qwen3.5-2B-Base", min_length=1
    )
    decider_base_model_revision: str = Field(
        default="b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
        pattern=r"^[0-9a-f]{40}$",
    )
    decider_model_cache_path: Path = Field(
        default=Path("/var/cache/huggingface/agentfoundry-decider")
    )
    huggingface_cache_path: Path = Field(
        default=Path("/var/cache/huggingface")
    )
    decider_connect_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    decider_timeout_seconds: float = Field(default=60.0, gt=0, le=3600)

    @property
    def ollama_api_base_url(self) -> str:
        if self.ollama_base_url is not None:
            return str(self.ollama_base_url).rstrip("/")
        return f"http://{self.ollama_host}:{self.ollama_port}"
