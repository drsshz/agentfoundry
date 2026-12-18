"""One-shot initializer for persistent local model caches."""

import json
import os
import time
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import cast

from loguru import logger

from agentfoundry.inference.errors import InferenceServiceError
from agentfoundry.inference.ollama import OllamaClient
from agentfoundry.settings import Settings


def required_ollama_models(settings: Settings) -> set[str]:
    return {
        settings.ollama_chat_model,
        settings.ollama_embedding_model,
        settings.ollama_code_model,
    }


def wait_for_ollama(client: OllamaClient, timeout_seconds: float) -> None:
    """Wait for the daemon API, honoring the bounded startup timeout."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise InferenceServiceError(
                "Ollama did not become ready before the startup timeout"
            )
        try:
            client.verify_connection(timeout_seconds=min(5.0, remaining))
            return
        except InferenceServiceError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise InferenceServiceError(
                    "Ollama did not become ready before the startup timeout"
                ) from None
            time.sleep(min(2.0, remaining))


def initialize_ollama_models(client: OllamaClient, settings: Settings) -> None:
    """Download only missing required tags, then verify the final inventory."""
    required = required_ollama_models(settings)
    available = {model.name for model in client.list_models()}
    for model_name in sorted(required - available):
        logger.info("Pulling missing Ollama model {}", model_name)
        client.pull_model(model_name)
    client.require_models(required)


def initialize_decider_model(settings: Settings) -> Path:
    """Download pinned Decider and base checkpoints into the shared HF cache."""
    huggingface_hub = import_module("huggingface_hub")
    snapshot_download = cast(
        Callable[..., str],
        huggingface_hub.snapshot_download,
    )

    cache_dir = settings.huggingface_cache_path / "hub"
    checkpoint_path = Path(
        snapshot_download(
            repo_id=settings.decider_model_name,
            revision=settings.decider_model_revision,
            cache_dir=str(cache_dir),
        )
    )
    base_path = Path(
        snapshot_download(
            repo_id=settings.decider_base_model_name,
            revision=settings.decider_base_model_revision,
            cache_dir=str(cache_dir),
        )
    )
    validate_decider_snapshot(checkpoint_path, base_path, settings)

    stable_path = settings.decider_model_cache_path / "checkpoint"
    stable_path.parent.mkdir(parents=True, exist_ok=True)
    target = checkpoint_path.resolve()
    if stable_path.is_symlink():
        if stable_path.resolve() != target:
            raise RuntimeError("Decider cache path points to an unexpected revision")
    elif stable_path.exists():
        raise RuntimeError("Decider cache path exists and is not the pinned snapshot")
    else:
        os.symlink(target, stable_path)
    logger.info(
        "Decider checkpoint and base model are cached at pinned revisions {} and {}",
        settings.decider_model_revision,
        settings.decider_base_model_revision,
    )
    return stable_path


def validate_decider_snapshot(
    checkpoint_path: Path,
    base_path: Path,
    settings: Settings,
) -> None:
    required_files = (
        "strands_decider_config.json",
        "provenance.json",
        "head.safetensors",
        "lora/adapter_config.json",
        "lora/adapter_model.safetensors",
    )
    missing = [name for name in required_files if not (checkpoint_path / name).is_file()]
    if missing:
        raise RuntimeError(
            f"Pinned Decider snapshot is missing required files: {', '.join(missing)}"
        )
    if not (base_path / "config.json").is_file():
        raise RuntimeError("Pinned Decider base model is missing config.json")
    provenance = cast(
        dict[str, object],
        json.loads((checkpoint_path / "provenance.json").read_text()),
    )
    if (
        provenance.get("base_model") != settings.decider_base_model_name
        or provenance.get("base_model_revision")
        != settings.decider_base_model_revision
    ):
        raise RuntimeError("Pinned Decider checkpoint has unexpected base model metadata")


def initialize(settings: Settings) -> None:
    with OllamaClient(settings) as client:
        wait_for_ollama(client, settings.ollama_startup_timeout_seconds)
        initialize_ollama_models(client, settings)
    initialize_decider_model(settings)


def main() -> None:
    settings = Settings()
    try:
        initialize(settings)
    except (InferenceServiceError, OSError, RuntimeError, ValueError) as error:
        logger.error("Local model initialization failed ({})", type(error).__name__)
        raise SystemExit(1) from None
    logger.info("All required local models are initialized")
