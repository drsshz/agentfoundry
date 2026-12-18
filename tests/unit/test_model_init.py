from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType
from typing import cast

import pytest

from agentfoundry import model_init
from agentfoundry.inference.errors import InferenceServiceError
from agentfoundry.inference.ollama import OllamaClient, OllamaModel
from agentfoundry.settings import Settings


class FakeOllama:
    def __init__(self, names: set[str]) -> None:
        self.names = names
        self.pulled: list[str] = []
        self.connection_checks = 0

    def verify_connection(self, *, timeout_seconds: float | None = None) -> None:
        del timeout_seconds
        self.connection_checks += 1

    def list_models(self) -> list[OllamaModel]:
        return [OllamaModel(name=name) for name in sorted(self.names)]

    def pull_model(self, name: str) -> None:
        self.pulled.append(name)
        self.names.add(name)

    def require_models(self, names: set[str]) -> None:
        if names - self.names:
            raise InferenceServiceError("missing model")


def test_required_ollama_models_are_deduplicated() -> None:
    settings = Settings(ollama_code_model="nomic-embed-text:v1.5")
    assert model_init.required_ollama_models(settings) == {
        "mistral:7b-instruct-v0.3-q4_K_M",
        "nomic-embed-text:v1.5",
    }


def test_initialize_ollama_models_pulls_only_missing_models() -> None:
    settings = Settings()
    existing = {settings.ollama_chat_model}
    client = FakeOllama(existing)

    model_init.initialize_ollama_models(cast(model_init.OllamaClient, client), settings)

    assert client.pulled == sorted(
        {
            settings.ollama_embedding_model,
            settings.ollama_code_model,
        }
    )
    assert client.names == model_init.required_ollama_models(settings)


def test_initialize_ollama_models_skips_complete_cache() -> None:
    settings = Settings()
    client = FakeOllama(model_init.required_ollama_models(settings))

    model_init.initialize_ollama_models(cast(model_init.OllamaClient, client), settings)

    assert client.pulled == []


def test_wait_for_ollama_returns_when_ready() -> None:
    client = FakeOllama(set())
    model_init.wait_for_ollama(cast(model_init.OllamaClient, client), 1)
    assert client.connection_checks == 1


def test_wait_for_ollama_raises_when_timeout_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeOllama(set())

    def not_ready(*, timeout_seconds: float | None = None) -> None:
        del timeout_seconds
        client.connection_checks += 1
        raise InferenceServiceError("offline")

    client.verify_connection = not_ready
    time_values = iter([0.0, 0.0, 0.0, 0.0, 1.0])

    def fake_monotonic() -> float:
        return next(time_values, 1.0)

    def fake_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(model_init.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(model_init.time, "sleep", fake_sleep)

    with pytest.raises(InferenceServiceError, match="startup timeout"):
        model_init.wait_for_ollama(cast(model_init.OllamaClient, client), 1)
    assert client.connection_checks == 2


def test_initialize_runs_ollama_and_decider_setup_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings()
    events: list[str] = []

    class ClientContext(FakeOllama):
        def __enter__(self) -> ClientContext:
            events.append("open")
            return self

        def __exit__(self, *_: object) -> None:
            events.append("close")

    context = ClientContext(set())

    def fake_create_client(_settings: Settings) -> OllamaClient:
        return cast(OllamaClient, context)

    def fake_wait(_client: OllamaClient, _timeout: float) -> None:
        events.append("wait")

    def fake_initialize_ollama(_client: OllamaClient, _settings: Settings) -> None:
        events.append("ollama models")

    def fake_initialize_decider(_settings: Settings) -> Path:
        events.append("decider model")
        return Path("checkpoint")

    monkeypatch.setattr(model_init, "OllamaClient", fake_create_client)
    monkeypatch.setattr(model_init, "wait_for_ollama", fake_wait)
    monkeypatch.setattr(model_init, "initialize_ollama_models", fake_initialize_ollama)
    monkeypatch.setattr(model_init, "initialize_decider_model", fake_initialize_decider)

    model_init.initialize(settings)

    assert events == ["open", "wait", "ollama models", "close", "decider model"]


def test_model_init_main_logs_success_and_exits_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)

    def succeed(_settings: Settings) -> None:
        return None

    def fail(_settings: Settings) -> None:
        raise RuntimeError("private detail")

    monkeypatch.setattr(model_init, "initialize", succeed)
    model_init.main()
    monkeypatch.setattr(model_init, "initialize", fail)
    with pytest.raises(SystemExit) as raised:
        model_init.main()
    assert raised.value.code == 1


def test_initialize_decider_downloads_pinned_snapshots_and_builds_stable_link(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = Settings(
        huggingface_cache_path=tmp_path / "hf",
        decider_model_cache_path=tmp_path / "hf" / "agentfoundry-decider",
    )
    snapshots = tmp_path / "snapshots"
    checkpoint = snapshots / "decider"
    base = snapshots / "base"
    for path in (
        checkpoint / "lora",
        base,
    ):
        path.mkdir(parents=True)
    for name in (
        "strands_decider_config.json",
        "head.safetensors",
        "lora/adapter_config.json",
        "lora/adapter_model.safetensors",
    ):
        target = checkpoint / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    (checkpoint / "provenance.json").write_text(
        json.dumps(
            {
                "base_model": settings.decider_base_model_name,
                "base_model_revision": settings.decider_base_model_revision,
            }
        )
    )
    (base / "config.json").touch()
    calls: list[tuple[str, str, str]] = []

    def snapshot_download(*, repo_id: str, revision: str, cache_dir: str) -> str:
        calls.append((repo_id, revision, cache_dir))
        return str(checkpoint if repo_id == settings.decider_model_name else base)

    module = ModuleType("huggingface_hub")
    module.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", module)

    result = model_init.initialize_decider_model(settings)

    assert result == settings.decider_model_cache_path / "checkpoint"
    assert result.is_symlink()
    assert result.resolve() == checkpoint.resolve()
    assert calls == [
        (
            settings.decider_model_name,
            settings.decider_model_revision,
            str(settings.huggingface_cache_path / "hub"),
        ),
        (
            settings.decider_base_model_name,
            settings.decider_base_model_revision,
            str(settings.huggingface_cache_path / "hub"),
        ),
    ]


def test_initialize_decider_rejects_mismatched_metadata_and_existing_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = Settings(
        huggingface_cache_path=tmp_path / "hf",
        decider_model_cache_path=tmp_path / "hf" / "agentfoundry-decider",
    )
    checkpoint = tmp_path / "snapshots" / "decider"
    base = tmp_path / "snapshots" / "base"
    (checkpoint / "lora").mkdir(parents=True)
    base.mkdir(parents=True)
    for name in (
        "strands_decider_config.json",
        "head.safetensors",
        "lora/adapter_config.json",
        "lora/adapter_model.safetensors",
    ):
        target = checkpoint / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    (checkpoint / "provenance.json").write_text(
        json.dumps({"base_model": "unexpected", "base_model_revision": "unknown"})
    )
    (base / "config.json").touch()
    module = ModuleType("huggingface_hub")
    module.snapshot_download = lambda **kwargs: str(  # type: ignore[attr-defined]
        checkpoint if kwargs["repo_id"] == settings.decider_model_name else base
    )
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", module)

    with pytest.raises(RuntimeError, match="unexpected base model metadata"):
        model_init.initialize_decider_model(settings)


def test_decider_snapshot_rejects_missing_files_and_base_config(
    tmp_path: Path,
) -> None:
    settings = Settings()
    checkpoint = tmp_path / "checkpoint"
    base = tmp_path / "base"
    checkpoint.mkdir()
    base.mkdir()

    with pytest.raises(RuntimeError, match="missing required files"):
        model_init.validate_decider_snapshot(checkpoint, base, settings)

    for name in (
        "strands_decider_config.json",
        "provenance.json",
        "head.safetensors",
        "lora/adapter_config.json",
        "lora/adapter_model.safetensors",
    ):
        target = checkpoint / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    (checkpoint / "provenance.json").write_text(
        json.dumps(
            {
                "base_model": settings.decider_base_model_name,
                "base_model_revision": settings.decider_base_model_revision,
            }
        )
    )
    with pytest.raises(RuntimeError, match="missing config"):
        model_init.validate_decider_snapshot(checkpoint, base, settings)


def test_decider_snapshot_rejects_unexpected_existing_stable_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = Settings(
        huggingface_cache_path=tmp_path / "hf",
        decider_model_cache_path=tmp_path / "hf" / "agentfoundry-decider",
    )
    checkpoint = tmp_path / "snapshots" / "decider"
    base = tmp_path / "snapshots" / "base"
    (checkpoint / "lora").mkdir(parents=True)
    base.mkdir(parents=True)
    for name in (
        "strands_decider_config.json",
        "head.safetensors",
        "lora/adapter_config.json",
        "lora/adapter_model.safetensors",
    ):
        target = checkpoint / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    (checkpoint / "provenance.json").write_text(
        json.dumps(
            {
                "base_model": settings.decider_base_model_name,
                "base_model_revision": settings.decider_base_model_revision,
            }
        )
    )
    (base / "config.json").touch()
    stable_path = settings.decider_model_cache_path / "checkpoint"
    stable_path.parent.mkdir(parents=True)
    stable_path.mkdir()
    module = ModuleType("huggingface_hub")
    module.snapshot_download = lambda **kwargs: str(  # type: ignore[attr-defined]
        checkpoint if kwargs["repo_id"] == settings.decider_model_name else base
    )
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", module)

    with pytest.raises(RuntimeError, match="not the pinned snapshot"):
        model_init.initialize_decider_model(settings)
