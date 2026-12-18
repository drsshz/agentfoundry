"""HTTP clients for local model services."""

from agentfoundry.inference.decider import (
    DeciderClient,
    IntentCategory,
    IntentDecision,
)
from agentfoundry.inference.ollama import OllamaClient

__all__ = ["DeciderClient", "IntentCategory", "IntentDecision", "OllamaClient"]
