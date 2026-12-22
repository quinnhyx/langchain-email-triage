"""Deterministic email assistant orchestration; no sending or web integration."""

from assistant.pipeline import EmailAssistant
from assistant.schema import AssistantResult

__all__ = ["EmailAssistant", "AssistantResult"]
