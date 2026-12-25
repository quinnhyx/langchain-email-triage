"""Deterministic email assistant orchestration; no sending or web integration."""

from assistant.pipeline import ClassificationOnlyTriage, EmailAssistant
from assistant.schema import (
    AssistantResult, ClassificationDecision, LatencySeconds, RetrievedSource, StageError,
)

__all__ = [
    "ClassificationOnlyTriage", "EmailAssistant", "AssistantResult",
    "ClassificationDecision", "LatencySeconds", "RetrievedSource", "StageError",
]
