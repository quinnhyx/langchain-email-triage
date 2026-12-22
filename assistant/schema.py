"""Frontend-facing result; model prompts and raw responses belong in a separate audit."""

from copy import deepcopy
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from email_triage import EmailAnalysis


# Reuse production labels/field validation without another enum definition.
Category = EmailAnalysis.model_fields["category"].annotation
Action = EmailAnalysis.model_fields["action"].annotation
Priority = EmailAnalysis.model_fields["priority"].annotation
ClassificationDecision = create_model(
    "ClassificationDecision", **{
        name: (EmailAnalysis.model_fields[name].annotation, deepcopy(EmailAnalysis.model_fields[name]))
        for name in ("category", "action", "priority", "reason")
    })


class PublicModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class StageError(PublicModel):
    stage: Literal["validation", "classification", "retrieval", "generation"]
    code: str
    message: str


class LatencySeconds(PublicModel):
    classification: float | None = Field(default=None, ge=0)
    retrieval: float | None = Field(default=None, ge=0)
    generation: float | None = Field(default=None, ge=0)
    total: float = Field(default=0, ge=0)


class RetrievedSource(PublicModel):
    email_id: str
    rank: int = Field(ge=1)
    cosine_distance: float
    subject: str | None = None
    sender: str | None = None
    date: str | None = None
    included_in_context: bool = False


class AssistantResult(PublicModel):
    category: Category | None = None
    priority: Priority | None = None
    action: Action | None = None
    reason: str | None = None
    suggested_reply: str | None = None
    rag_used: bool = False
    retrieved_sources: list[RetrievedSource] = Field(default_factory=list)
    retrieval_status: Literal["skipped", "succeeded", "empty", "failed"] = "skipped"
    processing_status: Literal["completed", "partial_failure", "failed"] = "failed"
    errors: list[StageError] = Field(default_factory=list)
    latency_seconds: LatencySeconds = Field(default_factory=LatencySeconds)
    generative_llm_invocations: int = Field(default=0, ge=0)
