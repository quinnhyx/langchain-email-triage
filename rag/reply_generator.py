"""Independent suggested-reply generation; never classifies or sends email."""

import json

from langchain_ollama import ChatOllama
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag.generation_prompts import PROMPT_VERSIONS, REPLY_PROMPT


GENERATION_SETTINGS = {
    "model": "qwen3:8b", "temperature": 0, "reasoning": False, "num_predict": 512,
}




class IncomingEmail(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    subject: str = Field(min_length=1, max_length=500)
    sender: str = Field(min_length=1, max_length=320)
    body: str = Field(min_length=1, max_length=20000)
    metadata: dict = Field(default_factory=dict)

    @field_validator("subject", "sender", "body")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Incoming email fields must not be blank.")
        return value


def build_context(hits, max_context_chars=6000, max_email_chars=1800):
    """Return (exact JSON context, included source IDs) within a character budget.

    Preserve retrieval ranking. Clip text, never slice serialized JSON. Metadata
    is selected rather than copying arbitrary fields. A source whose header
    cannot fit is omitted; all hits remain inspectable in the generation result.
    """
    for value in (max_context_chars, max_email_chars):
        if type(value) is not int or value < 2:
            raise ValueError("Context limits must be integers of at least 2.")
    records = []
    included_ids = []
    for document, distance in hits:
        source_id = document.metadata.get("id") or document.id
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("Retrieved documents must have a stable source email ID.")
        record = {
            "source_email_id": source_id,
            "cosine_distance": float(distance),
            "metadata": {key: document.metadata[key] for key in
                         ("thread_id", "sender", "recipient", "subject", "date")
                         if key in document.metadata},
            "email_text": "",
            "truncated": True,
        }
        # Budget the JSON escaping too: quotes/newlines/non-ASCII remain valid.
        text = document.page_content[:max_email_chars]
        while text:
            record["email_text"] = text
            record["truncated"] = len(text) < len(document.page_content)
            candidate = json.dumps(records + [record], ensure_ascii=False)
            if len(candidate) <= max_context_chars:
                records.append(record.copy())
                included_ids.append(source_id)
                break
            text = text[:max(0, len(text) - max(1, len(candidate) - max_context_chars))]
        if not text:
            break
    return json.dumps(records, ensure_ascii=False), included_ids


class EmailReplyGenerator:
    def __init__(self, retriever=None, *, llm=None, base_url="http://localhost:11434",
                 model_name=None, k=3, max_context_chars=6000, max_email_chars=1800,
                 prompt_version="v1"):
        if prompt_version not in PROMPT_VERSIONS:
            raise ValueError(f"Unknown prompt version: {prompt_version}")
        self.prompt_version = prompt_version
        self.prompt = PROMPT_VERSIONS[prompt_version]
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer.")
        for value in (max_context_chars, max_email_chars):
            if type(value) is not int or value < 2:
                raise ValueError("Context limits must be integers of at least 2.")
        self.retriever = retriever
        settings = dict(GENERATION_SETTINGS)
        if model_name is not None:
            settings["model"] = model_name
        self.llm = llm if llm is not None else ChatOllama(
            **settings, base_url=base_url, client_kwargs={"timeout": 180.0}
        )
        self.k = k
        self.max_context_chars = max_context_chars
        self.max_email_chars = max_email_chars

    def generate(self, email, *, use_retrieval=True, metadata_filter=None):
        """Generate a draft plus exact context and retrieval audit information.

        Explicit filters take precedence. Otherwise only an explicitly supplied
        nonblank thread_id is used; no sender/thread extraction is performed.
        No reliable filter -> unfiltered search. Zero filtered hits -> empty
        context, NOT an automatic relaxation of an explicitly requested filter.
        Retriever lifecycle belongs to caller; no index() call is made here.
        """
        incoming = IncomingEmail.model_validate(email)
        if type(use_retrieval) is not bool:
            raise ValueError("use_retrieval must be a boolean.")
        if metadata_filter is not None and not isinstance(metadata_filter, dict):
            raise ValueError("metadata_filter must be a dict or None.")
        hits = []
        applied_filter = None
        filter_source = "retrieval disabled"
        if use_retrieval:
            if self.retriever is None:
                raise ValueError("RAG mode requires an existing EmailRetriever.")
            if metadata_filter:
                applied_filter = metadata_filter
                filter_source = "explicit caller filter"
            else:
                thread_id = incoming.metadata.get("thread_id")
                if isinstance(thread_id, str) and thread_id.strip():
                    applied_filter = {"thread_id": thread_id}
                    filter_source = "explicit incoming thread_id"
                else:
                    filter_source = "fallback: no reliable filter; unfiltered semantic search"
            hits = self.retriever.search_email(
                incoming.subject, incoming.body, k=self.k, metadata_filter=applied_filter
            )
        context, source_ids = build_context(hits, self.max_context_chars, self.max_email_chars)
        # Transport metadata controls retrieval, not generation instructions.
        incoming_json = json.dumps(incoming.model_dump(exclude={"metadata"}), ensure_ascii=False)
        messages = self.prompt.format_messages(incoming_email=incoming_json, context=context)
        response = self.llm.invoke(messages)
        if not isinstance(response.content, str) or not response.content.strip():
            raise RuntimeError("Ollama returned no textual suggested reply.")
        if response.response_metadata.get("done_reason") == "length":
            raise RuntimeError("Generation reached its output limit; the draft may be incomplete.")
        return {
            "mode": "rag" if use_retrieval else "no-rag",
            "prompt_version": self.prompt_version,
            "incoming_email": incoming.model_dump(),
            "applied_filter": applied_filter,
            "filter_source": filter_source,
            "retrieved_emails": [
                {"id": doc.metadata.get("id") or doc.id,
                 "cosine_distance": float(distance), "metadata": doc.metadata,
                 "included_in_context": (doc.metadata.get("id") or doc.id) in source_ids}
                for doc, distance in hits
            ],
            "context": context,
            "context_chars": len(context),
            "context_source_ids": source_ids,
            "suggested_reply": response.content.strip(),
        }
