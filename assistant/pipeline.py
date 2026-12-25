"""Validate -> classify -> conditionally invoke the existing raw RAG generator."""

import time
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate

from assistant.schema import AssistantResult, ClassificationDecision, RetrievedSource, StageError
from email_triage import EmailTriage, TRIAGE_PROMPT
from rag.email_retriever import DEFAULT_INDEX_DIR, EmailRetriever
from rag.reply_generator import EmailReplyGenerator, IncomingEmail


class ClassificationOnlyTriage(EmailTriage):
    """Reuse original rules, client and analyze(), omitting only the draft task.

    This adapter changes no standalone classifier source, defaults or benchmark.
    No extra model call is made to remove the unnecessary classification draft.
    """
    def __init__(self, model_name: str = "qwen3:8b", *,
                 base_url: str | None = None, reasoning: bool | None = None):
        super().__init__(model_name=model_name, base_url=base_url, reasoning=reasoning)
        rules, marker, _ = TRIAGE_PROMPT.messages[0].prompt.template.partition("SUGGESTED REPLY RULE:")
        if not marker:
            raise ValueError("Classifier prompt changed; review the classification-only adapter.")
        prompt = ChatPromptTemplate.from_messages([
            ("system", rules + "Return category, action, priority and reason only. Do not draft an email reply."),
            ("human", TRIAGE_PROMPT.messages[1].prompt.template),
        ])
        self.structured_model = self.llm.with_structured_output(ClassificationDecision)
        self.chain = prompt | self.structured_model


class _RetrievalProbe:
    def __init__(self, resolve):
        self.resolve = resolve
        self.seconds = None
        self.hits = []
        self.error = None

    def search_email(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            self.hits = list(self.resolve().search_email(*args, **kwargs))
            return self.hits
        except Exception as exc:
            self.error = exc
            raise
        finally:
            self.seconds = time.perf_counter() - started


class _GenerationProbe:
    def __init__(self, delegate):
        self.delegate = delegate
        self.calls = 0
        self.messages = []
        self.response = None

    def invoke(self, messages, *args, **kwargs):
        self.calls += 1
        self.messages = [{"role": message.type, "content": message.content} for message in messages]
        self.response = self.delegate.invoke(messages, *args, **kwargs)
        return self.response


class EmailAssistant:
    """Request-scoped/single-threaded pipeline with injectable existing components.

    Invocation counts are attempts: one per classifier analyze() (its existing
    single-call contract), plus actual generator llm.invoke attempts. Failures
    are counted; construction/validation/retrieval are not generative calls.
    Caller-supplied resources are never closed here. Use close() or with for
    the lazily opened default retriever. last_audit is private debugging data,
    deliberately excluded from AssistantResult and normal CLI JSON.
    """
    def __init__(self, *, classifier=None, generator=None, retriever=None, persist_dir=DEFAULT_INDEX_DIR):
        self.classifier = classifier
        self.generator = generator
        self.retriever = retriever
        self.persist_dir = Path(persist_dir)
        self._owned_retriever = None
        self.last_audit = {}

    def _resolve_retriever(self, fallback):
        if self.retriever is not None:
            return self.retriever
        if fallback is not None:
            return fallback
        if self._owned_retriever is None:
            if not (self.persist_dir / "chroma.sqlite3").is_file():
                raise FileNotFoundError("Existing Chroma index required; the assistant never builds it.")
            self._owned_retriever = EmailRetriever(self.persist_dir)
        return self._owned_retriever

    def _error(self, result, stage, exc):
        messages = {"validation": "Incoming email is invalid.",
                    "classification": "Email classification failed.",
                    "retrieval": "Historical email retrieval failed.",
                    "generation": "Suggested reply generation failed."}
        result.errors.append(StageError(stage=stage, code=stage + "_failed", message=messages[stage]))
        self.last_audit["errors"].append({"stage": stage, "type": type(exc).__name__, "message": str(exc)})

    @staticmethod
    def _sources(hits, included):
        sources = []
        for rank, (doc, distance) in enumerate(hits, 1):
            source_id = doc.metadata.get("id") or doc.id
            if not isinstance(source_id, str) or not source_id:
                continue  # A malformed source cannot acquire an invented identity.
            fields = {key: doc.metadata.get(key) if isinstance(doc.metadata.get(key), str) else None
                      for key in ("subject", "sender", "date")}
            sources.append(RetrievedSource(email_id=source_id, rank=rank, cosine_distance=float(distance),
                                           included_in_context=source_id in included, **fields))
        return sources

    def process(self, email) -> AssistantResult:
        started = time.perf_counter()
        result = AssistantResult()
        self.last_audit = {"errors": []}
        try:
            try:
                incoming = IncomingEmail.model_validate(email)
            except (TypeError, ValueError) as exc:
                self._error(result, "validation", exc)
                return result
            classification_start = time.perf_counter()
            try:
                if self.classifier is None:
                    self.classifier = ClassificationOnlyTriage()
                result.generative_llm_invocations += 1
                classification = self.classifier.analyze(subject=incoming.subject, body=incoming.body)
                candidate = classification.model_dump() if hasattr(classification, "model_dump") else classification
                decision = ClassificationDecision.model_validate(candidate)
                self.last_audit["classification"] = decision.model_dump(mode="json")
                for field in ("category", "priority", "action", "reason"):
                    setattr(result, field, getattr(decision, field))
            except Exception as exc:
                self._error(result, "classification", exc)
                return result
            finally:
                result.latency_seconds.classification = time.perf_counter() - classification_start
            if result.action != "reply":
                result.processing_status = "completed"
                return result
            result.processing_status = "partial_failure"
            generation_setup_start = time.perf_counter()
            try:
                if self.generator is None:
                    self.generator = EmailReplyGenerator()  # Existing raw RAG, prompt v1.
                generator = self.generator
                original_retriever, original_llm = generator.retriever, generator.llm
            except Exception as exc:
                result.latency_seconds.generation = time.perf_counter() - generation_setup_start
                self._error(result, "generation", exc)
                return result
            retrieval = _RetrievalProbe(lambda: self._resolve_retriever(original_retriever))
            generation = _GenerationProbe(original_llm)
            generator.retriever, generator.llm = retrieval, generation
            generation_start = time.perf_counter()
            payload = None
            try:
                payload = generator.generate(incoming, use_retrieval=True)
                if not isinstance(payload.get("suggested_reply"), str) or not payload["suggested_reply"].strip():
                    raise ValueError("Generator returned no textual draft.")
                result.retrieved_sources = self._sources(retrieval.hits, set(payload.get("context_source_ids", [])))
                result.suggested_reply = payload["suggested_reply"].strip()
                result.rag_used = any(source.included_in_context for source in result.retrieved_sources)
                result.processing_status = "completed"
            except Exception as exc:
                stage = "retrieval" if retrieval.error is not None else "generation"
                self._error(result, stage, exc)
            finally:
                generator.retriever, generator.llm = original_retriever, original_llm
                result.generative_llm_invocations += generation.calls
                result.latency_seconds.retrieval = retrieval.seconds
                if retrieval.error is not None:
                    result.retrieval_status = "failed"
                elif retrieval.seconds is not None:
                    result.retrieval_status = "succeeded" if retrieval.hits else "empty"
                    result.latency_seconds.generation = max(0, time.perf_counter() - generation_start - retrieval.seconds)
                else:
                    result.latency_seconds.generation = time.perf_counter() - generation_start
                if not result.retrieved_sources:
                    try:
                        result.retrieved_sources = self._sources(retrieval.hits, set())
                    except (TypeError, ValueError) as exc:
                        self.last_audit["errors"].append({"stage": "source_projection", "message": str(exc)})
                self.last_audit["generation"] = {
                    "result": payload, "prompt_messages": generation.messages,
                    "raw_response": generation.response.model_dump(mode="json") if hasattr(generation.response, "model_dump") else None,
                    "retrieved_emails": [{"id": doc.metadata.get("id") or doc.id, "metadata": doc.metadata,
                                           "email_text": doc.page_content, "cosine_distance": float(distance)}
                                          for doc, distance in retrieval.hits],
                }
            return result
        finally:
            result.latency_seconds.total = time.perf_counter() - started

    def close(self):
        if self._owned_retriever is not None:
            self._owned_retriever.close()
            self._owned_retriever = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
