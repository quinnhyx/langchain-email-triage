# langchain-email-triage

Local email classification, historical retrieval, suggested-reply generation,
and separate evaluation tools using LangChain, Ollama and Chroma.
Replies are drafts for human review; nothing is automatically sent.

## Project structure

```text
langchain-email-triage/
├── email_triage.py                  # Existing classification API and prompt
├── assistant/
│   ├── __init__.py
│   ├── schema.py                    # Unified frontend-facing result
│   ├── pipeline.py                  # Deterministic classification/action routing
│   └── cli.py                       # Unified JSON CLI; no sending
├── rag/
│   ├── __init__.py
│   ├── email_retriever.py           # Persistent retrieval and metadata filters
│   ├── reply_generator.py           # Independent RAG/no-RAG reply generation
│   ├── generation_prompts.py        # Frozen v1 and explicit experimental v2
│   ├── generate_reply.py            # Reply CLI
│   ├── historical_emails.py         # 26 synthetic emails and 8 retrieval queries
│   └── chroma_db/                   # Existing local index; gitignored
├── evaluation/
│   ├── __init__.py
│   ├── classification_cases.py      # Frozen 45-email classification benchmark
│   ├── triage.py                    # Classification evaluation and prediction cache
│   ├── retrieval.py                 # Retrieval CLI, metrics and mode comparison
│   ├── generation.py                # Paired generation evaluation and reporting
│   ├── generation_metrics.py        # Deterministic diagnostics
│   ├── prompt_comparison.py         # Saved-run comparison; no generation calls
│   ├── generation_holdout_cases.json # Separate prompt-generalization holdout
│   └── generation_cases.json        # 14 generation evaluation cases
├── tests/
│   ├── __init__.py
│   ├── test_evaluation.py
│   ├── test_assistant.py
│   ├── test_generation_evaluation.py
│   ├── test_reply_generator.py
│   ├── test_prompt_versions.py
│   └── test_retriever_unit.py
├── docs/
│   ├── RAG_GENERATION.md
│   ├── PROMPT_OPTIMIZATION.md
│   └── GENERATION_EVALUATION.md
├── examples/
│   └── incoming_trip.json
├── results/                        # Local generated outputs; gitignored
├── requirements.txt
└── .gitignore
```

Evaluation datasets are reference fixtures, not executable tests or training
examples. Evaluation expectations never enter the reply-generation prompt.

## Setup

Run all commands from the repository root. No manual PYTHONPATH is needed.
The commands below use PowerShell and the project's virtual environment.
On other platforms, use your environment's Python executable.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama list
# Install only if missing; downloads are explicit:
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

Ollama must be running at http://localhost:11434. Offline tests use mocks and
deterministic vectors, so they do not require the Ollama service or models.

## Unified email assistant

```powershell
.\.venv\Scripts\python.exe -m assistant.cli --email-file examples/incoming_trip.json
# Optional new output files; existing files are never overwritten:
.\.venv\Scripts\python.exe -m assistant.cli --email-file examples/incoming_trip.json --output results/assistant_result.json --audit-output results/assistant_debug.json
```

The CLI prints JSON suitable for the future Personal AI Ops API. Nothing is
sent. Input reuses the existing format: nonblank `subject`, `sender`, `body`, and
optional `metadata` (for example `{"thread_id": "family-lake-trip"}`). The existing
`IncomingEmail` validation and limits apply. No metadata is inferred from text.

```python
from assistant import EmailAssistant

with EmailAssistant() as assistant:
    result = assistant.process({
        "subject": "Trip details",
        "sender": "nina@family.example",
        "body": "Whose name is the reservation under?",
        "metadata": {"thread_id": "family-lake-trip"},
    })
    frontend_json = result.model_dump(mode="json")
```

Execution is ordinary Python: validate -> classify -> inspect action. `reply`
uses the existing raw `EmailReplyGenerator` with prompt v1 and unchanged
retrieval/filtering. `read` and `ignore` skip both retrieval and generation,
returning null `suggested_reply` and empty sources. Chroma is opened lazily for
reply emails only; a missing index is reported and never built automatically.

The original standalone classifier also drafts replies. The unified pipeline's
`ClassificationOnlyTriage` adapter reuses its client, `analyze()` input formatting,
category/action/priority rules and field definitions, omitting only the suggested
reply rule/field. It does not edit `email_triage.py`, its original prompt or its
benchmark. This avoids an unused classifier draft before RAG generation. The
adapter is a distinct classification-only task; identical model decisions to
the standalone task are not guaranteed. A caller can explicitly inject the
standalone classifier; its draft is discarded, never used as an error fallback.

`AssistantResult` contains category, priority, action, reason, suggested reply,
`rag_used`, ranked `retrieved_sources`, `retrieval_status`, `processing_status`,
stage-specific `errors`, `latency_seconds`, and `generative_llm_invocations`.
Source headers include ID/rank/cosine distance (lower is closer), subject, sender,
date and whether the source was included. Raw bodies, prompts, provider responses
and internal hashes stay in `assistant.last_audit` / optional separate audit JSON.
Normal error messages are safe summaries; detailed exceptions are audit-only.

Example from the real smoke test (order-shipped classification fixture 7,
timings rounded; this is a separate input from the trip example above):

```json
{
  "category": "shopping",
  "priority": "low",
  "action": "read",
  "reason": "Provides order status information without requiring a direct response or immediate action.",
  "suggested_reply": null,
  "rag_used": false,
  "retrieved_sources": [],
  "retrieval_status": "skipped",
  "processing_status": "completed",
  "errors": [],
  "latency_seconds": {
    "classification": 20.528,
    "retrieval": null,
    "generation": null,
    "total": 20.528
  },
  "generative_llm_invocations": 1
}
```

- `processing_status`: `completed`, `partial_failure` (classification preserved),
  or `failed` (invalid input/classification failure).
  Completed means execution succeeded; it does not certify the model's decision
  or the draft's factual accuracy. Drafts still require human review.
- `retrieval_status`: `skipped`, `succeeded`, `empty`, or `failed`.
- `rag_used`: a successful draft used at least one historical source in context.
  Empty retrieval still invokes the original generator with `[]`, returns a draft
  if generation succeeds, and reports `empty`, empty sources and `rag_used=false`.
- Classification failure leaves labels null and never guesses an action or runs
  RAG. Retrieval/generation failure retains classification and returns no draft.
- Invalid input makes zero generative calls. Read/ignore make one classification
  call; successful reply normally makes two (classification + RAG). Retrieval
  failure makes no reply-model call. Counts include invocation attempts that fail;
  the classifier uses its existing one-call `analyze()` contract, and generation
  is counted directly at `llm.invoke`. Custom collaborators must honor that contract.
  Embedding queries are separate from generative LLM calls. No routing/verification
  LLM or automatic retry is added.
- Timings use monotonic seconds. Skipped stages are null. Retrieval includes lazy
  client initialization and search. Generation includes context/prompt preparation
  and reply invocation, excluding retrieval. Total includes orchestration overhead.
- CLI exit codes: 0 completed, 1 pipeline failure/partial failure, 2 file/CLI error.

For future HTTP integration, validate the request with the same incoming schema,
call `process()` and serialize `AssistantResult`. Keep audits on the backend and
map processing/error stages to the API's response policy. This milestone adds no
HTTP server, frontend changes, Gmail integration or email sending. Instances and
injected generators are request-scoped/single-threaded: probes temporarily wrap
their collaborators, and `last_audit` belongs to the latest request. Do not share
one instance concurrently. The pipeline closes only the default retriever it owns;
callers retain lifecycle control over injected components.

Validation snapshot (2026-12-22): 66 offline tests pass. Nine real CLI smoke
inputs produced 3 reply, 4 read and 2 ignore decisions, with 12 generative calls.
Every non-reply skipped retrieval/generation. Three expected-ignore fixtures
(3, 6, 10) were misclassified, and fixture 3's resulting draft invented an
application decision. These observations are retained rather than changing
prompts/labels. Classification took about 19–66 seconds per input in this local
run. The classification-only adapter needs broader evaluation before deployment;
this smoke test establishes backend routing, not reliable model decisions.
Local artifacts, including all initial and additional cases, normal results,
separate audits and error analysis, are under
`results/assistant_smoke/20261222T072713Z_bc874c42/` (gitignored).

## Classification

The existing Python API is unchanged:

```python
from email_triage import EmailTriage

result = EmailTriage().analyze(
    subject="A time to talk",
    body="Could you send your availability for our internship interview?",
)
print(result.model_dump_json(indent=2))
```

Evaluate the fixed quick subset or the full benchmark:

```powershell
.\.venv\Scripts\python.exe -m evaluation.triage --quick
.\.venv\Scripts\python.exe -m evaluation.triage --full
# Explicit cache reuse: no Ollama inference
.\.venv\Scripts\python.exe -m evaluation.triage --quick --use-cache
```

Without --use-cache, evaluation calls the local model and writes mode-specific
predictions under results/. Full mode is the existing default and can be slow.

## Retrieval

For a fresh checkout only, build the synthetic history index explicitly.
If you already have an index, reuse it; restructuring does not require a rebuild.
`--build` synchronizes the complete supplied history snapshot, including removals.

```powershell
# First-time setup only:
.\.venv\Scripts\python.exe -m evaluation.retrieval --build
# Reuse existing index:
.\.venv\Scripts\python.exe -m evaluation.retrieval --query "Following up on our previous internship interview"
.\.venv\Scripts\python.exe -m evaluation.retrieval --evaluate --mode all
```

Distances are cosine distances: lower means closer. The comparison distinguishes
baseline, oracle filtering, and realistic filtering. Query-only fixtures have no
incoming envelope metadata, so realistic evaluation defaults to unfiltered search.
The existing --mode/--incoming-metadata-file switches apply to evaluation, not
to the standalone --query operation.

## Suggested replies

```powershell
.\.venv\Scripts\python.exe -m rag.generate_reply --email-file examples/incoming_trip.json --mode no-rag
.\.venv\Scripts\python.exe -m rag.generate_reply --email-file examples/incoming_trip.json --mode rag
.\.venv\Scripts\python.exe -m rag.generate_reply --email-file examples/incoming_trip.json --mode both --output results/generation_mvp/comparison.json
```

Both modes use the same generation settings. RAG additionally requires the
existing index and embedding model. See [generation details](docs/RAG_GENERATION.md).
The default prompt remains v1. Add `--prompt-version v2` to select the first
optimized prompt explicitly; see [prompt experiment controls](docs/PROMPT_OPTIMIZATION.md).

## Generation evaluation

```powershell
.\.venv\Scripts\python.exe -m evaluation.generation
```

This runs 14 cases in both modes, making 28 real generation calls. It creates a
new timestamp/UUID directory under results/generation_evaluation/, preserving
previous runs. It never rebuilds the index. See the
[methodology and human-review rubric](docs/GENERATION_EVALUATION.md).

## Offline tests and CLI help

```powershell
# Standard discovery from the repository root (66 tests):
.\.venv\Scripts\python.exe -B -m unittest discover -v
# Equivalent explicit test directory, keeping package-qualified imports:
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -t . -v
# Non-inference CLI checks:
.\.venv\Scripts\python.exe -m assistant.cli --help
.\.venv\Scripts\python.exe -m evaluation.triage --help
.\.venv\Scripts\python.exe -m evaluation.retrieval --help
.\.venv\Scripts\python.exe -m rag.generate_reply --help
.\.venv\Scripts\python.exe -m evaluation.generation --help
```

The old root-level evaluation scripts now live in evaluation/; the reply CLI
now lives in rag/. Use these module commands rather than executing nested files
by path. Tests live only in tests/, while benchmark data stays in evaluation/.

Local .env files, virtual environments, Python caches, Chroma storage and results/
remain gitignored. Existing local data and previous experiment reports are retained.
