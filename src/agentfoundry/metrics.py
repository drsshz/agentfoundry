"""Low-cardinality Prometheus metrics for AgentFoundry."""

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter(
    "agentfoundry_http_requests_total",
    "HTTP requests served by AgentFoundry.",
    ("method", "path", "status"),
)
HTTP_REQUEST_SECONDS = Histogram(
    "agentfoundry_http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ("method", "path"),
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 15, 60, 180),
)
HTTP_IN_FLIGHT = Gauge(
    "agentfoundry_http_requests_in_flight",
    "HTTP requests currently being handled.",
)
WORKFLOW_STAGE_SECONDS = Histogram(
    "agentfoundry_workflow_stage_duration_seconds",
    "Time spent in a named workflow stage.",
    ("stage",),
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 15, 60, 180, 600),
)
WORKFLOW_STAGE_RUNS = Counter(
    "agentfoundry_workflow_stage_runs_total",
    "Workflow stage outcomes.",
    ("stage", "outcome"),
)
ROUTE_DECISIONS = Counter(
    "agentfoundry_route_decisions_total",
    "Requests routed to each supported agent.",
    ("category",),
)
ROUTE_CONFIDENCE = Histogram(
    "agentfoundry_route_confidence",
    "Decider confidence scores.",
    buckets=(0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1),
)
OLLAMA_REQUESTS = Counter(
    "agentfoundry_ollama_requests_total",
    "Ollama API requests by operation, configured model, and outcome.",
    ("operation", "model", "outcome"),
)
OLLAMA_REQUEST_SECONDS = Histogram(
    "agentfoundry_ollama_request_duration_seconds",
    "Agent-observed Ollama request duration in seconds.",
    ("operation", "model"),
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 15, 60, 180, 600),
)
OLLAMA_RUNTIME_SECONDS = Histogram(
    "agentfoundry_ollama_runtime_duration_seconds",
    "Ollama-reported duration by runtime phase.",
    ("operation", "model", "phase"),
    buckets=(0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 15, 60, 180, 600),
)
OLLAMA_PROMPT_TOKENS = Counter(
    "agentfoundry_ollama_prompt_tokens_total",
    "Prompt tokens reported by Ollama.",
    ("operation", "model"),
)
OLLAMA_GENERATED_TOKENS = Counter(
    "agentfoundry_ollama_generated_tokens_total",
    "Generated tokens reported by Ollama.",
    ("model",),
)
OLLAMA_TOKEN_RATE = Histogram(
    "agentfoundry_ollama_token_rate_per_second",
    "Ollama-reported prompt processing or generation throughput.",
    ("model", "phase"),
    buckets=(1, 5, 10, 15, 20, 25, 30, 40, 60, 100, 200),
)
OLLAMA_FIRST_TOKEN_SECONDS = Histogram(
    "agentfoundry_ollama_first_token_seconds",
    "Time from an Ollama chat request until its first non-empty streamed content chunk.",
    ("model",),
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 15, 60, 180),
)
OLLAMA_CHUNK_GAP_SECONDS = Histogram(
    "agentfoundry_ollama_stream_chunk_gap_seconds",
    "Time between non-empty streamed Ollama content chunks; "
    "chunks are not guaranteed to be single tokens.",
    ("model",),
    buckets=(0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.25, 0.5, 1, 5),
)
RAG_RETRIEVED_CHUNKS = Histogram(
    "agentfoundry_rag_retrieved_chunks",
    "Number of passages retrieved for a RAG request.",
    buckets=(0, 1, 2, 3, 5, 10, 20),
)
RAG_SIMILARITY = Histogram(
    "agentfoundry_rag_similarity_score",
    "Qdrant cosine similarity scores for retrieved passages.",
    buckets=(-1, -0.5, 0, 0.25, 0.5, 0.65, 0.75, 0.85, 0.9, 0.95, 1),
)
DOCUMENT_INGESTIONS = Counter(
    "agentfoundry_document_ingestions_total",
    "PDF ingestion outcomes.",
    ("outcome",),
)
DOCUMENT_DELETIONS = Counter(
    "agentfoundry_document_deletions_total",
    "Indexed document deletion outcomes.",
    ("outcome",),
)
DOCUMENT_INGESTION_SECONDS = Histogram(
    "agentfoundry_document_ingestion_duration_seconds",
    "PDF ingestion duration in seconds.",
    buckets=(0.1, 0.5, 1, 2.5, 5, 15, 60, 180, 600),
)
DOCUMENT_INGESTED_PAGES = Histogram(
    "agentfoundry_document_pages",
    "Page count for newly indexed PDFs.",
    buckets=(1, 2, 5, 10, 25, 50, 100, 250, 500),
)
DOCUMENT_INGESTED_CHUNKS = Histogram(
    "agentfoundry_document_chunks",
    "Chunk count for newly indexed PDFs.",
    buckets=(1, 5, 10, 25, 50, 100, 250, 500, 1000),
)


def record_workflow_stage(stage: str, duration: float, outcome: str = "success") -> None:
    WORKFLOW_STAGE_SECONDS.labels(stage=stage).observe(duration)
    WORKFLOW_STAGE_RUNS.labels(stage=stage, outcome=outcome).inc()


def record_ollama_runtime(
    operation: str,
    model: str,
    request_seconds: float,
    *,
    outcome: str = "success",
    load_ns: int | None = None,
    prompt_tokens: int | None = None,
    prompt_eval_ns: int | None = None,
    generated_tokens: int | None = None,
    eval_ns: int | None = None,
    total_ns: int | None = None,
) -> None:
    OLLAMA_REQUESTS.labels(
        operation=operation, model=model, outcome=outcome
    ).inc()
    OLLAMA_REQUEST_SECONDS.labels(operation=operation, model=model).observe(
        request_seconds
    )
    for phase, duration_ns in (
        ("load", load_ns),
        ("prompt_eval", prompt_eval_ns),
        ("generation", eval_ns),
        ("total", total_ns),
    ):
        if duration_ns is not None and duration_ns > 0:
            OLLAMA_RUNTIME_SECONDS.labels(
                operation=operation, model=model, phase=phase
            ).observe(duration_ns / 1_000_000_000)
    if prompt_tokens is not None:
        OLLAMA_PROMPT_TOKENS.labels(operation=operation, model=model).inc(prompt_tokens)
    if generated_tokens is not None:
        OLLAMA_GENERATED_TOKENS.labels(model=model).inc(generated_tokens)
    for phase, tokens, duration_ns in (
        ("prompt_eval", prompt_tokens, prompt_eval_ns),
        ("generation", generated_tokens, eval_ns),
    ):
        if (
            tokens is not None
            and duration_ns is not None
            and duration_ns > 0
        ):
            OLLAMA_TOKEN_RATE.labels(model=model, phase=phase).observe(
                tokens / (duration_ns / 1_000_000_000)
            )
