# AgentFoundry roadmap

AgentFoundry is a self-hosted platform for coordinating specialized agents.
The goal is to classify a request, route it to an agent, pause for human
approval when needed, and save enough state to resume the work.

## Completed foundation

- **00 — Application foundation.** Python 3.13, uv, packaging, logging,
  Docker Compose, and quality checks.
- **01 — Persistent storage.** Authenticated PostgreSQL and Qdrant with
  persistent volumes.
- **02 — Local model serving.** Docker CPU inference verified on ARM64.
  Ollama serves Mistral, Nomic Embed Text, and Qwen Coder. Strands Decider
  classifies intent. Startup downloads missing models and reuses cached files.

## Phase 03 — Intelligent intent routing (complete)

The `--route` CLI calls only Strands Decider, which selects one of three
routes directly. The CLI prints the route, confidence, and latency, then
stops before agent execution.

- `chat` covers conversation, general questions, and explanations.
- `rag` covers explicit requests for information from uploaded documents,
  indexed files, or the user's knowledge base.
- `code` covers coding assistance and software changes.

## Planned phases

- **04 — Document intelligence and RAG.** Extract PDF text by page, split
  it into chunks, embed with Nomic, and index in Qdrant. Use retrieved
  passages and Mistral to answer with document and page references.
- **05 — LangGraph orchestration.** Route and execute requests, persist
  conversation state and checkpoints in PostgreSQL, and support pausing
  and resuming workflows for human approval.
- **06 — Coding agent.** Use Aider and local Qwen Coder in an isolated
  demo workspace. Request approval before applying changes and return
  the diff and execution summary.
- **07 — FastAPI and web interface.** Provide a small UI for chat, PDF
  upload, document questions, coding requests, routing decisions, approvals,
  responses, and diffs.
- **08 — End-to-end demonstration.** Show chat, grounded document answers,
  approved code changes, and workflow recovery. Document startup, example
  requests, and known limitations.

## MVP priorities

Keep the Docker CPU deployment and reuse existing services and clients.
Favor small functions, existing libraries, and targeted smoke checks that
demonstrate user-visible behavior.

Defer advanced observability, benchmarking, model evaluation infrastructure,
fine-tuning, security hardening, distributed execution, GPU serving, new
inference providers, production deployment, and AMD64 validation until after
the MVP.
