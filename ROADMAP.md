# AgentFoundry roadmap

AgentFoundry is a local AI workspace for routed conversation, document-grounded
answers, and human-reviewed coding changes. The product runs in Docker and
stores its models, documents, conversations, checkpoints, and coding demo in
persistent volumes.

## Completed scope

- **Phase 00 — Foundation.** Python 3.13 application, uv, logging, packaging,
  Docker Compose and quality tooling.
- **Phase 01 — Persistent storage.** PostgreSQL and Qdrant with authenticated
  application connections and named data volumes.
- **Phase 02 — Local inference.** Ollama on Docker CPU with Mistral, Nomic
  embeddings and Qwen Coder; Strands Decider; automatic initialization of
  missing models. ARM64 is verified; AMD64 is not.
- **Phase 03 — Intent routing.** `chat`, `rag` and `code` route definitions and
  the standalone `--route` command.
- **Phase 04 — PDF RAG.** PDF text extraction, page-aware chunking, Nomic
  embeddings, idempotent Qdrant storage, scoped retrieval, grounded answers and
  source citations. `--ingest` and `--ask` remain available.
- **Phase 05 — Stateful workflows.** Synchronous LangGraph workflow with the
  official PostgreSQL checkpointer, thread-based conversation continuity,
  bounded model history and native approval interrupts. Concurrent requests
  on one thread are unsupported.
- **Phase 06 — Local coding agent.** Aider runs in its isolated Python 3.12
  environment inside the Python 3.13 app image. Proposal, review and patch
  application are separate approval steps. Patch path and original-content
  checks protect the selected workspace. There is no exactly-once guarantee
  if the app crashes after a patch is applied but before its checkpoint saves.
- **Phase 07 — Web interface.** FastAPI and a plain HTML/CSS/JavaScript
  interface for chat, history, PDFs, workspaces, source viewing, diffs and
  coding approvals.
- **Phase 07.1 — Workspace explorer.** Local workspace browsing, multi-file
  Aider context selection, Git status and branch display, workspace-pinned
  proposals, and validation of changed and newly created paths.
- **Phase 07.2 — Conversation and RAG usability.** Persistent complete
  conversation transcripts separate from bounded inference context; multi-PDF
  upload and management; retrieval scope selection; ordered document-level
  analysis; and validated structured recommendation output with page citations.

Focused verification for these phases is recorded in the source history and
README. Real-model measurements are hardware-specific; the README describes
how to run the workflows and the known limitations.

## Removed scope

- **Phase 07.3 — Remote repository management was removed from the product.**
  AgentFoundry has no GitHub OAuth, remote repository browser or clone, hosted
  Git operations, commit/push workflow, or pull-request creation. The local
  workspace explorer and local Git status display remain. The previously
  created `agentfoundry_github-workspaces` Docker volume is retained as user
  data; it is no longer mounted or used by the application.

## Phase 08 — Not started

Potential next work is a concise end-to-end product demonstration and final
portfolio polish. No Phase 08 implementation is included in this release.

## Operating principles and limitations

Keep the Docker CPU deployment and existing services. Prefer direct product
features and small functions over additional frameworks or infrastructure.
Inference is serial and may be slow on CPU. PDF extraction is text-only; there
is no OCR. The unauthenticated API is intended for loopback-only use. Coding
checks do not provide a complete sandbox, and generated code is not run
automatically. Same-thread concurrent workflow operations are unsupported.
AMD64 deployment and browser automation have not been verified.
