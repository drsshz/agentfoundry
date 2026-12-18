# AgentFoundry

[![Unit tests](https://github.com/drsshz/agentfoundry/actions/workflows/unit-tests.yml/badge.svg?branch=master)](https://github.com/drsshz/agentfoundry/actions/workflows/unit-tests.yml)
![Python 3.13](https://img.shields.io/badge/Python-3.13-blue)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED)
![Local inference](https://img.shields.io/badge/Inference-local-green)

**A local AI workspace for routed chat, cited PDF answers and human-reviewed code changes.**

AgentFoundry is a local AI agent workspace. It routes requests to chat, PDF
retrieval or coding, persists conversations and approvals, and lets you review
every proposed source change before applying it.

## Capabilities

- **Chat:** intent routing with Strands Decider, Mistral responses and saved
  conversation history.
- **PDF question answering:** upload one or more PDFs, select indexed documents,
  ask factual or document-wide questions, and inspect page citations.
- **Local coding:** browse authorized workspaces, select source context, ask
  Aider for a patch, inspect its diff, then separately approve generation and
  application.
- **Persistent workflows:** LangGraph checkpoints and conversation records use
  the existing PostgreSQL service; Qdrant stores document vectors.

## Portfolio walkthrough

After starting the stack, open the web interface and try these three flows.

| Flow | Try it | What to look for |
| --- | --- | --- |
| Chat | Ask about pessimistic locking, then ask what you just discussed. | Intent route and restored conversation context |
| PDF RAG | Upload a text-based PDF, select it, and ask about its contents. | Retrieved evidence and page citations |
| Coding | Select Pricing Demo and request a small change to `pricing.py`. | Execution approval, a proposed diff, and separate apply approval |

The coding demo changes the persistent demo workspace only after approval.
Use a disposable local workspace for experiments.

## Architecture

```mermaid
flowchart LR
    browser[Browser UI] --> app[AgentFoundry API and workflow]
    cli[AgentFoundry CLI] --> app
    app --> decider[Strands Decider]
    app --> ollama[Ollama: Mistral, Nomic, Qwen Coder]
    app --> postgres[(PostgreSQL: conversations and checkpoints)]
    app --> qdrant[(Qdrant: PDF chunks and vectors)]
    app --> aider[Aider: selected local files]
    init[One-shot model initialization] --> ollama
    init --> cache[(Persistent model caches)]
```

## Technology

Python 3.13, FastAPI, LangGraph, Pydantic Settings, Loguru, PostgreSQL 17,
Qdrant 1.20, Ollama, Strands Decider, Aider 0.86.2 in an isolated Python 3.12
environment, uv, and Docker Compose. The web interface is plain HTML, CSS and
JavaScript.

## Runtime requirements

Use Docker Engine or Docker Desktop with the Compose v2 plugin. First startup
needs internet access to build images and download several gigabytes of model
files. Allocate roughly 16 GiB of Docker memory for the configured local models;
CPU inference latency depends on the host. The Docker CPU setup has been verified
on ARM64. AMD64 has not been verified yet. AgentFoundry itself needs no host
Python installation or native model runtime.

## Quick start

From the repository root:

```sh
docker compose up --build -d --wait
```

Compose starts PostgreSQL, Qdrant, Ollama, Decider, model initialization and the
AgentFoundry app. It initializes missing models automatically. No database
setup or manual model-pull command is required. Later starts reuse named
volumes.

Open the web interface at **[http://localhost:8080](http://localhost:8080)**.
The API docs are at [http://localhost:8080/docs](http://localhost:8080/docs)
and health is at [http://localhost:8080/health](http://localhost:8080/health).

The app has no login and is intended for local use; Compose binds its web port
to loopback. Development credentials are public defaults. Use a private local
`.env` file with changed credentials before sharing access. If `.env` already
exists, edit it carefully; do not overwrite it with `.env.example`.

## Chat demonstration

In the web interface, send a request such as:

> Explain pessimistic locking in one paragraph.

AgentFoundry shows the selected route, confidence and response. For persistent
CLI conversation continuity, use the same thread ID:

```sh
docker compose exec app agentfoundry --run "Explain pessimistic locking" --thread-id portfolio-chat
docker compose exec app agentfoundry --run "What did I just ask you?" --thread-id portfolio-chat
```

## PDF and RAG demonstration

Upload PDFs from the left-side document panel, select the documents to search,
and ask for a fact or a document-wide summary. The interface accepts multiple
files and shows page and chunk counts. Small documents can be analyzed as a
whole; specific questions use semantic retrieval. Answers include source pages.
Selectable PDF text is supported; OCR is not.

The standalone CLI can read files inside the mounted workspace. For example,
place a PDF at `workspaces/research/report.pdf`, then run:

```sh
docker compose exec app agentfoundry --ingest /workspaces/research/report.pdf
docker compose exec app agentfoundry --ask "What are the report's main findings?"
```

Repeated ingestion of identical content is idempotent. Changing chunk size,
overlap or embedding model may require reindexing.

## Local coding and approvals

Choose **Pricing Demo**, select `pricing.py` as Aider context, and describe a
small change. First approve Aider's execution, inspect the proposed diff, then
approve applying it. Rejecting at either step leaves the workspace unchanged.
The app does not automatically run generated code. Workspace identity, selected
paths and original file hashes are checked again before patch application.

The browser also supports multi-file context selection for local projects.
Aider receives only selected files, with relative paths preserved; it does not
copy the whole repository. Inspect the selected context and each proposed diff
before approval.

## Local workspace configuration

By default, host directory `./workspaces` is mounted read/write at
`/workspaces` in the app container. Put one authorized project in each direct
child directory. For example, `workspaces/my-project` appears in the workspace
selector. Coding requires a Git repository with an initial commit; existing
uncommitted changes are allowed and preserved. Do not mount your home directory
or folders containing credentials.

To use a different dedicated host folder, set this in your private `.env`:

```dotenv
AGENTFOUNDRY_WORKSPACE_ROOT=/absolute/path/to/authorized-projects
```

The built-in **Pricing Demo** lives at `/workspace/demo` in the persistent
`coding-demo` volume, separate from the host bind mount.

## Useful commands

```sh
docker compose ps
docker compose logs -f app
docker compose config -q
docker compose exec app agentfoundry --help
docker compose exec app agentfoundry --route "Explain pessimistic locking"
docker compose down
```

`docker compose down` stops containers but preserves PostgreSQL, Qdrant, model,
checkpoint and workspace volumes. Avoid `docker compose down -v` if you want to
keep data. For local development and tests, install uv, then run `uv sync --group dev`
and `uv run pytest -q`.

## Verification

Run the offline unit suite with `uv run --locked --group dev pytest -q`.
GitHub Actions runs this suite on pushes to `master` and pull requests.
The Docker CPU workflow was verified on ARM64. Model-backed integration tests
require the running stack and are not part of the CI job.

## Limitations

- The API is unauthenticated and designed for loopback-only use.
- Inference is serial and CPU-bound; longer document analysis and code proposals
  can take time.
- PDF extraction is text-only; scanned documents need OCR outside this MVP.
- Coding uses path, content and diff checks, not a complete sandbox or secret
  scanner. Review patches before applying them.
- Concurrent requests on the same workflow thread are unsupported.
- AMD64 deployment and browser automation have not been verified.

See [ROADMAP.md](ROADMAP.md) for implemented scope and deferred work.
