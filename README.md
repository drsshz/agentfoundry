# AgentFoundry

[![Unit tests](https://github.com/drsshz/agentfoundry/actions/workflows/unit-tests.yml/badge.svg?branch=master)](https://github.com/drsshz/agentfoundry/actions/workflows/unit-tests.yml)

**Stateful multi-agent workflow orchestration with LangGraph and local inference.**

AgentFoundry routes natural-language requests to specialized chat, document RAG
and coding agents. Conversations and workflow state persist across restarts,
and coding changes require human approval before generation and application.

No account, paid inference service, external API key or external database
setup is required. Download the models once and run the entire stack locally.

![Coding agent — proposed FastAPI patch awaiting review](docs/images/agentfoundry-workspace.webp)

*The code proposal and approval panel in the running application, cropped to
omit private document and conversation details.*

## Quick start

```bash
git clone https://github.com/drsshz/agentfoundry.git
cd agentfoundry
docker compose up --build -d --wait
```

Open [AgentFoundry](http://localhost:8080),
[API docs](http://localhost:8080/docs) or
[Grafana](http://localhost:3000/d/agentfoundry-runtime/agentfoundry-c2b7-runtime).

The first startup requires internet access to download images and model weights.
Subsequent runs reuse persistent volumes. Host Python, Ollama and CUDA are not
required for the default Docker CPU deployment.

## Architecture

```mermaid
flowchart TD
    UI["Web UI / CLI"] --> API["FastAPI / workflow entry"]
    API --> D{"Strands Decider"}
    subgraph LG["LangGraph stateful workflow"]
        D -->|chat| C["Mistral chat"]
        D -->|rag| G["Nomic + Qdrant retrieval"]
        G --> M["Mistral grounded answer"]
        D -->|code| A{"Approve generation"}
        A -->|approve| P["Aider + Qwen Coder"]
        P --> V{"Review patch"}
        V -->|apply| W["Validate and apply"]
        C --> E["Persist response"]
        M --> E
        A -->|reject| E
        V -->|reject| E
        W --> E
    end
    LG <--> PG[("PostgreSQL checkpoints and conversations")]
    API --> T["Prometheus metrics"]
    LG --> T
    T --> PROM["Prometheus"]
    PROM --> F["Grafana"]
```

- **Router:** Strands Decider classifies the requested action as chat, RAG or
  coding and reports confidence.
- **Chat:** persistent transcripts with a bounded recent-history inference context.
- **RAG:** multi-PDF ingestion, document-scoped semantic retrieval, document-wide
  analysis and validated page citations.
- **Coding:** explore local Git projects, select source context, generate isolated
  patches and review changes before application. A new-file request may use
  zero selected context files.
- **Durable state:** PostgreSQL checkpoints retain the selected route, workspace,
  document scope, proposals and pending approvals. LangGraph native interrupts
  resume without repeating completed routing or patch generation.
- **Inference:** Ollama serves the chat, embedding and coding models. The
  classifier runs in a separate CPU service. A one-shot model initializer
  prepares missing model artifacts. Requests are serial by default.

### Source layout

| Path (under `src/agentfoundry/`) | Responsibility |
| --- | --- |
| [`api.py`](src/agentfoundry/api.py), [`web/`](src/agentfoundry/web) | FastAPI endpoints, browser workspace and approval controls |
| [`workflow.py`](src/agentfoundry/workflow.py), [`routing.py`](src/agentfoundry/routing.py) | LangGraph nodes, conditional edges and approval/resume flow |
| [`rag.py`](src/agentfoundry/rag.py) | PDF ingestion, retrieval, evidence assembly and citation validation |
| [`coding.py`](src/agentfoundry/coding.py), [`workspaces.py`](src/agentfoundry/workspaces.py) | Aider proposals, file selection and patch/application checks |
| [`conversations.py`](src/agentfoundry/conversations.py), [`storage/`](src/agentfoundry/storage) | PostgreSQL transcript and Qdrant storage access |
| [`inference/`](src/agentfoundry/inference), [`model_init.py`](src/agentfoundry/model_init.py) | Decider and Ollama clients, model initialization |
| [`metrics.py`](src/agentfoundry/metrics.py), [`settings.py`](src/agentfoundry/settings.py) | Prometheus instruments and environment-driven configuration |

Infrastructure is declared in [`compose.yaml`](compose.yaml); monitoring
configuration lives in [`monitoring/`](monitoring). Tests and a standalone
inference benchmark live in [`tests/`](tests) and [`scripts/`](scripts).

**Stack:** Python 3.13, FastAPI, LangGraph, PostgreSQL, Qdrant, Ollama, Strands
Decider, Aider (isolated Python 3.12 environment), Pydantic Settings, Loguru,
Prometheus, Grafana, uv and Docker Compose.

## Models and configuration

| Role | Model | Runtime |
| --- | --- | --- |
| Agent selector | [Strands Decider 2B](https://huggingface.co/StrandsAgents/strands-decider-2B-qwen3.5-v1-2610/tree/4d27d8d7edcfd6616806c8684e20e2673684e283), based on [Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base/tree/b1485b2fa6dfa1287294f269f5fb618e03d52d7c) | Dedicated CPU classifier |
| Chat / RAG | [Mistral 7B Instruct v0.3 Q4_K_M](https://ollama.com/library/mistral:7b-instruct-v0.3-q4_K_M) | Ollama |
| Embeddings | [Nomic Embed Text v1.5](https://ollama.com/library/nomic-embed-text:v1.5), 768 dimensions | Ollama |
| Coding | [Qwen2.5 Coder 7B Instruct Q4_K_M](https://ollama.com/library/qwen2.5-coder:7b-instruct-q4_K_M) | Aider / Ollama |

Check each exact model checkpoint's license before redistribution or commercial
use; the pinned Decider license has not been independently verified.

Copy [`.env.example`](.env.example) if no `.env` exists:

```bash
cp -n .env.example .env
```

Set `AGENTFOUNDRY_OLLAMA_CHAT_MODEL`, `AGENTFOUNDRY_OLLAMA_CODE_MODEL` and
`AGENTFOUNDRY_OLLAMA_EMBEDDING_MODEL` to change the corresponding models.
The example also documents CPU threads, context windows, output limits and
timeouts. Re-run the startup command after configuration changes. Chat and RAG
share the generation model; there is no runtime model dropdown.

Reindex documents when changing embedding models or chunking settings. A
different Decider requires a compatible classifier/base pair and fresh cache.

## Hardware and software requirements

| Component | Recommended starting configuration |
| --- | --- |
| CPU | 64-bit ARM64 or AMD64; 4+ available cores |
| RAM | Approx. 16 GiB for Docker, 24+ GiB host RAM |
| Storage | 30+ GB free for images, model weights and data |
| GPU | Not required for the default deployment |
| Software | Docker Engine or Docker Desktop, Docker Compose v2, Git |
| Network | Internet for first startup and new model downloads |

These are planning estimates, not measured minimum requirements. ARM64 Docker
CPU is verified. AMD64, NVIDIA acceleration and alternative model profiles have
not been verified end-to-end. Apple Metal is not used by the stock deployment.

### Resource profiles

| Profile | Suggested chat / coding models | Starting resources |
| --- | --- | --- |
| Smaller CPU | Qwen2.5 / Qwen2.5 Coder 1.5B Q4 | 12–16 GiB Docker RAM, 4–6 cores, 2K context |
| Balanced CPU (default) | Mistral 7B / Qwen2.5 Coder 7B Q4 | 16 GiB Docker RAM, 4 inference threads, 2K chat/code and 4K analysis context |
| Larger CPU | Qwen2.5 / Qwen2.5 Coder 14B Q4 | 24–32+ GiB Docker RAM, 8+ cores |
| NVIDIA GPU | 7B or 14B Q4 | Try 8–12 GiB VRAM for 7B or 16–24+ GiB for 14B, plus host RAM |

See `.env.example` for model tags. Allow memory for the KV cache, runtime buffers
and the resident CPU router. Benchmark alternatives and check output quality.

On a compatible NVIDIA host with the driver and Container Toolkit installed,
create an optional `compose.gpu.yaml` (Compose 2.30+):

```yaml
services:
  ollama:
    gpus: all
```

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d --wait
```

See [Docker GPU support](https://docs.docker.com/compose/how-tos/gpu-support/)
and [Ollama Docker setup](https://docs.ollama.com/docker). The Decider stays on
CPU; this optional path is unverified.

## Usage

| Workflow | Example |
| --- | --- |
| Chat | Explain pessimistic locking, then ask a follow-up. |
| Document RAG | Upload text-based PDFs, select documents, and ask questions or request a summary. |
| Coding | Choose Pricing Demo, select `pricing.py`, request a change, approve generation, inspect the diff and separately approve application. |
| New file | Select a Git workspace, leave the context selection empty and request a new source file. |

RAG indexes PDFs by content, retains source-page references and uses semantic
passages for factual questions or ordered document evidence for broader analyses.
Scanned PDFs need external OCR.

### Local project workspace

Place authorized projects in direct child directories of `./workspaces` or
set a dedicated host directory in your private `.env`:

```dotenv
AGENTFOUNDRY_WORKSPACE_ROOT=/absolute/path/to/authorized-projects
```

Coding requires a Git repository with an initial commit. The selected files
are copied into an isolated temporary Git repository; the full project is
not copied. Workspace identity, file boundaries and original hashes are
rechecked before applying changes. Existing uncommitted changes are preserved,
and generated code is not executed. The built-in Pricing Demo is persisted in
the `coding-demo` volume.

### CLI

```bash
docker compose exec app agentfoundry --route "Explain pessimistic locking"
docker compose exec app agentfoundry --run "Explain pessimistic locking" --thread-id demo
docker compose exec app agentfoundry --run "What did I just ask you?" --thread-id demo
docker compose exec app agentfoundry --ingest /workspaces/research/report.pdf
docker compose exec app agentfoundry --ask "What are the report's main findings?"
```

Place the example PDF in `workspaces/research/report.pdf` before ingestion.

## Observability

![AgentFoundry Runtime dashboard showing live workflow and model metrics](docs/images/agentfoundry-grafana.webp)

*Runtime metrics captured during local application use; the dashboard is not a
concurrent load-test report.*

Compose automatically provisions a 19-panel Grafana dashboard. Prometheus
scrapes [`/metrics`](http://localhost:8080/metrics) every five seconds and keeps
15 days of data. Grafana listens on loopback with anonymous read-only access;
Prometheus is internal to the Compose network.

| Area | Metrics |
| --- | --- |
| HTTP | Request rate, status, latency histograms, active requests |
| Routing and workflow | Decider route counts/confidence, checkpoint, generation, approval and patch-stage timing/outcomes |
| RAG | Ingestion outcomes, retrieval counts, similarity scores |
| Ollama | Model loading, prefill/decode latency, token counts, throughput, first-content latency and inter-chunk intervals |
| API resources | Process RSS and CPU time, not host or model-container usage |

The API middleware records HTTP metrics, workflow and inference code record
stage timings, and `metrics.py` defines counters, gauges and histograms.
[`prometheus.yml`](monitoring/prometheus/prometheus.yml) configures scraping;
the [dashboard JSON](monitoring/grafana/dashboards/agentfoundry.json) provides
the PromQL visualizations. Labels intentionally exclude prompts, thread IDs,
document names, workspace paths and code. No Docker socket or container exporter
is used.

If the Grafana port is occupied, set `AGENTFOUNDRY_GRAFANA_PORT` in `.env`.
On OrbStack, where localhost forwarding may fail, enable container domain
access and use [AgentFoundry](http://agentfoundry.local) and
[Grafana](http://grafana-agentfoundry.local/d/agentfoundry-runtime/agentfoundry-c2b7-runtime).

## Performance

### Apple M5 Max CPU benchmarks

**Measured on 2026-12-19:** MacBook Pro M5 Max, 18 CPU cores, 48 GB unified
memory. Docker reported ARM64, 18 CPUs and 15.66 GiB RAM. CPU inference used
four threads, 2,048-token context, 256-token output cap, one loaded model and
one parallel request. No Apple GPU acceleration.

Three short serial streaming requests per model (one cold, two warm), using the
repository benchmark script. Chat generated 69 tokens from a 17-token prompt;
coding generated 77 tokens from a 43-token prompt.

| Role / model                     | Cold model load | Cold TTFT proxy (first chunk) | Warm TTFT proxy, median | Warm request latency, median | Warm decode throughput, median |
| -------------------------------- | --------------: | -----------------------: | ----------------------: | ---------------------------: | -----------------------------: |
| Chat / Mistral 7B Q4_K_M         |        12.377 s |                 12.682 s |                36.3 ms |                      2.242 s |                 31.29 tokens/s |
| Coding / Qwen2.5 Coder 7B Q4_K_M |         9.899 s |                 10.569 s |                35.8 ms |                      2.593 s |                 30.12 tokens/s |

Cold runtime phases: Mistral loaded in 12.377 s, evaluated 17 prompt tokens in
0.289 s (58.79 tokens/s), then generated 69 tokens in 2.276 s (30.31
tokens/s); client total was 14.956 s. Qwen Coder loaded in 9.899 s, evaluated
43 prompt tokens in 0.663 s (64.83 tokens/s), then generated 77 tokens in
2.510 s (30.67 tokens/s); client total was 13.080 s.

| Role                | Warm mean decode TPOT, median | Warm chunk-gap proxy p50 / p95 / p99 | Max observed gap | Warm output tokens per client-request second, median |
| ------------------- | ----------------------------: | -----------------------------------: | ---------------: | ---------------------------------------------------: |
| Chat / Mistral      | 31.96 ms | 31.787 / 32.936 / 33.678 ms | 34.043 ms | 30.78 tokens/s |
| Coding / Qwen Coder | 33.22 ms | 33.325 / 35.750 / 36.032 ms | 36.399 ms | 29.70 tokens/s |

The TTFT proxy is the client-observed time to first non-empty streamed content;
cold values include model loading. Chunk-gap percentiles use one warm response
per model (67 chat and 75 coding intervals). They are inter-chunk proxies, not
exact token-level ITL: the pinned Ollama API returns aggregate generation timing
and does not expose a timestamp for each generated token. Mean TPOT is Ollama's
aggregate decode duration divided by output tokens. These small prompts do not
represent long-document prefill performance.

The Ollama container's cgroup high-water memory during these cold/warm and load
runs was **5,692,616,704 bytes (5.30 GiB)**. This is the Ollama container peak,
not total application, Docker VM or host memory. A one-second `docker stats`
poll peaked at 4.604 GiB and missed the higher short-lived use; the Linux cgroup
high-water counter is the reported peak.

#### Warm direct-Ollama concurrency test

Measured against Ollama's `/api/chat`, outside the AgentFoundry API/workflow.
Each cell is one batch of 100 non-streaming requests after a successful warm-up,
asking for the single word `OK`. Chat requests used 12 input tokens and returned
2 output tokens each; coding requests used 36 input tokens and returned 2 each.
Every request had `num_predict=8` (generation limit), four CPU threads and a
2,048-token context; `OLLAMA_NUM_PARALLEL=1`. All six batches completed **100/100
requests with zero failures**. Latency is client-observed from request start
through the full response; percentiles use linear interpolation over 100
requests. Requests/s is completed requests divided by the measured batch wall
time. These are direct Ollama timings, not full AgentFoundry workflow timings.

| Role / model | Concurrency | Completed | Wall time | Requests/s | Client E2E p50 | p95 | p99 |
| ------------ | ----------: | --------: | --------: | ---------: | -------------: | ---: | ---: |
| Chat / Mistral | 1 | 100/100 | 6.529 s | 15.316 | 64 ms | 71 ms | 78 ms |
| Chat / Mistral | 2 | 100/100 | 6.513 s | 15.353 | 128 ms | 140 ms | 141 ms |
| Chat / Mistral | 4 | 100/100 | 6.674 s | 14.984 | 262 ms | 284 ms | 328 ms |
| Coding / Qwen Coder | 1 | 100/100 | 6.789 s | 14.731 | 68 ms | 70 ms | 72 ms |
| Coding / Qwen Coder | 2 | 100/100 | 6.938 s | 14.413 | 136 ms | 151 ms | 152 ms |
| Coding / Qwen Coder | 4 | 100/100 | 6.902 s | 14.488 | 275 ms | 286 ms | 290 ms |

Throughput stayed roughly flat as client concurrency rose, while per-request
latency increased. This matches the configured single-request Ollama parallel
limit. These tiny, warm model-endpoint results are not AgentFoundry workflow
capacity or production load-test guarantees.

### Recorded ARM64 Docker CPU performance

Earlier individual smoke measurements (not from the M5 Max benchmark above).
The host chip, exact Docker allocation and peak memory were not established.
These are not load-test results or latency percentiles.

| Operation | Recorded latency |
| -------------------------------------------------- | --------------------------------------------: |
| Intent classification | 1.22–1.53 s |
| Mistral short chat, cold / warm | 8.80 s / 0.25 s |
| Nomic single embedding / warm batch of two | 0.60 s / 0.03 s |
| Qwen Coder short completion | 13.42 s (33.55 output tokens/s during decode) |
| Routed chat, initial / follow-up | 11.12 s / 3.99 s |
| Grounded PDF fact answer, including routing | 8.94 s |
| Aider patch proposal | 26.15 s |
| Approved patch apply / resumed workflow | 6 ms / 30 ms |
| Full-document structured analysis (three-page PDF) | 88.79 s |

A single Mistral generation for the full-document analysis used 4,096 context
tokens and a 640-token output cap, returning structured results with validated
page citations.

| Metric | Value |
| ---------------------------------------------- | ------------------------------: |
| Model load | 10.118 s |
| Prefill | 48.531 s for 2,761 input tokens |
| Prefill throughput | 56.89 tokens/s |
| Decode | 27.581 s for 400 output tokens |
| Decode throughput | 14.50 tokens/s |
| Mean decode TPOT (derived) | 68.95 ms |
| Ollama total | 86.243 s |
| Embedding / retrieval | 0.558 s / 0.008 s |
| Workflow / API caller latency | 88.790 s / 88.840 s |
| Effective workflow output throughput (derived) | 4.51 tokens/s |
| TTFT / exact ITL / per-request peak memory | Not captured for this non-streaming request |

That earlier document-wide run used non-streaming Ollama responses. Its TTFT,
exact ITL and per-request peak memory cannot be reconstructed. The container
peak and direct-Ollama concurrency measurements above are separate. TPOT is
decode duration divided by output tokens; it is not TTFT or a measured ITL
distribution. The recorded workflow latency includes model loading, prefill,
routing, retrieval and checkpoint overhead.

### Observability smoke test

One end-to-end smoke on the M5 Max Docker CPU setup above exercised the live
metrics path with a 13-token prompt and 11-token response. The model was cold;
this single request verifies the telemetry wiring, not a performance percentile.

| Stage | Observed value |
| --------------------------------- | -------------------------------------: |
| Decider | 3.156 s |
| Model loading | 9.593 s |
| Prompt evaluation | 0.202 s for 13 tokens (64.34 tokens/s) |
| Generation | 0.319 s for 11 tokens (34.49 tokens/s) |
| First streamed content (TTFT proxy) | 9.801 s |
| Stream chunk gaps (ITL proxy) | 9 gaps, 31.75 ms mean |
| Ollama runtime total | 10.116 s |
| LangGraph workflow / HTTP request | 13.324 s / 13.369 s |

### Reproduce inference metrics

Record the host chip, RAM, CPU/GPU cores and Docker resource allocation.
On macOS:

```bash
sysctl -n machdep.cpu.brand_string
sysctl -n hw.ncpu hw.memsize
docker info --format 'Architecture={{.Architecture}} CPUs={{.NCPU}} MemoryBytes={{.MemTotal}}'
```

GPU cores are listed in System Information; do not publish machine identifiers.
With the stack running, execute the streaming benchmark:

```bash
docker compose exec -T app python - --role chat --runs 3 < scripts/benchmark_ollama.py
docker compose exec -T app python - --role code --runs 3 < scripts/benchmark_ollama.py
docker compose exec -T app python - --mode concurrency --role chat \
  --requests 100 --concurrency 1 2 4 --generation-limit 8 < scripts/benchmark_ollama.py
docker compose exec -T app python - --mode concurrency --role code \
  --requests 100 --concurrency 1 2 4 --generation-limit 8 < scripts/benchmark_ollama.py
```

The script reports time to first visible content (TTFT proxy), inter-chunk
arrival intervals (ITL proxy), prefill/decode throughput, mean TPOT and total
latency. Stream chunks can contain multiple tokens; exact token-level ITL
requires instrumentation. Cold and warm runs differ. These direct Ollama
measurements exclude LangGraph, Decider, retrieval and Aider; use workflow
logs for full agent timings.

## Operations and verification

```bash
docker compose ps
docker compose logs -f app
docker compose down
uv run --locked --group dev pytest -q
```

`docker compose down` preserves named volumes; avoid `down -v` if you want to
keep data. GitHub Actions runs offline unit tests; model-backed integration
tests require the running stack. Local release verification on ARM64 recorded
159 passing unit tests (11 integration tests deselected). Coverage was 83.71%,
below the configured 90% gate; full lint checks still have findings.

## Limitations

- Local-only API without login; keep published ports on loopback. Do not mount
  credentials or your home directory as a workspace.
- Same-thread concurrency is unsupported. Inference is serial and long
  documents and coding tasks can be slow on CPU.
- The coding checks are not a complete sandbox or secret scanner. Review
  generated changes before applying them. A crash between patch application
  and checkpoint persistence does not have an exactly-once guarantee.
- PDF extraction is text-only; citations are validated references, not a
  guarantee of factual correctness.
- Private `.env`, documents, workspace and database/model data are excluded
  from Git and Docker build context. Replace local development credentials
  before sharing the deployment.
- Browser automation, AMD64 deployment and GPU profiles remain unverified.
