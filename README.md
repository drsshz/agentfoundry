# AgentFoundry

AgentFoundry uses Strands Decider to [route requests](#intent-routing) to
chat, document retrieval, or coding assistance. It runs on CPU with Docker
Compose. Without arguments, the CLI checks authenticated PostgreSQL and
Qdrant access, Ollama model availability, and Decider readiness, then
prints a greeting. See the [product roadmap](ROADMAP.md) for planned features.

## Architecture

```mermaid
flowchart LR
    app[AgentFoundry CLI] -->|PostgreSQL protocol| postgres[(PostgreSQL 17)]
    app -->|Authenticated REST API| qdrant[(Qdrant 1.20)]
    app -->|Local HTTP API| ollama[Ollama CPU inference by default]
    app -->|SystemOne HTTP API| decider[Strands Decider CPU]
    modelinit[One-shot model initializer] --> ollama
    modelinit -->|Pinned Hugging Face snapshots| hf[(Hugging Face cache)]
    ollama -->|Model registry downloads| registry((Ollama registry))
    modelinit -->|Checkpoint downloads| hub((Hugging Face Hub))
    postgres --> pgvol[(postgres-data)]
    qdrant --> qvol[(qdrant-data)]
    ollama --> ollamavol[(ollama-models)]
    decider --> hf
```

- PostgreSQL and Qdrant share only the private, internal `storage` network.
  Their ports are not published to the host.
- The application and inference services use a separate internal `inference`
  network. Ollama and the one-shot initializer also join `downloads`, the only
  network with outbound access. Decider runs with Hugging Face offline mode
  after initialization.
- Ollama cloud inference is disabled in the default deployment. Docker Ollama
  and Decider use CPU inference; no GPU runtime or paid inference service is
  required.
- Named volumes `postgres-data`, `qdrant-data`, `ollama-models`, and
  `huggingface-cache` persist database data and downloaded model files across
  container recreation.

## Local models

The initializer checks the Ollama inventory and pulls only tags that are
missing. It downloads the pinned Strands Decider checkpoint and its base-model
snapshot into the shared Hugging Face cache. Compose starts AgentFoundry only
after PostgreSQL and Qdrant report healthy, initialization exits successfully,
and the Decider `/ping` readiness endpoint responds.

| Purpose        | Ollama tag / checkpoint                                                                                                                                                     |              Registry size | Quantization / format                                 | License    |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------: | ----------------------------------------------------- | ---------- |
| Chat           | [`mistral:7b-instruct-v0.3-q4_K_M`](https://ollama.com/library/mistral/tags)                                                                                                |                     4.4 GB | Q4_K_M                                                | Apache-2.0 |
| Embeddings     | [`nomic-embed-text:v1.5`](https://ollama.com/library/nomic-embed-text/tags)                                                                                                 |                     274 MB | FP16, 768 dimensions                                  | Apache-2.0 |
| Code           | [`qwen2.5-coder:7b-instruct-q4_K_M`](https://ollama.com/library/qwen2.5-coder/tags)                                                                                         |                     4.7 GB | Q4_K_M                                                | Apache-2.0 |
| Intent choices | [`StrandsAgents/strands-decider-2B-qwen3.5-v1-2610`](https://huggingface.co/StrandsAgents/strands-decider-2B-qwen3.5-v1-2610) at `4d27d8d7edcfd6616806c8684e20e2673684e283` | ~4.8 GB with base snapshot | Adapter and Qwen3.5 base; about 9 GB CPU FP32 weights | Apache-2.0 |

Ollama registry manifest digest prefixes are `6577803aa9a0` for Mistral,
`0a109f422b47` for Nomic, and `dae161e27b0e` for Qwen Coder. The integration
suite reads the complete manifest digest, byte size, and quantization from the
running Ollama API so registry changes are visible in its output. The Hugging
Face model and base commits are pinned in `.env.example`.

The two smallest Strands Decider candidates have the same Apache-2.0 license and
run on CPU, but have different memory requirements:

| Candidate                                                                                 | CPU support and memory                             |                                Hub weight size | Pinned runtime dependencies                                         |
| ----------------------------------------------------------------------------------------- | -------------------------------------------------- | ---------------------------------------------: | ------------------------------------------------------------------- |
| Qwen v1 (selected)                                                                        | CPU FP32; about 9 GB of weights                    | 234 MB adapter/head plus 4.56 GB base snapshot | `strands-decider==0.5.0`, `torch==2.9.1+cpu`, `torchvision==0.24.1` |
| [Gemma 4 E2B v2](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611) | CPU supported, slower; about 19 GB of FP32 weights |                                10.3 GB in BF16 | Same runtime dependencies                                           |

Gemma v2 needs more memory than this Docker engine's 15.66 GiB container limit,
while the selected Qwen model is a better fit. Both use the same published
Strands Decider server package and CPU-only PyTorch runtime in this lockfile.
Model packages and transitive dependencies live in a dedicated `decider/`
lockfile and image; the application does not install ML frameworks.

## Deployment

Prerequisites: Docker Engine or Docker Desktop with the Compose v2 plugin,
internet access for the first image/model downloads, and sufficient disk and
memory for the model caches. No native model runtime, `.env` file, Ollama pull,
database setup, or other initialization command is needed.

```sh
docker compose up
```

On first startup Compose builds the application and Decider images, starts
PostgreSQL, Qdrant and Ollama, then automatically fetches missing model files.
The initial downloads are several gigabytes and can take time. Later startups
reuse the named volumes. `docker compose ps` shows service health and the
one-shot `model-init` exit status. `docker compose down` stops containers but
preserves all four data/model volumes. Do not run `docker compose down
--volumes` on an installation whose data should be retained.

The built-in PostgreSQL password and Qdrant API key are public development
defaults. Change them in an untracked `.env` file before using a shared
deployment. Never commit real credentials.

## Intent routing

Rebuild the app image and start Decider if it isn't already running.
On first use, Compose also starts the dependencies that populate the model caches.

```sh
docker compose build app
docker compose up -d --wait decider
```

Run these examples from the repository root. Decider chooses directly
between `chat` for general questions and explanations, `rag` for requests
that require information from indexed documents, and `code` for coding
tasks and software changes.

```sh
docker compose run --rm --no-deps --pull never app agentfoundry --route "What is the difference between optimistic and pessimistic locking?"
docker compose run --rm --no-deps --pull never app agentfoundry --route "Summarize the uploaded document and explain its main findings."
docker compose run --rm --no-deps --pull never app agentfoundry --route "Add an idempotency key to the payment endpoint in this Python repository."
```

`--route` calls only Decider. It prints the selected route, confidence
from 0 to 1, and request latency in seconds, excluding container startup.
The CLI stops at the decision. It does not retrieve documents or edit files.

## Local development

Prerequisites: Python 3.13.18 and uv. Install the project and development
dependencies, run unit tests, and build the source distribution and wheel:

```sh
uv sync --locked
uv run pytest --cov=agentfoundry --cov-branch --cov-report=term-missing
uv build
```

The regular unit suite does not require Docker or model downloads. Existing
storage integration tests use a unique Compose project and isolated temporary
volumes:

```sh
bash scripts/test-integration.sh
```

To run real local inference tests against the configured Compose services:

```sh
bash scripts/test-model-integration.sh
```

The model integration script uses the regular project and persistent model
caches. It temporarily stops one model service while testing the other to keep
CPU model memory bounded, then recreates both containers and checks cached
models and readiness without repeating generation. It never removes volumes
and restores the default Compose stack even if a test fails or is interrupted. Integration
requests are limited to four CPU threads, a 512-token context, 16 generated
tokens, and a 120-second end-to-end request timeout; each test has a 150-second
deadline. Tests report model manifest digests and sizes, cold and warm Mistral
timings, embedding timings, Decider latency, and generated-token rate where
Ollama reports token counts. Container memory can be inspected while inference
runs with `docker stats --no-stream`.

## Configuration

`.env.example` contains local defaults for credentials, model tags, Ollama CPU
thread/context/token limits, timeouts, embedding size, Hugging Face revisions,
and the Decider port/thread count. Copy it to `.env` to override values.
`AGENTFOUNDRY_OLLAMA_BASE_URL` can select an alternate Ollama endpoint;
application clients otherwise use Compose DNS at `ollama:11434`. The Decider
endpoint defaults to Compose DNS at `decider:8000`; infrastructure ports remain
internal to Docker.

The Python clients enforce end-to-end HTTP deadlines, validate API responses
and embedding vectors, and close each production request transport after use.
PostgreSQL operations use authenticated SQL and Qdrant uses its configured API
key. Model service healthchecks only establish service readiness; the
application's authenticated storage checks remain separate.

## Troubleshooting and shutdown

- Check readiness and state with `docker compose ps` and logs with
  `docker compose logs app model-init postgres qdrant ollama decider`.
- Watch downloads and startup with `docker compose logs -f model-init ollama
decider`.
- If a model pull fails, restart normally with `docker compose up`; the
  initializer checks persistent caches and resumes missing tags.
- If a credential was changed after PostgreSQL initialized its volume, update
  the role password in PostgreSQL or use a separate test project. Changing
  `POSTGRES_PASSWORD` alone does not change an existing database role.
- Stop the platform with Ctrl+C or `docker compose down`. Both preserve named
  volumes.
