# AgentFoundry

AgentFoundry is a Python 3.13 application foundation with persistent PostgreSQL
and Qdrant storage. The current CLI verifies authenticated connectivity to both
services and then prints its existing greeting. It does not create
application-specific tables or vector collections.

## Architecture

```mermaid
flowchart LR
    app[AgentFoundry CLI] -->|PostgreSQL protocol| postgres[(PostgreSQL 17)]
    app -->|Authenticated REST API| qdrant[(Qdrant 1.20)]
    postgres --> pgvol[(postgres-data volume)]
    qdrant --> qvol[(qdrant-data volume)]
```

- PostgreSQL will hold future checkpoints, conversations, ingestion metadata,
  approvals, and execution records. Phase 01 intentionally adds no schema.
- Qdrant provides authenticated vector and payload storage. Embeddings and
  production collections are future work.
- All three services use a private internal Docker network. Database ports are
  not published to the host.

## Deployment

Prerequisites: Docker Engine or Docker Desktop with the Compose v2 plugin, and
internet access to pull the pinned service images and build the application
image. No host PostgreSQL or Qdrant installation, `.env` file, or database
initialization command is needed.

Start the platform with:

```sh
docker compose up
```

Compose builds the local application image automatically. PostgreSQL and Qdrant
initialize on first start, become healthy, and then the CLI checks authenticated
network connectivity to both. The CLI remains a one-shot process; the storage
services keep running.

The named volumes `agentfoundry_postgres-data` and `agentfoundry_qdrant-data`
preserve database records and vectors across container recreation and
`docker compose down`. A regular `docker compose down` stops and removes
containers and the project network while retaining those volumes. Do not use
`docker compose down --volumes` on a deployment whose data should be retained.

The built-in PostgreSQL password and Qdrant API key are public development
defaults. They are suitable only for local development. Set overrides in the
shell or an untracked `.env` file before starting a shared deployment. For a
starting point, copy `.env.example` to `.env` and replace both values. Never
commit real credentials.

## Local development

Prerequisites: Python 3.13.18 and uv. Install the project and development
dependencies, then run the default unit suite:

```sh
uv sync --locked
uv run pytest --cov=agentfoundry --cov-branch --cov-report=term-missing
```

The unit suite is fast and does not require Docker services. Build the source
distribution and wheel with:

```sh
uv build
```

## Integration tests

Prerequisites: Docker Engine/Desktop and Compose v2. Integration tests run in a
container on an isolated Compose project and do not publish service ports or
touch the normal `agentfoundry` volumes:

```sh
bash scripts/test-integration.sh
```

The script checks authenticated PostgreSQL TCP access, SQL insertion and
retrieval, rejection of incorrect PostgreSQL and Qdrant credentials, Qdrant
collection/vector search with deterministic synthetic vectors, and data
persistence after both storage containers are recreated. It removes only the
unique volumes created for that test run.

## Configuration

Compose passes these variables to the application and corresponding service:

| Variable                         | Default                       | Purpose                  |
| -------------------------------- | ----------------------------- | ------------------------ |
| `AGENTFOUNDRY_POSTGRES_DB`       | `agentfoundry`                | PostgreSQL database name |
| `AGENTFOUNDRY_POSTGRES_USER`     | `agentfoundry`                | PostgreSQL login         |
| `AGENTFOUNDRY_POSTGRES_PASSWORD` | `agentfoundry-dev-only`       | PostgreSQL password      |
| `AGENTFOUNDRY_QDRANT_API_KEY`    | `agentfoundry-dev-qdrant-key` | Qdrant API key           |

The application also accepts `AGENTFOUNDRY_POSTGRES_HOST`,
`AGENTFOUNDRY_POSTGRES_PORT`, `AGENTFOUNDRY_POSTGRES_CONNECT_TIMEOUT_SECONDS`,
`AGENTFOUNDRY_POSTGRES_POOL_TIMEOUT_SECONDS`, `AGENTFOUNDRY_QDRANT_HOST`,
`AGENTFOUNDRY_QDRANT_PORT`, and `AGENTFOUNDRY_QDRANT_TIMEOUT_SECONDS` for direct
configuration. Compose uses service DNS names `postgres` and `qdrant` with
internal ports `5432` and `6333`.

Secrets are represented as Pydantic `SecretStr` values and are never included in
application connectivity logs or safe error messages. Qdrant REST/gRPC ports
are reachable only by services on the internal Docker network. Local Compose
uses HTTP on that single-host network; the Qdrant API key is not encrypted in
transit there. Keep untrusted containers off the network and configure TLS
before connecting over a network outside the local Docker host.

## Troubleshooting and shutdown

- Check readiness and state with `docker compose ps`.
- Read service logs with `docker compose logs app postgres qdrant`; application
  connection errors identify the service and exception type without printing
  credentials.
- If a credential was changed after the PostgreSQL volume was initialized,
  PostgreSQL retains the original database role password. Update the role in
  PostgreSQL or use a new isolated volume; changing `POSTGRES_PASSWORD` alone
  does not alter an existing database.
- Stop the platform with Ctrl+C or `docker compose down`. Both preserve named
  data volumes.
