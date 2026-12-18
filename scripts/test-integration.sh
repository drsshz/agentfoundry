#!/usr/bin/env bash
set -euo pipefail

project="agentfoundry-it-${RANDOM}-$$"
export AGENTFOUNDRY_TEST_RUN_ID="${project//-/_}"
compose=(
  docker compose
  --project-name "${project}"
  --file compose.yaml
  --file compose.integration.yaml
  --profile integration
)

cleanup() {
  "${compose[@]}" down --volumes --remove-orphans >/dev/null 2>&1 || true
}
trap cleanup EXIT

"${compose[@]}" up --detach --wait postgres qdrant

export AGENTFOUNDRY_TEST_PHASE=seed
"${compose[@]}" run --rm integration pytest -o addopts= -m integration tests/integration/test_storage_integration.py

# Recreate both services without removing their isolated named volumes.
"${compose[@]}" down
"${compose[@]}" up --detach --wait postgres qdrant

export AGENTFOUNDRY_TEST_PHASE=verify
"${compose[@]}" run --rm integration pytest -o addopts= -m integration -k persistence tests/integration/test_storage_integration.py

echo "PostgreSQL and Qdrant integration tests passed; isolated test volumes will now be removed."
