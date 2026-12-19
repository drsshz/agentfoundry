#!/usr/bin/env bash
set -euo pipefail

# The Decider CPU checkpoint and a 7B Ollama model both use several GB of RAM.
# Run one inference pass per backend, then verify the persistent caches after
# container recreation.
export AGENTFOUNDRY_TEST_RUN_ID="${AGENTFOUNDRY_TEST_RUN_ID:-model-integration}"

compose=(
  docker compose
  --file compose.yaml
  --file compose.integration.yaml
  --profile model-integration
)

restore_platform() {
  local test_status=$?
  trap - EXIT
  if ! docker compose --file compose.yaml up --detach --wait; then
    printf 'Failed to restore the default AgentFoundry services.\n' >&2
    if [[ ${test_status} -eq 0 ]]; then
      test_status=1
    fi
  fi
  exit "${test_status}"
}

trap restore_platform EXIT

"${compose[@]}" stop decider
"${compose[@]}" run --rm --no-deps model-integration

"${compose[@]}" up --detach --no-deps --force-recreate --wait ollama
"${compose[@]}" run --rm --no-deps model-integration \
  pytest -o addopts= -m model_integration -k required_ollama_tags_report_digests_sizes_and_quantization \
  tests/integration/test_model_integration.py

"${compose[@]}" stop ollama
"${compose[@]}" up --detach --no-deps --force-recreate --wait decider
"${compose[@]}" run --rm --no-deps decider-integration

"${compose[@]}" up --detach --no-deps --force-recreate --wait decider

# The EXIT trap restores the default platform after success, failure, or interruption.
