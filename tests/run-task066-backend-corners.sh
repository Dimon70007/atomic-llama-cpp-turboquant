#!/usr/bin/env bash
# TASK-066 / TASK-110 — backend-agnostic alias for run-task066-metal-corners.sh.
# Sets BACKEND_FILTER default (MTL0 Darwin / CUDA0 else) then execs the umbrella.
#
# Usage:
#   SUITE=fa ./tests/run-task066-backend-corners.sh
#   BACKEND_FILTER=CUDA0 SUITE=all BUILD_DIR=build-task069-cuda-on ./tests/run-task066-backend-corners.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "${REPO_ROOT}/tests/task066_default_backend_filter.sh"
export BACKEND_FILTER="$(task066_default_backend_filter)"
echo "NOTE: BACKEND_FILTER=${BACKEND_FILTER}" >&2
exec bash "${REPO_ROOT}/tests/run-task066-metal-corners.sh" "$@"
