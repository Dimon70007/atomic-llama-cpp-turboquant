#!/usr/bin/env bash
# TASK-110 — CUDA Qwen3.8 built-in MTP short-duel quality localizer (fork-local).
#
# Runs greedy MTP vs nomtp on the Pierre/Dolokhov fixture, then stamps H2/Q2.
# Fail-closed: TASK066_MODEL required (no silent weight substitution).
#
# Usage (from fork root):
#   TASK066_MODEL=/path/to/Qwen3.8-…Q4_K_M.gguf \
#     ./tests/run-task110-cuda-quality.sh
#   DRY_RUN=1 TASK066_MODEL=/path/to.gguf ./tests/run-task110-cuda-quality.sh
#
# Preferred parent entry:
#   make task110-cuda-quality TASK066_MODEL=/path/to.gguf

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_SUITE_CONFIG="${REPO_ROOT}/tests/fixtures/task110/cuda-qwen38-mtp.reference.yaml"
KNOBS_PY="${REPO_ROOT}/tests/task069_suite_knobs.py"
LADDER="${REPO_ROOT}/tests/run-task066-mtp-vs-nomtp-ladder.sh"
STAMP_PY="${REPO_ROOT}/tests/task110_quality_stamp.py"

fail() { echo "FAIL: $*" >&2; exit 2; }

[[ -f "${KNOBS_PY}" ]] || fail "missing ${KNOBS_PY}"
[[ -f "${LADDER}" ]] || fail "missing ${LADDER}"
[[ -f "${STAMP_PY}" ]] || fail "missing ${STAMP_PY}"

if [[ -z "${TASK066_MODEL:-}" ]]; then
  fail "missing required TASK066_MODEL=/path/to/Qwen3.8-…Q4_K_M.gguf (refusing silent model substitution)"
fi
[[ -f "${TASK066_MODEL}" ]] || fail "TASK066_MODEL not a file: ${TASK066_MODEL}"

SUITE_CONFIG="${TASK069_SUITE_CONFIG:-${DEFAULT_SUITE_CONFIG}}"
[[ -f "${SUITE_CONFIG}" ]] || fail "TASK069_SUITE_CONFIG not a file: ${SUITE_CONFIG}"

# shellcheck disable=SC1090
eval "$(python3 "${KNOBS_PY}" --config "${SUITE_CONFIG}" --export-shell)"

export TASK066_MODEL
export MAIN_GGUF="${TASK066_MODEL}"
export TASK066_SHARED_NEXTN="${TASK069_SHARED_NEXTN:-1}"
export TASK069_SHARED_NEXTN="${TASK066_SHARED_NEXTN}"
# Built-in NextN: draft path is the main GGUF (ladder uses SHARED_NEXTN=1).
export DRAFT_GGUF="${TASK066_MODEL}"
export TASK066_DRAFT="${TASK066_MODEL}"
export TASK066_MODEL_DRAFT=""

BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build-task069-cuda-on}"
[[ -d "${BUILD_DIR}" ]] || fail "BUILD_DIR missing: ${BUILD_DIR}"
export BUILD_DIR

export TASK066_SAMPLE_MODE="${TASK066_SAMPLE_MODE:-greedy}"
export TASK066_UBATCH_LIST="${TASK066_UBATCH_LIST:-512}"
export TASK066_CELL_MODES="${TASK066_CELL_MODES:-both}"
export TASK066_N_PREDICT="${TASK066_N_PREDICT:-512}"
export TASK066_ALLOW_SHARED_METAL="${TASK066_ALLOW_SHARED_METAL:-1}"
export TASK066_STOP_ON_FAIL="${TASK066_STOP_ON_FAIL:-1}"
export TASK066_REQUIRE_GPU="${TASK066_REQUIRE_GPU:-1}"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${1:-${REPO_ROOT}/logs/task110-cuda-quality-${STAMP}}"
mkdir -p "${OUT_DIR}"

echo "==> TASK-110 CUDA quality (shared NextN)"
echo "    model=${TASK066_MODEL}"
echo "    config=${SUITE_CONFIG}"
echo "    build=${BUILD_DIR}"
echo "    sample=${TASK066_SAMPLE_MODE} ubatch=${TASK066_UBATCH_LIST}"
echo "    out=${OUT_DIR}"

bash "${LADDER}" "${OUT_DIR}"
python3 "${STAMP_PY}" "${OUT_DIR}"
echo "OK: TASK-110 quality → ${OUT_DIR}"
