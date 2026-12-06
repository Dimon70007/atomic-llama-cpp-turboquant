#!/usr/bin/env bash
# Verify rebased dg-metall-fixed-turboquant48 against shipped suite.
# Metal must be free (refuses if llama-server is running).
#
#   bash probes/verify-rebase-post.sh units
#   bash probes/verify-rebase-post.sh models
#   bash probes/verify-rebase-post.sh all
#
# Env: BUILD_DIR, TASK077_ARGS, TASK077_MODEL, TASK0731_MODEL, TASK073_MODEL,
#      TASK068_MODEL + TASK068_CTX (both required for TASK-068).
# Logs: logs/verify-rebase-<stamp>/

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${BUILD_DIR:-${REPO}/build-verify}"
MODE="${1:-units}"

case "${MODE}" in
    units|models|all) ;;
    *) echo "usage: $0 [units|models|all]" >&2; exit 2 ;;
esac

if [[ ! -f "${BUILD}/CMakeCache.txt" ]]; then
    echo "no configured build at ${BUILD} - run:" >&2
    echo "  cmake -S ${REPO} -B ${BUILD} -G Ninja -DCMAKE_BUILD_TYPE=Release \\" >&2
    echo "        -DGGML_METAL=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \\" >&2
    echo "        -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON" >&2
    exit 2
fi

if pgrep -f "llama-server" > /dev/null 2>&1; then
    echo "a llama-server is running (Metal is exclusive) - stop it first:" >&2
    pgrep -fl "llama-server" >&2
    exit 3
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${REPO}/logs/verify-rebase-${STAMP}"
mkdir -p "${OUT}"

GIT_HEAD="$(git -C "${REPO}" rev-parse --short HEAD)"
{
    echo "branch : $(git -C "${REPO}" rev-parse --abbrev-ref HEAD)"
    echo "head   : ${GIT_HEAD}"
    echo "build  : ${BUILD}"
    echo "mode   : ${MODE}"
    echo "date   : $(date -u +%FT%TZ)"
    echo "metal binaries:"
    ls -l "${BUILD}/bin/llama-server" "${BUILD}/bin/test-backend-ops" 2>/dev/null | sed 's/^/  /'
} | tee "${OUT}/state.txt"

declare -a NAMES=()
declare -a VERDICTS=()
declare -a NOTES=()

record() {
    NAMES+=("$1")
    VERDICTS+=("$2")
    NOTES+=("${3:-}")
}

ctest_stage() {
    local name="$1"
    shift
    local log="${OUT}/${name}.log"
    echo
    echo "=== ${name}: ctest $* ==="
    ( cd "${BUILD}" && ctest "$@" --output-on-failure > "${log}" 2>&1 )
    local rc=$?
    local tail_line
    tail_line="$(grep -E "^[0-9]+% tests passed" "${log}" | tail -1)"
    echo "    rc=${rc} ${tail_line}"
    if grep -qE "tests passed, 0 tests failed" "${log}"; then
        record "${name}" PASS "${tail_line}"
    else
        record "${name}" FAIL "rc=${rc} ${tail_line} (see ${log})"
        grep -E "^The following tests FAILED:" -A 12 "${log}" | sed 's/^/    /'
    fi
    return 0
}

run_bin() {
    local name="$1"
    shift
    local log="${OUT}/${name}.log"
    echo
    echo "=== ${name}: $(basename "$1") ${*:2} ==="
    "$@" > "${log}" 2>&1
    local rc=$?
    if [[ ${rc} -eq 0 ]]; then
        record "${name}" PASS "rc=0"
    else
        record "${name}" FAIL "rc=${rc} (see ${log})"
        grep -E "FAIL|not supported|failed to" "${log}" | head -6 | sed 's/^/    /'
    fi
    return 0
}

ctest_stage turbo-units -L turbo -E "task068|task073|task077" -j 1
ctest_stage turbo-invariance -R "batch-invariance|row0-parity|q8-brackets-schedule|task073-mtp-state-codec|task0731-checkpoint-pos-next|task071|gdn-ingredient-replay" -j 1
ctest_stage main -L main -E "test-backend-ops" -j 4
ctest_stage quant -R "test-quantize-fns|test-quantize-perf" -j 1

if [[ -x "${BUILD}/bin/test-backend-ops" ]]; then
    run_bin backend-ops-full "${BUILD}/bin/test-backend-ops"
    run_bin backend-ops-turbo "${BUILD}/bin/test-backend-ops" -b MTL0 -o TURBO_WHT,MUL_MAT -p "tq3_1s|tq4_1s|turbo"
fi

if [[ "${MODE}" == "models" || "${MODE}" == "all" ]]; then
    GEMMA="${TASK077_MODEL:-${HOME}/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf}"
    GROOT="${TASK073_MODEL:-${HOME}/models/Groot-19B-A3B-261023-Q4_K_M.gguf}"

    if [[ -f "${GEMMA}" ]]; then
        name="task077-kv-parity"
        log="${OUT}/${name}.log"
        echo
        echo "=== ${name} (gemma IQ4_XS) ==="
        ( cd "${REPO}" && BUILD_DIR="${BUILD}" TASK077_MODEL="${GEMMA}" \
            TASK077_OUT="${OUT}/task077" ARGS="${TASK077_ARGS:-}" \
            bash tests/run-task077-kv-parity.sh > "${log}" 2>&1 )
        rc=$?
        [[ ${rc} -eq 0 ]] && record "${name}" PASS "rc=0" || record "${name}" FAIL "rc=${rc} (see ${log})"
    else
        record task077-kv-parity SKIP "model missing: ${GEMMA}"
    fi

    if [[ -f "${GEMMA}" ]]; then
        name="task073.1-swa-checkpoint"
        log="${OUT}/${name}.log"
        echo
        echo "=== ${name} (gemma IQ4_XS, MTP off) ==="
        ( cd "${REPO}" && BUILD_DIR="${BUILD}" TASK0731_MODEL="${GEMMA}" \
            TASK073_OUT="${OUT}/task073.1" \
            bash tests/run-task073.1-swa-checkpoint.sh > "${log}" 2>&1 )
        rc=$?
        [[ ${rc} -eq 0 ]] && record "${name}" PASS "rc=0" || record "${name}" FAIL "rc=${rc} (see ${log})"
    fi

    if [[ -f "${GROOT}" ]]; then
        name="task073-mtp-checkpoint-repeat"
        log="${OUT}/${name}.log"
        echo
        echo "=== ${name} (Groot Q4_K_M, MTP on) ==="
        ( cd "${REPO}" && BUILD_DIR="${BUILD}" TASK073_MODEL="${GROOT}" \
            TASK073_OUT="${OUT}/task073" \
            bash tests/run-task073-mtp-checkpoint-repeat.sh > "${log}" 2>&1 )
        rc=$?
        [[ ${rc} -eq 0 ]] && record "${name}" PASS "rc=0" || record "${name}" FAIL "rc=${rc} (see ${log})"
    else
        record task073-mtp-checkpoint-repeat SKIP "model missing: ${GROOT}"
    fi

    if [[ -n "${TASK068_MODEL:-}" && -n "${TASK068_CTX:-}" ]]; then
        name="task068-q8-brackets-kl"
        log="${OUT}/${name}.log"
        echo
        echo "=== ${name} (${TASK068_MODEL}, ctx ${TASK068_CTX}) ==="
        ( cd "${REPO}" && BUILD_DIR="${BUILD}" TASK068_MODEL="${TASK068_MODEL}" TASK068_CTX="${TASK068_CTX}" \
            bash tests/run-task068-q8-brackets-kl.sh > "${log}" 2>&1 )
        rc=$?
        [[ ${rc} -eq 0 ]] && record "${name}" PASS "rc=0" || record "${name}" FAIL "rc=${rc} (see ${log})"
    else
        record task068-q8-brackets-kl SKIP "TASK068_MODEL/TASK068_CTX not set (fail-closed by design)"
    fi
fi

echo
echo "================================================================"
printf '%-28s %-6s %s\n' STAGE VERDICT NOTE
for i in "${!NAMES[@]}"; do
    printf '%-28s %-6s %s\n' "${NAMES[$i]}" "${VERDICTS[$i]}" "${NOTES[$i]}"
done
echo "logs: ${OUT}"

FAILED=0
for v in "${VERDICTS[@]}"; do [[ "$v" == FAIL ]] && FAILED=$((FAILED + 1)); done
echo "failed stages: ${FAILED}"
exit 0
