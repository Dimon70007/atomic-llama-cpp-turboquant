#!/usr/bin/env bash
# TASK-077.14 — canonical accuracy + reproducibility matrix.
#
# THE standard test for comparing models, ubatch values and KV cache quantisation.
# Replaces the ad-hoc command sequences used earlier in the family, each of which
# was missing one of the controls this script enforces.
#
# What it measures, as THREE SEPARATE AXES (never merged, see TASK-077.13):
#   1. accuracy          - KL of each KV type against an f32 reference, SAME ubatch
#   2. self-consistency  - round-trip KL (must be ~0 for every type; a defect signal)
#   3. reproducibility   - prefill-one-batch vs split, per KV type
#
# Controls this script enforces, each of which was violated at least once before:
#   - reference and subject generated at the SAME n_ubatch, n_ctx, prompt, K type, build
#   - f16-vs-f32 reference floor checked and printed, not assumed
#   - every cell run REPS times and required byte-identical
#   - the full parameter block printed with the results
#
# Usage:
#   tests/run-task077-accuracy-matrix.sh <model.gguf> [<model2.gguf> ...]
#
# Env:
#   BUILD_DIR   build directory holding bin/test-task077-kv-logit-parity (required)
#   REPS        repeats per cell (default 2)
#   UBATCHES    space-separated ubatch list (default "512 1024")
#   TYPES       KV V types (default "q8_0 turbo4 turbo3")
#   CTX         n_ctx (default 16384)
#   MAXTOK      prompt token cap (default 7434)
#   PROMPT      prompt file (default logs/task077-st14/prompt-7k.txt if present,
#               else tests/fixtures/task066/task066_pierre_dolokhov_duel_2k.prompt.txt)
#   NGL         GPU layers (default 999)
#   OUT_ROOT    output root (default logs/task077.14)
#
# Exit: 0 all required cells ran and were deterministic, 1 a determinism or parse
#       failure, 2 bad input.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-}"
REPS="${REPS:-2}"
UBATCHES="${UBATCHES:-512 1024}"
TYPES="${TYPES:-q8_0 turbo4 turbo3}"
CTX="${CTX:-16384}"
MAXTOK="${MAXTOK:-7434}"
NGL="${NGL:-999}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/logs/task077.14}"

fail() { echo "FAIL: $*" >&2; exit 1; }

[[ $# -ge 1 ]] || fail "usage: $0 <model.gguf> [<model2.gguf> ...]"
[[ -n "$BUILD_DIR" ]] || fail "BUILD_DIR is required (no silent default build)"
BIN="${BUILD_DIR}/bin/test-task077-kv-logit-parity"
[[ -x "$BIN" ]] || fail "missing $BIN"

if [[ -z "${PROMPT:-}" ]]; then
  if [[ -f "${REPO_ROOT}/logs/task077-st14/prompt-7k.txt" ]]; then
    PROMPT="${REPO_ROOT}/logs/task077-st14/prompt-7k.txt"
  else
    PROMPT="${REPO_ROOT}/tests/fixtures/task066/task066_pierre_dolokhov_duel_2k.prompt.txt"
    MAXTOK=512
  fi
fi
[[ -f "$PROMPT" ]] || fail "prompt not found: $PROMPT"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_ROOT}/${STAMP}"
mkdir -p "${OUT_DIR}"
REPORT="${OUT_DIR}/matrix.md"

BUILD_ID="$(cd "${BUILD_DIR}" && git rev-parse --short HEAD 2>/dev/null || echo unknown)"

{
  echo "# TASK-077.14 accuracy / reproducibility matrix"
  echo
  echo "| item | value |"
  echo "|---|---|"
  echo "| stamp | ${STAMP} |"
  echo "| build dir | ${BUILD_DIR} |"
  echo "| build commit | ${BUILD_ID} |"
  echo "| binary | ${BIN} |"
  echo "| prompt | ${PROMPT} (cap ${MAXTOK}) |"
  echo "| n_ctx | ${CTX} |"
  echo "| ngl | ${NGL} |"
  echo "| ubatches | ${UBATCHES} |"
  echo "| KV types | ${TYPES} |"
  echo "| repeats | ${REPS} |"
  echo "| K type | q8_0 (hardcoded in harness) |"
  echo
} > "$REPORT"

# Column layout, verified against the harness output:
#
#   "vs <type> prefill   max  p50  p99  p99.9  rms  KL  n>eps  top1"
#    $1..$3            $4   $5   $6   $7     $8   $9  $10    $11
#
#   "kv roundtrip vs straight   max  p50  p99  p99.9  rms  KL  n>eps  top1"
#    $1..$4                    $5   $6   $7   $8     $9   $10 $11    $12
#
#   "prefill one batch vs split   max  p50  p99  p99.9  rms  KL  n>eps  top1"
#    $1..$5                      $6   $7   $8   $9     $10  $11 $12    $13
#
# Positional, because the KL header is "KL(a||b)" and a name match on "KL" misses it.
acc_kl()   { awk '{ print $9 }'; }
acc_max()  { awk '{ print $4 }'; }
rt_kl()    { awk '{ print $10 }'; }
split_max() { awk '{ print $6 }'; }

run_cell() {  # model type ub extra -> prints "max KL"
  local model="$1" type="$2" ub="$3" extra="${4:-}"
  # shellcheck disable=SC2086
  "$BIN" -m "$model" -f "$PROMPT" --ctv "$type" --n-ctx "$CTX" --ngl "$NGL" \
      --max-prompt-tokens "$MAXTOK" --ub-a "$ub" $extra 2>/dev/null
}

for MODEL in "$@"; do
  [[ -f "$MODEL" ]] || fail "model not found: $MODEL"
  MODEL_NAME="$(basename "$MODEL")"
  echo "## ${MODEL_NAME}" >> "$REPORT"
  echo >> "$REPORT"

  for UB in $UBATCHES; do
    REF="${OUT_DIR}/$(echo "${MODEL_NAME}" | tr -c 'A-Za-z0-9._-' '_')-ref-f32-ub${UB}.bin"

    # --- reference: f32 at THIS ubatch, so reference and subject share the shape ---
    if [[ ! -f "$REF" ]]; then
      run_cell "$MODEL" f32 "$UB" "--dump ${REF}" >/dev/null \
        || fail "reference dump failed: ${MODEL_NAME} ub=${UB}"
    fi

    # --- floor check: f16 against the f32 reference must be exactly 0 ---
    FLOOR_LINE="$(run_cell "$MODEL" f16 "$UB" "--compare-with ${REF}" | grep -E '^vs f16' || true)"
    [[ -n "$FLOOR_LINE" ]] || fail "no f16 floor row: ${MODEL_NAME} ub=${UB}"
    FLOOR_KL="$(echo "$FLOOR_LINE" | acc_kl)"
    [[ -n "$FLOOR_KL" ]] || fail "could not parse the f16 floor row: ${FLOOR_LINE}"
    [[ "$FLOOR_KL" == "0" ]] \
      || echo "WARN: f16-vs-f32 floor is ${FLOOR_KL}, not 0 (${MODEL_NAME} ub=${UB}) - ranking is relative to that floor" >&2

    echo "### ub ${UB}" >> "$REPORT"
    echo >> "$REPORT"
    echo "floor (f16 vs f32 ref): KL ${FLOOR_KL}" >> "$REPORT"
    echo >> "$REPORT"
    echo "| KV type | accuracy KL vs f32 | max abs | roundtrip KL | batch-split max | reps identical |" >> "$REPORT"
    echo "|---|---:|---:|---:|---:|---|" >> "$REPORT"

    for T in $TYPES; do
      acc_vals=(); rt_vals=(); split_vals=(); acc_max=""
      for _ in $(seq 1 "$REPS"); do
        ROW="$(run_cell "$MODEL" "$T" "$UB" "--compare-with ${REF}" | grep -E "^vs ${T}" || true)"
        [[ -n "$ROW" ]] || fail "no accuracy row for ${T}: ${MODEL_NAME} ub=${UB}"
        acc_vals+=("$(echo "$ROW" | acc_kl)")
        acc_max="$(echo "$ROW" | acc_max)"

        RT="$(run_cell "$MODEL" "$T" "$UB" "--roundtrip" | grep -E '^kv roundtrip' || true)"
        if [[ -n "$RT" ]]; then
          rt_vals+=("$(echo "$RT" | rt_kl)")
        else
          rt_vals+=("n/a")
        fi

        SPLIT="$(run_cell "$MODEL" "$T" "$UB" "" | grep -E '^prefill one batch' || true)"
        split_vals+=("$(echo "$SPLIT" | split_max)")
      done

      uniq_acc="$(printf '%s\n' "${acc_vals[@]}" | sort -u | wc -l)"
      uniq_rt="$(printf '%s\n' "${rt_vals[@]}" | sort -u | wc -l)"
      uniq_sp="$(printf '%s\n' "${split_vals[@]}" | sort -u | wc -l)"
      DET="yes"
      [[ "$uniq_acc" -eq 1 && "$uniq_rt" -eq 1 && "$uniq_sp" -eq 1 ]] || DET="**NO**"

      echo "| \`${T}\` | ${acc_vals[0]} | ${acc_max} | ${rt_vals[0]} | ${split_vals[0]} | ${DET} |" >> "$REPORT"
    done
    echo >> "$REPORT"

    # Determinism is a hard requirement: a cell that is not reproducible cannot be compared.
    grep -q '| \*\*NO\*\* |' "$REPORT" && fail "non-deterministic cell detected - see ${REPORT}"
  done
done

echo "report: ${REPORT}"
cat "$REPORT"