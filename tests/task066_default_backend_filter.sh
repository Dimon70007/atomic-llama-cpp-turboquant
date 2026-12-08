#!/usr/bin/env bash
# Shared default for test-backend-ops -b (TASK-066 / TASK-110).
# Darwin Metal → MTL0; otherwise CUDA0. Empty BACKEND_FILTER is refused.
# Source from corner runners:  source "$(dirname "$0")/task066_default_backend_filter.sh"

task066_default_backend_filter() {
  if [[ -n "${BACKEND_FILTER:-}" ]]; then
    if [[ -z "${BACKEND_FILTER// }" ]]; then
      echo "FAIL: BACKEND_FILTER is empty (refusing silent backend)" >&2
      return 2
    fi
    printf '%s\n' "${BACKEND_FILTER}"
    return 0
  fi
  case "$(uname -s 2>/dev/null || echo unknown)" in
    Darwin) printf 'MTL0\n' ;;
    *) printf 'CUDA0\n' ;;
  esac
}
