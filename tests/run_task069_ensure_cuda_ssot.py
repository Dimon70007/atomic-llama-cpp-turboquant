#!/usr/bin/env python3
"""Re-pin CMAKE_CUDA_COMPILER for a TASK-069 build dir (CUDA SSOT).

Used by operators / TASK-110 when ON cache still points at a missing
``/usr/bin/nvcc``. Prefer ``./tests/run-task069-cuda-e2e.sh suite`` which
calls the same helper via ``ensure_builds``; this entry is for a one-shot
reconfigure without running the full inventory.

Usage (fork root):
  ./tests/run_task069_ensure_cuda_ssot.py --build-dir build-task069-cuda-on
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from run_task069_cuda_suite_compare import ensure_cuda_cmake_compiler, utc_stamp


def main() -> int:
    p = argparse.ArgumentParser(description="Re-pin CUDA SSOT nvcc in a cmake build dir")
    p.add_argument(
        "--build-dir",
        type=Path,
        required=True,
        help="path to build-task069-cuda-on (or sibling)",
    )
    p.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="directory for reconfigure log (default: logs/task069-cuda-ssot-*)",
    )
    args = p.parse_args()
    build_dir = args.build_dir.resolve()
    if not build_dir.is_dir():
        print(f"FAIL: BUILD_DIR missing: {build_dir}", file=sys.stderr)
        return 2
    repo = Path(__file__).resolve().parents[1]
    log_dir = args.log_dir or (repo / "logs" / f"task069-cuda-ssot-{utc_stamp()}")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "cmake-build.log"
    env = dict(os.environ)
    want = ensure_cuda_cmake_compiler(build_dir, log_path, env)
    print(f"OK: CMAKE_CUDA_COMPILER → {want}")
    print(f"log_dir={log_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
