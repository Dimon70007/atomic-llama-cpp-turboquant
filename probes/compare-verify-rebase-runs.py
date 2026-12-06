#!/usr/bin/env python3
"""Compare TASK-077 summary cells between two verify-rebase runs (read-only)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

DET_PAT = re.compile(
    r"\|\s*(q8_0|turbo3\.8|turbo4\.8|turbo3|turbo4)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*"
    r"\|\s*(\w+)\s*\|\s*(yes|no)\s*\|\s*(yes|no)\s*\|\s*([0-9a-f]+)\s*\|"
)
Q8_PAT = re.compile(
    r"\|\s*(\d+)\s*\|\s*(q8_0|turbo[\d.]+)\s*\|\s*([0-9a-f]+)\s*\|\s*(yes|no)\s*\|"
)


def load_text(path: Path) -> str:
    if path.is_dir():
        summaries = sorted(path.rglob("summary.md"))
        if not summaries:
            raise SystemExit(f"no summary.md under {path}")
        return summaries[-1].read_text(encoding="utf-8")
    return path.read_text(encoding="utf-8")


def main() -> int:
    if len(sys.argv) != 3:
        print(
            "usage: compare-verify-rebase-runs.py <pre_summary_or_dir> <post_summary_or_dir>",
            file=sys.stderr,
        )
        return 2
    pre = load_text(Path(sys.argv[1]))
    post = load_text(Path(sys.argv[2]))

    pre_m = {(a, b, c): (d, e, f, g) for a, b, c, d, e, f, g in DET_PAT.findall(pre)}
    post_m = {(a, b, c): (d, e, f, g) for a, b, c, d, e, f, g in DET_PAT.findall(post)}
    print(f"determinism cells PRE={len(pre_m)} POST={len(post_m)}")

    keys = sorted(set(pre_m) | set(post_m))
    diff_hash: list[tuple] = []
    diff_flags: list[tuple] = []
    only_pre: list[tuple] = []
    only_post: list[tuple] = []
    for key in keys:
        if key not in pre_m:
            only_post.append(key)
            continue
        if key not in post_m:
            only_pre.append(key)
            continue
        if pre_m[key][3] != post_m[key][3]:
            diff_hash.append((key, pre_m[key], post_m[key]))
        if pre_m[key][:3] != post_m[key][:3]:
            diff_flags.append((key, pre_m[key], post_m[key]))

    print(f"hash diffs: {len(diff_hash)}")
    for item in diff_hash:
        print(" HASH", item)
    print(f"flag diffs: {len(diff_flags)}")
    for item in diff_flags:
        print(" FLAG", item)
    print(f"only_pre={only_pre}")
    print(f"only_post={only_post}")

    pre_q = {(u, v): (h, y) for u, v, h, y in Q8_PAT.findall(pre)}
    post_q = {(u, v): (h, y) for u, v, h, y in Q8_PAT.findall(post)}
    print(f"q8-anchor rows PRE={len(pre_q)} POST={len(post_q)}")
    for key in sorted(set(pre_q) | set(post_q), key=lambda x: (int(x[0]), x[1])):
        if pre_q.get(key) != post_q.get(key):
            print(" Q8ROW", key, "PRE", pre_q.get(key), "POST", post_q.get(key))

    if not diff_hash and not diff_flags and not only_pre and not only_post:
        print("VERDICT: TASK-077 determinism tables identical")
    else:
        print("VERDICT: TASK-077 tables differ (see above)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
