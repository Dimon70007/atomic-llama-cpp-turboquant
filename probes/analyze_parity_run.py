#!/usr/bin/env python3
"""Inspect one task077_mtp_parity run: which requests agree, and where they diverge.

Written because the parity verdict reported "not stable within one shape" for both
arms, and the raw answers show the first two requests differing at word level
("Этот отрывок" vs "Этот фрагмент") - which is the prefill-vs-cache shape
difference. The verdict must not conflate that with a determinism failure.

Run: python3 probes/analyze_parity_run.py logs/task077-parity/<stamp>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _load(run_dir: Path) -> dict[str, Any]:
    """Load results.json from a run directory."""
    return json.loads((run_dir / "results.json").read_text(encoding="utf-8"))


def _shape(record: dict[str, Any]) -> str:
    """Classify a request by the batch shape it decoded in."""
    cache_n = record.get("cache_n")
    if cache_n is None:
        return "unknown"
    return "prefill" if int(cache_n) == 0 else "cache-read"


def main(argv: list[str]) -> int:
    """Print a per-arm, per-shape determinism table."""
    if not argv:
        print(__doc__)
        return 2
    run_dir = Path(argv[0])
    data = _load(run_dir)

    for arm in ("nomtp", "mtp"):
        records = data[arm]["results"]
        print(f"== {arm} ==")
        for record in records:
            print(
                f"  req {record['request']}: {_shape(record):<10} "
                f"hash={record.get('hash')} pred={record.get('predicted_n')} "
                f"draft={record.get('draft_n')} accepted={record.get('draft_n_accepted')}"
            )
        by_shape: dict[str, list[str]] = {}
        for record in records:
            by_shape.setdefault(_shape(record), []).append(str(record.get("hash")))
        for shape, hashes in by_shape.items():
            distinct = len(set(hashes))
            verdict = "STABLE" if distinct == 1 else f"DRIFT ({distinct} distinct)"
            print(f"  {shape:<10}: {verdict} {hashes}")
        print()

    nomtp = {r["request"]: r for r in data["nomtp"]["results"]}
    mtp = {r["request"]: r for r in data["mtp"]["results"]}
    print("== cross-arm, same request index ==")
    for index in sorted(set(nomtp) & set(mtp)):
        a = nomtp[index]
        b = mtp[index]
        same = a.get("hash") == b.get("hash")
        print(
            f"  req {index} ({_shape(a)}): nomtp={a.get('hash')} mtp={b.get('hash')} "
            f"{'IDENTICAL' if same else 'different'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
