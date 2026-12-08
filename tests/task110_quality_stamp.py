#!/usr/bin/env python3
"""TASK-110: stamp greedy MTP vs nomtp short-duel cells (H2 + Q2).

Reads a run-task066-mtp-vs-nomtp-ladder OUT_DIR, writes quality.md / quality.json
with first text mismatch, draft acceptance evidence, and 064 Q2 duel rubric.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Final

from task110_duel_rubric import score_voyna_ch3_duel

_DRAFT_ACC_RE: Final[re.Pattern[str]] = re.compile(
    r"draft acceptance\s*=\s*([0-9.]+)", re.I
)
_DRAFT_N_RE: Final[re.Pattern[str]] = re.compile(
    r"draft_n(?:_accepted)?\s*[:=]\s*(\d+)", re.I
)


def _read_text(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _first_diff(a: str, b: str) -> dict[str, Any]:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            lo = max(0, i - 24)
            hi = min(max(len(a), len(b)), i + 24)
            return {
                "match": False,
                "index": i,
                "a_ctx": a[lo:hi],
                "b_ctx": b[lo:hi],
            }
    if len(a) != len(b):
        return {
            "match": False,
            "index": n,
            "a_ctx": a[max(0, n - 24) : n + 24],
            "b_ctx": b[max(0, n - 24) : n + 24],
        }
    return {"match": True, "index": None, "a_ctx": "", "b_ctx": ""}


def _parse_accepts(evidence: str, cli_log: str) -> dict[str, Any]:
    blob = f"{evidence}\n{cli_log}"
    rate: float | None = None
    m = _DRAFT_ACC_RE.search(blob)
    if m:
        try:
            rate = float(m.group(1))
        except ValueError:
            rate = None
    draft_n: int | None = None
    draft_n_accepted: int | None = None
    for m2 in _DRAFT_N_RE.finditer(blob):
        # best-effort; llama-cli often only prints acceptance rate
        val = int(m2.group(1))
        if "accepted" in m2.group(0).lower():
            draft_n_accepted = val
        else:
            draft_n = val
    engaged = bool(
        re.search(
            r"draft acceptance|\[spec\]|draft-mtp|adding speculative",
            blob,
            re.I,
        )
    )
    # H2 class: accepts ≫ 0. Rate>0 or explicit accepted count implies not reject-skip.
    accepts_positive = bool(
        (draft_n_accepted is not None and draft_n_accepted > 0)
        or (rate is not None and rate > 0.0)
        or engaged
    )
    return {
        "draft_acceptance_rate": rate,
        "draft_n": draft_n,
        "draft_n_accepted": draft_n_accepted,
        "mtp_engaged": engaged,
        "h2_accepts_positive": accepts_positive,
        "h2_reject_skip_falsified": bool(
            (draft_n_accepted is not None and draft_n_accepted > 0)
            or (rate is not None and rate > 0.0)
        ),
    }


def find_cell_dirs(out_dir: Path) -> tuple[Path | None, Path | None]:
    cells = out_dir / "cells"
    if not cells.is_dir():
        return None, None
    nomtp: Path | None = None
    mtp: Path | None = None
    for child in sorted(cells.iterdir()):
        if not child.is_dir():
            continue
        name = child.name
        if name.endswith("-nomtp") and nomtp is None:
            nomtp = child
        if name.endswith("-mtp") and not name.endswith("-nomtp") and mtp is None:
            mtp = child
    return nomtp, mtp


def stamp(out_dir: Path) -> dict[str, Any]:
    nomtp_dir, mtp_dir = find_cell_dirs(out_dir)
    if nomtp_dir is None or mtp_dir is None:
        raise SystemExit(
            f"FAIL: need cells/*-nomtp and cells/*-mtp under {out_dir}"
        )
    nomtp_text = _read_text(nomtp_dir / "generation.txt")
    mtp_text = _read_text(mtp_dir / "generation.txt")
    evidence = _read_text(mtp_dir / "mtp-evidence.txt")
    cli_log = _read_text(mtp_dir / "cli.log")
    accepts = _parse_accepts(evidence, cli_log)
    diff = _first_diff(nomtp_text, mtp_text)
    q_nomtp = score_voyna_ch3_duel(nomtp_text)
    q_mtp = score_voyna_ch3_duel(mtp_text)
    payload: dict[str, Any] = {
        "out_dir": str(out_dir.resolve()),
        "nomtp_cell": nomtp_dir.name,
        "mtp_cell": mtp_dir.name,
        "first_diff": diff,
        "nomtp_rubric": q_nomtp,
        "mtp_rubric": q_mtp,
        "accepts": accepts,
        "theory_lock": "omissions != reject-skip (066 ST-3.2h); H2 uses accept evidence",
    }
    (out_dir / "quality.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# TASK-110 quality stamp (short duel)",
        "",
        f"- out_dir: `{out_dir}`",
        f"- first_diff.match: {diff['match']}",
        f"- first_diff.index: {diff['index']}",
        f"- draft_acceptance_rate: {accepts['draft_acceptance_rate']}",
        f"- draft_n / draft_n_accepted: {accepts['draft_n']} / {accepts['draft_n_accepted']}",
        f"- mtp_engaged: {accepts['mtp_engaged']}",
        f"- H2 accepts_positive: {accepts['h2_accepts_positive']}",
        f"- H2 reject-skip falsified (rate/count>0): {accepts['h2_reject_skip_falsified']}",
        f"- nomtp Q2: {q_nomtp}",
        f"- mtp Q2: {q_mtp}",
        "",
    ]
    (out_dir / "quality.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"==> wrote {out_dir / 'quality.md'}")
    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="TASK-110 quality stamp for mtp-vs-nomtp OUT_DIR")
    p.add_argument("out_dir", type=Path, help="ladder stamp directory")
    args = p.parse_args(argv)
    if not args.out_dir.is_dir():
        print(f"FAIL: out_dir not a directory: {args.out_dir}", file=sys.stderr)
        return 2
    stamp(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
