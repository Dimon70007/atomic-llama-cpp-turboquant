#!/usr/bin/env python3
"""Does a single-token draft change the target's chosen token?

The narrowest possible question about TASK-077 F54/F57: with `n_max 1` and `p_min 0`,
one draft token per round is proposed and verified. If speculative decoding is exact at
greedy, the accepted-token sequence must equal the nomtp one. It does not.

This probe asks the sub-question that decides where to look next: is the divergence
already present in the *first* drafted token, or does it appear later? It compares the
two answer strings token by token and reports the first differing position, then prints
the surrounding context.

If the first divergence is at token 0-2, the defect is in the very first verify; if it is
deep into the answer, something accumulates.

Run:
  python3 probes/first_divergence.py <nomtp-answer.txt> <mtp-answer.txt>
"""

from __future__ import annotations

import sys
from pathlib import Path


def _words(text: str) -> list[str]:
    """Split into word tokens, keeping order and dropping whitespace differences.

    Args:
        text: Input text.

    Returns:
        Ordered word list.
    """
    return text.split()


def main(argv: list[str]) -> int:
    """Report the first differing word index between two answers.

    Args:
        argv: Two answer file paths.

    Returns:
        0 on success, 2 on bad input.
    """
    if len(argv) != 2:
        print(__doc__)
        return 2
    a_path, b_path = Path(argv[0]), Path(argv[1])
    a = _words(a_path.read_text(encoding="utf-8"))
    b = _words(b_path.read_text(encoding="utf-8"))

    limit = min(len(a), len(b))
    first = None
    for index in range(limit):
        if a[index] != b[index]:
            first = index
            break
    if first is None and len(a) == len(b):
        print("IDENTICAL at word level")
        return 0
    if first is None:
        first = limit

    print(f"nomtp words: {len(a)}   mtp words: {len(b)}")
    print(f"first divergence at word {first} (of {limit} compared)")
    print()
    lo = max(0, first - 6)
    hi = min(limit, first + 10)
    print("nomtp:")
    print("  ... " + " ".join(a[lo:hi]))
    print("mtp:")
    print("  ... " + " ".join(b[lo:hi]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
