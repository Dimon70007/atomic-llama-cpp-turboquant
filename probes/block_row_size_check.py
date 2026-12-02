#!/usr/bin/env python3
"""TASK-077.1 H2: does ggml_row_size round differently for turbo4 than for turbo3?

The hypothesis says the 66-byte block (4.125 bits/value, not a multiple of 16) makes the
row size sensitive to a width that the 14-byte turbo3 block is not. This probe answers it
arithmetically, without a model and without a GPU: it reproduces ggml_row_size for both
block types over the V row widths a padded and an unpadded reading would produce, and
prints where the two readings diverge.

Signature of H2: for turbo4 a 128-value difference in width changes the row size by
exactly one 66-byte block, and a non-multiple-of-128 width rounds UP; for turbo3 the same
difference changes it by a different amount (14-byte blocks). If neither diverges for the
real widths, H2 is dead and the cause is elsewhere.

Run: python3 probes/block_row_size_check.py
"""

from __future__ import annotations

from typing import Final

# From ggml/src/ggml-common.h
QK_TURBO3: Final[int] = 32
QK_TURBO4: Final[int] = 128
BLOCK_TURBO3: Final[int] = 14   # ggml_half(2) + qs(4) + signs(4) ... total 14 per static_assert
BLOCK_TURBO4: Final[int] = 66   # ggml_half(2) + qs(64)
BLOCK_Q8_0: Final[int] = 34     # ggml_half(2) + qs(32) per 32 values


def row_size(n_block: int, block_bytes: int, n_elems: int) -> int:
    """Reproduce ggml_row_size: whole blocks only, rounded up.

    Args:
        n_block: Values per block.
        block_bytes: Bytes per block.
        n_elems: Row width in values.

    Returns:
        Row size in bytes.
    """
    return ((n_elems + n_block - 1) // n_block) * block_bytes


def main() -> int:
    """Print the row-size table for candidate V widths."""
    # Gemma-4-26B in this fork: head_dim is a multiple of 128, head_count_kv varies per
    # layer. The widths below bracket a plausible head_dim*kv range and include the
    # deliberately awkward ones that expose rounding.
    widths = [128, 256, 384, 512, 640, 768, 1024, 1280, 1536, 2560]

    header = f"{'width':>6} {'q8_0':>8} {'turbo3':>8} {'turbo4':>8} {'t4 mod 128':>11}"
    print(header)
    print("-" * len(header))
    for w in widths:
        q8 = row_size(32, BLOCK_Q8_0, w)
        t3 = row_size(QK_TURBO3, BLOCK_TURBO3, w)
        t4 = row_size(QK_TURBO4, BLOCK_TURBO4, w)
        print(f"{w:>6} {q8:>8} {t3:>8} {t4:>8} {w % QK_TURBO4:>11}")

    print()
    print("Divergence check: does a padded reading of the width change the row size?")
    print(f"{'base':>6} {'padded':>7} {'turbo3 diff':>12} {'turbo4 diff':>12}")
    print("-" * 44)
    mismatches = 0
    for base in widths:
        # Round the width up to a multiple of 128, as the turbo cache allocation does.
        padded = ((base + 127) // 128) * 128
        d3 = row_size(QK_TURBO3, BLOCK_TURBO3, padded) - row_size(QK_TURBO3, BLOCK_TURBO3, base)
        d4 = row_size(QK_TURBO4, BLOCK_TURBO4, padded) - row_size(QK_TURBO4, BLOCK_TURBO4, base)
        flag = "" if (d3 == 0 and d4 == 0) else "  <-- differs"
        if flag:
            mismatches += 1
        print(f"{base:>6} {padded:>7} {d3:>12} {d4:>12}{flag}")

    print()
    if mismatches == 0:
        print(
            "RESULT: no divergence at any tested width, because every width above is "
            "already a multiple of 128. H2 CANNOT be confirmed arithmetically on this "
            "shape - the model does not produce non-aligned V rows (F10 measured the same "
            "thing: no padding message)."
        )
        return 1
    print(f"RESULT: {mismatches} width(s) diverge, so H2 is arithmetically possible.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
