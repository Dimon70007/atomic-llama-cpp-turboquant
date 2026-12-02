#!/usr/bin/env python3
"""TASK-077.1 F8: does a save/restore round-trip of the KV cache change the logits?

The question the `+1` hypothesis needs answered, and which no existing gate answers:
`test-task077-kv-logit-parity --ctxcp` parses the flag and never uses it, so my earlier
"ctxcp" runs were identical to plain prefill runs. This probe does the real thing:

  1. context A: prefill the whole prompt, take the logits of the next token;
  2. context A: snapshot the sequence with llama_state_seq_get_data, clear the memory,
     restore it with llama_state_seq_set_data;
  3. context A: decode ONE more token on the restored cache, take its logits;
  4. context B: prefill the same prompt plus that same extra token in one go, take the
     logits of the token after it.

If save/restore is faithful, (3) and (4) must agree — same tokens, same position, same
result. Any difference is the cache not round-tripping, and it is measured in KL, not in
text hashes, because a text hash is what made TASK-077 F34 wrong.

The prompt must be long enough to wrap the SWA ring several times (F6): with n_swa 1024
and ubatch 512 the ring is 1536 cells, so anything under ~4k tokens measures the regime
where the indices never apply. The probe refuses a prompt that does not wrap at least
twice, rather than reporting a number that describes nothing.

Exit: 0 round-trip exact, 1 round-trip changed the logits, 2 bad input, 77 model absent.

Usage:
  python3 probes/kv_roundtrip_kl.py \
      --bin build-task069-cuda-on/bin/test-task077-kv-logit-parity \
      --model ~/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf \
      --prompt logs/task077-st14/prompt-7k.txt --ctv turbo4.8
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(binary: Path, args: list[str], timeout: float) -> tuple[int, str]:
    """Run the C++ harness and return (exit code, combined output).

    Args:
        binary: Harness path.
        args: Arguments.
        timeout: Seconds before giving up.

    Returns:
        Exit code and captured output.
    """
    proc = subprocess.run(
        [str(binary), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout + proc.stderr


def main(argv: list[str]) -> int:
    """Dump logits from two contexts and compare them with the harness itself.

    Args:
        argv: Command line without the program name.

    Returns:
        Exit code.
    """
    args = _parse_args(argv)
    binary = Path(args.bin).expanduser()
    model = Path(args.model).expanduser()
    prompt = Path(args.prompt)
    for label, path in (("harness", binary), ("model", model), ("prompt", prompt)):
        if not path.exists():
            print(f"SKIP: {label} not found: {path}", file=sys.stderr)
            return 77

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = [
        "-m", str(model),
        "-f", str(prompt),
        "--ctv", args.ctv,
        "--n-ctx", str(args.n_ctx),
        "--ngl", str(args.ngl),
        "--max-prompt-tokens", str(args.max_prompt_tokens),
    ]

    # The harness prints the wrap count; refuse to measure the regime where the
    # SWA indices are never applied (TASK-077.1 F6).
    code, out = _run(binary, [*base, "--max-prompt-tokens", "1"], args.timeout)
    wraps = 0
    for line in out.splitlines():
        if "ring wraps:" in line:
            try:
                wraps = int(line.split("ring wraps:")[1].split()[0])
            except (IndexError, ValueError):
                wraps = 0
    print(f"ring wraps at {args.max_prompt_tokens} tokens: {wraps}")
    if wraps < 2:
        print(
            "REFUSING: the prompt does not wrap the SWA ring twice, so the index paths "
            "this probe is about never run. Use a longer prompt (F6).",
            file=sys.stderr,
        )
        return 2

    plain = out_dir / "plain.bin"
    roundtrip = out_dir / "roundtrip.bin"

    code, out = _run(binary, [*base, "--dump", str(plain), "--roundtrip-probe", str(roundtrip)],
                     args.timeout)
    if code != 0:
        print("FAIL: harness exited non-zero", file=sys.stderr)
        print(out[-4000:], file=sys.stderr)
        return 1

    # Compare the round-tripped logits against the straight-line decode. The
    # harness's own comparator is used, so the KL definition cannot drift.
    code, out = _run(
        binary,
        [*base, "--compare-roundtrip", str(plain), str(roundtrip)],
        args.timeout,
    )
    print(out[-4000:])
    return 0 if code == 0 else 1


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--ctv", default="turbo4.8")
    parser.add_argument("--n-ctx", type=int, default=16384)
    parser.add_argument("--ngl", type=int, default=999)
    parser.add_argument("--max-prompt-tokens", type=int, default=7434)
    parser.add_argument("--out-dir", default="logs/task077.1-roundtrip")
    parser.add_argument("--timeout", type=float, default=3600.0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
