#!/usr/bin/env python3
"""TASK-077 ST-14 RED gate: a second request must not abort the server.

F45 recorded that with product flags a long prompt makes request 2 die in the SWA
rollback path:

  W can_seq_rm: cannot remove from pos 0 for seq 0: SWA cache starts at 5688
  common/common.cpp:1596: failed to remove sequence 0 with p0=0, p1=-1
  ggml_abort

The probe that "cleared" F45 on 2026-12-02 used a 512-token fixture, where the SWA
window never rotates, so it could not have reproduced the abort. This gate uses a
prompt longer than the window on purpose: the window is 1024 tokens for
gemma-4-26B, and the original failure appeared at a 5688-token prefix.

What it asserts, in order:

  1. the server survives every request (no abort, no 5xx);
  2. within one shape the answer is identical (the determinism part);
  3. prefill and cache-read are reported separately, never conflated: they are
     different batch shapes and TASK-077 F50/ST-16 owns that difference.

Exit: 0 the server survived and repeats agreed, 1 abort/drift, 2 bad input,
77 model or server absent.

Usage:
  python3 tests/lib/task077_swa_second_request.py \
      --server build-task069-cuda-on/bin/llama-server \
      --model ~/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf \
      --prompt <file> --out-dir logs/task077-st14

  # the original failure shape (product flags, turbo4.8, ctxcp 32):
  ... --v-type turbo4.8 --ctxcp 32 --ubatch 512
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Final

_REPO: Final[Path] = Path(__file__).resolve().parents[2]

# Product serving flags, from configs/gemma4_26b_a4b_mtp_cuda*.yaml. Kept here as
# literals so the gate describes the shipping shape, not a test-only shape.
_PRODUCT_CONTEXT: Final[int] = 160000
_PRODUCT_BATCH: Final[int] = 2048
_PRODUCT_THREADS: Final[int] = 16


def _free_port() -> int:
    """Return an unused loopback port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_health(port: int, proc: subprocess.Popen, timeout: float) -> bool:
    """Wait until the server answers /health, or the process dies."""
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    return False


def _post(port: int, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    """POST one chat completion and return a result record.

    Args:
        port: Server port.
        body: Request body.
        timeout: Client timeout in seconds.

    Returns:
        Mapping with ``ok``, ``text``, ``hash``, ``error`` and timing fields.
    """
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            wall = round(time.time() - started, 1)
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                # An abort mid-stream can leave a truncated body; that is a failure,
                # not a reason to raise.
                return {
                    "ok": False,
                    "wall_sec": wall,
                    "error": f"unparseable body: {raw[:200]!r}",
                }
            choice = (parsed.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            text = str(message.get("content") or "")
            timings = parsed.get("timings") or {}
            return {
                "ok": True,
                "wall_sec": wall,
                "text": text,
                "hash": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                "finish_reason": choice.get("finish_reason"),
                "prompt_n": timings.get("prompt_n"),
                "cache_n": timings.get("cache_n"),
                "predicted_n": timings.get("predicted_n"),
                "error": "",
            }
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        return {
            "ok": False,
            "wall_sec": round(time.time() - started, 1),
            "error": f"HTTP {exc.code}: {detail}",
        }
    except Exception as exc:  # noqa: BLE001 - the abort closes the socket in ways urllib reports variously
        return {
            "ok": False,
            "wall_sec": round(time.time() - started, 1),
            "error": f"{type(exc).__name__}: {exc}",
        }


def main(argv: list[str]) -> int:
    """Run the gate.

    Args:
        argv: Command line without the program name.

    Returns:
        Exit code.
    """
    args = _parse_args(argv)
    server = Path(args.server)
    model = Path(args.model).expanduser()
    prompt_path = Path(args.prompt)
    for label, path in (("server", server), ("model", model), ("prompt", prompt_path)):
        if not path.exists():
            print(f"SKIP: {label} not found: {path}", file=sys.stderr)
            return 77

    prompt = prompt_path.read_text(encoding="utf-8")
    out_dir = Path(args.out_dir) / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_dir.mkdir(parents=True, exist_ok=True)

    port = _free_port()
    argv_server = [
        str(server),
        "-m", str(model),
        "-c", str(args.ctx if args.ctx else _PRODUCT_CONTEXT),
        "-ngl", "999",
        "-ctk", "q8_0",
        "-ctv", args.v_type,
        "-fa", "on",
        "-ctxcp", str(args.ctxcp),
        "--jinja",
        "--chat-template-kwargs", '{"enable_thinking": false}',
        "-b", str(_PRODUCT_BATCH),
        "-ub", str(args.ubatch),
        "-np", "1",
        "-t", str(_PRODUCT_THREADS),
        "-tb", str(_PRODUCT_THREADS),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-webui",
        "--no-warmup",
        "-lv", "3",
    ]
    (out_dir / "argv.txt").write_text(" ".join(argv_server) + "\n", encoding="utf-8")

    body = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "top_k": 1,
        "top_p": 1.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    (out_dir / "request.json").write_text(
        json.dumps({**body, "messages": ["<prompt elided>"]}, indent=2) + "\n", encoding="utf-8"
    )

    log_path = out_dir / "server.log"
    results: list[dict[str, Any]] = []
    exit_code = 1
    with log_path.open("wb") as log:
        proc = subprocess.Popen(argv_server, stdout=log, stderr=subprocess.STDOUT)
        try:
            if not _wait_health(port, proc, args.load_timeout):
                print("FAIL: server did not become healthy", file=sys.stderr)
                return 1
            for index in range(args.repeats):
                record = _post(port, body, args.timeout)
                record["request"] = index
                # "alive" is read after the request, so an abort during the
                # response shows up here rather than as a client timeout alone.
                record["alive_after"] = proc.poll() is None
                results.append(record)
                status = "ok" if record["ok"] else "FAIL"
                print(
                    f"  request {index}: {status} "
                    f"prompt_n={record.get('prompt_n')} cache_n={record.get('cache_n')} "
                    f"hash={record.get('hash')} {record.get('error', '')[:80]}"
                )
                if not record["ok"] or not record["alive_after"]:
                    break
            exit_code = _verdict(results, out_dir)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
    return exit_code


def _verdict(results: list[dict[str, Any]], out_dir: Path) -> int:
    """Write the summary and return the exit code.

    Args:
        results: Per-request records.
        out_dir: Where the summary goes.

    Returns:
        0 when the server survived and repeats of one shape agreed, else 1.
    """
    alive = [r for r in results if r.get("alive_after")]
    failed = [r for r in results if not r["ok"]]
    # Shape split: request 0 is a full prefill (cache_n == 0), the rest read the cache.
    prefill = [r for r in results if r.get("ok") and r.get("cache_n") == 0]
    cached = [r for r in results if r.get("ok") and (r.get("cache_n") or 0) > 0]
    prefill_hashes = sorted({r["hash"] for r in prefill})
    cached_hashes = sorted({r["hash"] for r in cached})

    lines = [
        "# TASK-077 ST-14 - second request must not abort (F45)",
        "",
        f"requests: {len(results)}  server alive after all: {len(alive) == len(results)}",
        f"prefill hashes: {prefill_hashes or '-'}",
        f"cached hashes:  {cached_hashes or '-'}",
        "",
        "| # | ok | alive | prompt_n | cache_n | hash | error |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['request']} | {'yes' if r['ok'] else 'NO'} | "
            f"{'yes' if r.get('alive_after') else 'NO'} | "
            f"{r.get('prompt_n', '-')} | {r.get('cache_n', '-')} | "
            f"{r.get('hash', '-')} | {(r.get('error') or '')[:60]} |"
        )
    lines.append("")

    if failed:
        lines.append(f"**VERDICT: FAIL** - {len(failed)} request(s) failed; F45 still live.")
        verdict = 1
    elif len(cached_hashes) > 1:
        lines.append(
            "**VERDICT: FAIL** - repeated cache-read requests disagree, so the server is "
            "not deterministic within one shape."
        )
        verdict = 1
    elif len(prefill_hashes) == 1 and len(cached_hashes) == 1 and prefill_hashes != cached_hashes:
        lines.append(
            "**VERDICT: PASS for ST-14** - the server survived every request and repeats "
            "agree. Prefill differs from cache-read; that is the separate batch-shape "
            "question (F50/ST-16), reported here and not counted against this gate."
        )
        verdict = 0
    else:
        lines.append("**VERDICT: PASS** - survived, and every repeat agreed.")
        verdict = 0

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"  report: {out_dir / 'summary.md'}")
    return verdict


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command line arguments.

    Args:
        argv: Arguments without the program name.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out-dir", default=str(_REPO / "logs" / "task077-st14"))
    parser.add_argument("--v-type", default="turbo4.8")
    parser.add_argument("--ctxcp", type=int, default=32)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--ctx", type=int, default=0, help="0 = product context (160000)")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--load-timeout", type=float, default=900.0)
    parser.add_argument("--timeout", type=float, default=1800.0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
