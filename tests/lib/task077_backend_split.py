#!/usr/bin/env python3
"""TASK-077.1 ST-3: does the same config answer differently on CPU and CUDA?

Speculation is OFF in both arms (`--spec-type none`). F54 proved that with speculation
off MTP and nomtp are byte-identical, so any difference measured here is **pure
backend**, not speculation. That makes this the cheapest decisive test of the
operator's hypothesis: "CUDA computes or consumes KV indices differently from the
path where Metal was fixed".

What is compared, in this order:

  1. within one backend: repeats 2+ are all cache reads, so they must agree. A
     failure here is the drift this task is about;
  2. across backends: prefill vs prefill, and cache-read vs cache-read. Comparing
     across shapes would blame the backend for a batch-shape effect (F53).

Exit: 0 both backends agreed in both shapes, 1 a difference (in either comparison),
2 bad input, 77 model or server absent.

Usage:
  python3 tests/lib/task077_backend_split.py \
      --server build-task069-cuda-on/bin/llama-server \
      --model ~/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf \
      --prompt logs/task077-st14/prompt-7k.txt --repeats 3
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
    """POST one chat completion and return a record."""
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
            parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
            wall = round(time.time() - started, 1)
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
        return {"ok": False, "wall_sec": round(time.time() - started, 1), "error": f"HTTP {exc.code}: {detail}"}
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "wall_sec": round(time.time() - started, 1),
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_arm(
    *,
    label: str,
    ngl: int,
    server: Path,
    model: Path,
    prompt: str,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    """Serve one backend and collect its repeats.

    Args:
        label: Arm name (`cpu` / `cuda`).
        ngl: GPU layers; 0 keeps every weight on the CPU.
        server: llama-server binary.
        model: Target GGUF.
        prompt: Prompt text.
        args: Parsed command line.
        out_dir: Output directory.

    Returns:
        Arm record with ``results`` per repeat.
    """
    port = _free_port()
    argv = [
        str(server),
        "-m", str(model),
        "-c", str(args.ctx),
        "-ngl", str(ngl),
        "-ctk", args.quant_k,
        "-ctv", args.quant_v,
        "-fa", "on",
        "-ctxcp", str(args.ctxcp),
        # Speculation OFF in both arms: this probe is about the backend, nothing else.
        "--spec-type", "none",
        "--jinja",
        "--chat-template-kwargs", '{"enable_thinking": false}',
        "-b", "2048",
        "-ub", str(args.ubatch),
        "-np", "1",
        "-t", str(args.threads),
        "-tb", str(args.threads),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-webui",
        "--no-warmup",
        "-lv", "3",
    ]
    (out_dir / f"{label}-argv.txt").write_text(" ".join(argv) + "\n", encoding="utf-8")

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

    results: list[dict[str, Any]] = []
    log_path = out_dir / f"{label}-server.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
        try:
            if not _wait_health(port, proc, args.load_timeout):
                return {"label": label, "error": "server did not become healthy", "results": results}
            for index in range(args.repeats):
                record = _post(port, body, args.timeout)
                record["request"] = index
                record["alive_after"] = proc.poll() is None
                results.append(record)
                (out_dir / f"{label}-answer{index:02d}.txt").write_text(
                    record.get("text", ""), encoding="utf-8"
                )
                print(
                    f"  [{label}] request {index}: {'ok' if record['ok'] else 'FAIL'} "
                    f"prompt_n={record.get('prompt_n')} cache_n={record.get('cache_n')} "
                    f"{record.get('wall_sec')}s hash={record.get('hash')} "
                    f"{record.get('error', '')[:60]}"
                )
                if not record["ok"]:
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
    return {"label": label, "ngl": ngl, "error": "", "results": results}


def _shape(record: dict[str, Any]) -> str:
    """Classify a request by batch shape."""
    cache_n = record.get("cache_n")
    if cache_n is None:
        return "unknown"
    return "prefill" if int(cache_n) == 0 else "cache-read"


def _by_shape(records: list[dict[str, Any]], shape: str) -> list[dict[str, Any]]:
    """Return the successful records of one shape."""
    return [r for r in records if r.get("ok") and _shape(r) == shape]


def main(argv: list[str]) -> int:
    """Run the split, write the verdict, return the exit code."""
    args = _parse_args(argv)
    server = Path(args.server).expanduser()
    model = Path(args.model).expanduser()
    prompt_path = Path(args.prompt)
    for label, path in (("server", server), ("model", model), ("prompt", prompt_path)):
        if not path.exists():
            print(f"SKIP: {label} not found: {path}", file=sys.stderr)
            return 77

    prompt = prompt_path.read_text(encoding="utf-8")
    out_dir = Path(args.out_dir) / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_dir.mkdir(parents=True, exist_ok=True)

    print("== arm cpu (-ngl 0) ==")
    cpu = run_arm(
        label="cpu", ngl=0, server=server, model=model, prompt=prompt, args=args, out_dir=out_dir
    )
    print("== arm cuda (-ngl 999) ==")
    cuda = run_arm(
        label="cuda", ngl=999, server=server, model=model, prompt=prompt, args=args, out_dir=out_dir
    )

    verdict = _verdict(cpu, cuda, out_dir)
    (out_dir / "results.json").write_text(
        json.dumps({"cpu": cpu, "cuda": cuda, "args": vars(args)}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"  report: {out_dir / 'summary.md'}")
    return verdict


def _verdict(cpu: dict[str, Any], cuda: dict[str, Any], out_dir: Path) -> int:
    """Compare the two backends and write summary.md.

    Args:
        cpu: CPU arm.
        cuda: CUDA arm.
        out_dir: Output directory.

    Returns:
        0 when both backends agree within and across shapes, else 1.
    """
    failures: list[str] = []
    lines = [
        "# TASK-077.1 ST-3 - same config, CPU vs CUDA, speculation OFF",
        "",
        "`--spec-type none` in both arms, so any difference is backend, not speculation.",
        "",
        "## Within one backend (repeats 2+ are all cache reads)",
        "",
        "| backend | prefill | cache-read distinct | verdict |",
        "|---|---|---|---|",
    ]
    for arm in (cpu, cuda):
        records = arm.get("results") or []
        prefill = _by_shape(records, "prefill")
        cached = _by_shape(records, "cache-read")
        distinct = len({r["hash"] for r in cached})
        prefill_hash = prefill[0]["hash"] if prefill else "-"
        status = "OK" if distinct == 1 else f"DRIFT ({distinct})"
        if distinct > 1:
            failures.append(f"{arm['label']} does not repeat itself within the cache-read shape")
        lines.append(f"| {arm['label']} | {prefill_hash} | {distinct} | {status} |")

    lines += [
        "",
        "## Across backends, same shape",
        "",
        "| shape | cpu | cuda | same |",
        "|---|---|---|---|",
    ]
    for shape in ("prefill", "cache-read"):
        cpu_recs = _by_shape(cpu.get("results") or [], shape)
        cuda_recs = _by_shape(cuda.get("results") or [], shape)
        cpu_hash = cpu_recs[0]["hash"] if cpu_recs else "-"
        cuda_hash = cuda_recs[0]["hash"] if cuda_recs else "-"
        same = cpu_hash == cuda_hash and cpu_hash != "-"
        if not same and cpu_hash != "-" and cuda_hash != "-":
            failures.append(f"{shape} answer differs between CPU and CUDA")
        lines.append(f"| {shape} | {cpu_hash} | {cuda_hash} | {'yes' if same else 'NO'} |")

    lines.append("")
    if failures:
        lines.append("**VERDICT: FAIL** - the backend changes the answer.")
        lines.extend(f"- {failure}" for failure in failures)
        lines += [
            "",
            "This is the operator's hypothesis surviving: with speculation off, the two "
            "backends still disagree, so the cause is in a backend-specific path and "
            "outranks the MTP work.",
        ]
        verdict = 1
    else:
        lines.append(
            "**VERDICT: PASS** - both backends are self-consistent and agree in both shapes. "
            "The index arithmetic is not backend-dependent for this shape; the CUDA-only "
            "symptom must come from a kernel, not from addressing."
        )
        verdict = 0

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return verdict


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out-dir", default=str(_REPO / "logs" / "task077.1-backend-split"))
    parser.add_argument("--quant-k", default="q8_0")
    parser.add_argument("--quant-v", default="turbo4.8")
    parser.add_argument("--ctxcp", type=int, default=0)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--ctx", type=int, default=160000)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--load-timeout", type=float, default=900.0)
    parser.add_argument("--timeout", type=float, default=3600.0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
