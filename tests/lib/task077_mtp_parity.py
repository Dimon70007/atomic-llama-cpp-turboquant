#!/usr/bin/env python3
"""TASK-077: MTP vs nomtp answer parity on the product Gemma-4-26B profiles.

Goal (operator, 2026-12-02): the nomtp answer is the reference and must stay high
quality; the MTP answer must be very close to it, with no degradation. Measured on
the same prompt, same greedy decode, each arm on its own freshly started server.

Why both arms get a fresh server: TASK-073.1.5 measured that the first request in a
process differs from later ones (a cache hit decodes a differently shaped batch).
Comparing arm A's request 0 against arm B's request 2 would compare two shapes and
call the difference "MTP". Each arm here runs repeats on one server, and the gate
reads the repeat-0 pair and the steady-state pair separately.

Arms (from the operator profiles, not invented here):
  mtp    : model_draft + spec_type draft-mtp + spec_draft_n_max + spec_draft_p_min
  nomtp  : the same host/model/KV knobs, with no draft and no spec_*

Similarity metrics, all pure text (no rubric, no reference answer):
  * exact      - byte equality;
  * ratio      - difflib similarity over the two answer strings;
  * token_jacc   - Jaccard over word tokens, insensitive to punctuation;
  * prefix     - length of the common prefix as a share of the shorter answer;
  * lcp_frac   - same, on characters.

Exit: 0 both arms ran and parity met the threshold, 1 parity or determinism
failed, 2 bad input, 77 model missing.

Usage:
  python3 tests/lib/task077_mtp_parity.py \
      --server build-task069-cuda-on/bin/llama-server \
      --model ~/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf \
      --draft ~/models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
      --prompt logs/task077-parity/prompt.txt --repeats 3
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Final

_REPO: Final[Path] = Path(__file__).resolve().parents[2]
_WORDS: Final[re.Pattern[str]] = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)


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


def _word_set(text: str) -> set[str]:
    """Return the set of word tokens, lowercased."""
    return {w.lower() for w in _WORDS.findall(text)}


def _common_prefix_len(a: str, b: str) -> int:
    """Length of the common prefix of two strings."""
    limit = min(len(a), len(b))
    index = 0
    while index < limit and a[index] == b[index]:
        index += 1
    return index


def similarity(a: str, b: str) -> dict[str, float]:
    """Compare two answer texts.

    Args:
        a: Reference text (nomtp).
        b: Candidate text (mtp).

    Returns:
        Mapping of metric name to value; all in 0..1 except the lengths.
    """
    if not a and not b:
        return {"exact": 1.0, "ratio": 1.0, "token_jacc": 1.0, "prefix": 1.0, "lcp_frac": 1.0}
    wa, wb = _word_set(a), _word_set(b)
    union = wa | wb
    shorter = max(1, min(len(a), len(b)))
    return {
        "exact": 1.0 if a == b else 0.0,
        "ratio": difflib.SequenceMatcher(None, a, b).ratio(),
        "token_jacc": len(wa & wb) / len(union) if union else 1.0,
        "prefix": _common_prefix_len(a, b) / shorter,
        "lcp_frac": _common_prefix_len(a, b) / shorter,
    }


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
            reasoning = str(message.get("reasoning_content") or "")
            timings = parsed.get("timings") or {}
            return {
                "ok": True,
                "wall_sec": wall,
                "text": text,
                "reasoning": reasoning,
                "hash": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                "finish_reason": choice.get("finish_reason"),
                "prompt_n": timings.get("prompt_n"),
                "cache_n": timings.get("cache_n"),
                "predicted_n": timings.get("predicted_n"),
                "draft_n": timings.get("draft_n"),
                "draft_n_accepted": timings.get("draft_n_accepted"),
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
    server: Path,
    model: Path,
    draft: Path | None,
    prompt: str,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    """Serve one arm and collect its repeats.

    Args:
        label: Arm name, used in file names.
        server: llama-server binary.
        model: Target GGUF.
        draft: Draft GGUF for the MTP arm, ``None`` for nomtp.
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
    ]
    if draft is not None:
        argv += [
            "--model-draft", str(draft),
            "--spec-type", args.spec_type,
            "--spec-draft-n-max", str(args.spec_n_max),
            "--spec-draft-p-min", str(args.spec_p_min),
        ]
    argv += [
        "-c", str(args.ctx),
        "-ngl", "999",
        "-ctk", args.quant_k,
        "-ctv", args.quant_v,
        "-fa", "on",
        "-ctxcp", str(args.ctxcp),
        "--jinja",
        "--chat-template-kwargs", '{"enable_thinking": false}',
        "-b", "2048",
        "-ub", str(args.ubatch),
        "-np", "1",
        "-t", "16",
        "-tb", "16",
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
                    f"  [{label}] request {index}: "
                    f"{'ok' if record['ok'] else 'FAIL'} "
                    f"predicted={record.get('predicted_n')} "
                    f"draft={record.get('draft_n')} "
                    f"hash={record.get('hash')} {record.get('error', '')[:70]}"
                )
                if not record["ok"]:
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
    return {"label": label, "error": "", "results": results}


def _pick(results: list[dict[str, Any]], request: int) -> str:
    """Return the answer text of one request, or an empty string.

    Args:
        results: Arm results.
        request: Request index.

    Returns:
        Answer text, or empty when that request failed or is absent.
    """
    for record in results:
        if record.get("request") == request and record.get("ok"):
            return str(record.get("text") or "")
    return ""


def main(argv: list[str]) -> int:
    """Run the A/B and write the verdict.

    Args:
        argv: Command line without the program name.

    Returns:
        Exit code.
    """
    args = _parse_args(argv)
    server = Path(args.server).expanduser()
    model = Path(args.model).expanduser()
    draft = Path(args.draft).expanduser() if args.draft else None
    prompt_path = Path(args.prompt)
    for label, path in (("server", server), ("model", model), ("prompt", prompt_path)):
        if not path.exists():
            print(f"SKIP: {label} not found: {path}", file=sys.stderr)
            return 77
    if draft is not None and not draft.exists():
        print(f"SKIP: draft not found: {draft}", file=sys.stderr)
        return 77

    prompt = prompt_path.read_text(encoding="utf-8")
    out_dir = Path(args.out_dir) / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    print("== arm nomtp (reference) ==")
    nomtp = run_arm(
        label="nomtp", server=server, model=model, draft=None,
        prompt=prompt, args=args, out_dir=out_dir,
    )
    print("== arm mtp ==")
    mtp = run_arm(
        label="mtp", server=server, model=model, draft=draft,
        prompt=prompt, args=args, out_dir=out_dir,
    )

    verdict = _verdict(nomtp, mtp, args, out_dir)
    (out_dir / "results.json").write_text(
        json.dumps({"nomtp": nomtp, "mtp": mtp, "args": vars(args)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"  report: {out_dir / 'summary.md'}")
    return verdict


def _verdict(nomtp: dict[str, Any], mtp: dict[str, Any], args: argparse.Namespace, out_dir: Path) -> int:
    """Compare the arms, write summary.md, return the exit code.

    Args:
        nomtp: nomtp arm record.
        mtp: mtp arm record.
        args: Parsed command line.
        out_dir: Output directory.

    Returns:
        0 when both arms ran, each was internally deterministic and parity passed.
    """
    n_res = nomtp.get("results") or []
    m_res = mtp.get("results") or []
    failures: list[str] = []

    # Determinism within one shape: repeats 1..N all read the cache, so they must be equal.
    def _stable(records: list[dict[str, Any]]) -> bool:
        cached = [r["hash"] for r in records if r.get("ok") and (r.get("cache_n") or 0) > 0]
        return len(set(cached)) <= 1

    nomtp_stable = _stable(n_res)
    mtp_stable = _stable(m_res)
    if not nomtp_stable:
        failures.append("nomtp repeats disagree within one shape - the reference itself is unstable")
    if not mtp_stable:
        failures.append("mtp repeats disagree within one shape")

    # Compare like with like: request 0 is a full prefill in both arms.
    ref = _pick(n_res, 0)
    cand = _pick(m_res, 0)
    sim0 = similarity(ref, cand)
    # Steady state: the last successful request of each arm (cache read in both).
    ref_last = str(n_res[-1].get("text") or "") if n_res and n_res[-1].get("ok") else ""
    cand_last = str(m_res[-1].get("text") or "") if m_res and m_res[-1].get("ok") else ""
    sim_last = similarity(ref_last, cand_last)

    if not ref or not cand:
        failures.append("one arm produced no answer, so parity cannot be measured")

    if sim0["ratio"] < args.min_ratio:
        failures.append(
            f"prefill pair similarity {sim0['ratio']:.4f} below the threshold {args.min_ratio}"
        )

    lines = [
        "# MTP vs nomtp answer parity (product Gemma-4-26B pair)",
        "",
        f"model: `{args.model}`",
        f"draft: `{args.draft or '-'}`  spec: `{args.spec_type}` n_max={args.spec_n_max} "
        f"p_min={args.spec_p_min}",
        f"decode: greedy (temp 0, top_k 1, seed 42), thinking off, max_tokens {args.max_tokens}, "
        f"{args.repeats} repeats per arm on a fresh server",
        "",
        "## Determinism",
        "",
        f"- nomtp stable within one shape: **{'yes' if nomtp_stable else 'NO'}**",
        f"- mtp stable within one shape: **{'yes' if mtp_stable else 'NO'}**",
        "",
        "## Parity",
        "",
        "| pair | exact | ratio | token Jaccard | common prefix |",
        "|---|---|---|---|---|",
        f"| request 0 (full prefill, both arms) | {sim0['exact']:.0f} | {sim0['ratio']:.4f} | "
        f"{sim0['token_jacc']:.4f} | {sim0['prefix']:.4f} |",
        f"| last request (cache read, both arms) | {sim_last['exact']:.0f} | {sim_last['ratio']:.4f} | "
        f"{sim_last['token_jacc']:.4f} | {sim_last['prefix']:.4f} |",
        "",
        "## Speed (MTP is only worth having if it is faster)",
        "",
        "| arm | predicted tokens | draft | accepted | wall sec (median of repeats) |",
        "|---|---|---|---|---|",
    ]
    for arm in (nomtp, mtp):
        recs = [r for r in (arm.get("results") or []) if r.get("ok")]
        if not recs:
            lines.append(f"| {arm['label']} | - | - | - | - |")
            continue
        walls = sorted(float(r.get("wall_sec") or 0) for r in recs)
        median = walls[len(walls) // 2]
        last = recs[-1]
        lines.append(
            f"| {arm['label']} | {last.get('predicted_n')} | {last.get('draft_n')} | "
            f"{last.get('draft_n_accepted')} | {median} |"
        )

    lines.append("")
    if failures:
        lines.append("**VERDICT: FAIL**")
        lines.extend(f"- {failure}" for failure in failures)
        verdict = 1
    else:
        lines.append(
            f"**VERDICT: PASS** - both arms deterministic, prefill-pair similarity "
            f"{sim0['ratio']:.4f} >= {args.min_ratio}."
        )
        verdict = 0

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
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
    parser.add_argument("--draft", default="")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out-dir", default=str(_REPO / "logs" / "task077-parity"))
    # Profile values from configs/gemma4_26b_a4b_mtp_cuda.yaml.
    parser.add_argument("--spec-type", default="draft-mtp")
    parser.add_argument("--spec-n-max", default="2")
    parser.add_argument("--spec-p-min", default="0.71")
    parser.add_argument("--quant-k", default="q8_0")
    parser.add_argument("--quant-v", default="turbo4.8")
    parser.add_argument("--ctxcp", type=int, default=32)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--ctx", type=int, default=160000)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--min-ratio", type=float, default=0.90)
    parser.add_argument("--load-timeout", type=float, default=900.0)
    parser.add_argument("--timeout", type=float, default=1800.0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
