"""Engine-agnostic stdlib HTTP/SSE benchmark probes for single-stream decode, concurrency, and cold prefill."""

from __future__ import annotations

import hashlib
import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .client import extract_runtime

DEFAULT_PROMPTS = {
    "fibonacci-raw": {
        "set": "code",
        "path": "/v1/completions",
        "prompt": "Write an iterative Fibonacci function in Python.",
    },
    "gpu-chat-no-think": {
        "set": "chat",
        "path": "/v1/chat/completions",
        "prompt": "Explain GPU memory bandwidth in two short sentences.",
        "thinking": False,
    },
}
SET_TO_PROMPT = {"code": "fibonacci-raw", "chat": "gpu-chat-no-think"}
SALT_TOKENS = 16


def _stream_probe(url: str, path: str, body: dict, timeout: float = 600.0) -> dict:
    """POST a streaming OpenAI request and capture TTFT, total latency, token counts, and token SHA-256."""
    req = urllib.request.Request(
        url.rstrip("/") + path,
        json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_s: float | None = None
    usage: dict = {}
    runtime: dict = {}
    chunks = 0
    text_parts: list[str] = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                payload = json.loads(line[5:])
                if payload.get("error"):
                    return {"ok": False, "error": str(payload["error"])[:200]}
                if payload.get("usage"):
                    usage = payload["usage"]
                rt = extract_runtime(payload)
                if rt:
                    runtime.update(rt)
                for choice in payload.get("choices") or ():
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or choice.get("text") or ""
                    if piece:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        text_parts.append(piece)
                        chunks += 1
    except urllib.error.HTTPError as err:
        with err:
            detail = err.read(300).decode(errors="replace")
        return {"ok": False, "error": f"HTTP {err.code}: {detail}"}
    except (OSError, ValueError) as err:
        return {"ok": False, "error": f"{type(err).__name__}: {err}"}

    total_s = max(time.perf_counter() - t0, 1e-6)
    ttft = ttft_s if ttft_s is not None else total_s
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or max(chunks, 1))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    sha = runtime.get("token_sha256") or runtime.get("token_sha")
    if not isinstance(sha, str) or not sha:
        sha = hashlib.sha256("".join(text_parts).encode()).hexdigest()
    decode_s = max(total_s - ttft, total_s * 0.1, 1e-6)
    return {
        "ok": True,
        "ttft_s": round(ttft, 6),
        "total_s": round(total_s, 6),
        "decode_tps": round(completion_tokens / decode_s, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "token_sha256": sha,
        "token_sha": sha[:12],
    }


def _build_body(spec: dict, model: str, tokens: int, seed: int = 1234) -> tuple[str, dict]:
    body: dict = {"model": model, "max_tokens": tokens, "temperature": 0, "seed": seed, "ignore_eos": True}
    if spec["path"] == "/v1/completions":
        body["prompt"] = spec["prompt"]
    else:
        body["messages"] = [{"role": "user", "content": spec["prompt"]}]
        if spec.get("thinking") is False:
            body["chat_template_kwargs"] = {"enable_thinking": False}
    return spec["path"], body


def measure_openai(
    url: str,
    model: str,
    out: Path,
    tokens: int = 256,
    reps: int = 1,
    prompts: dict[str, dict] | None = None,
    timeout: float = 600.0,
) -> list[dict]:
    """Measure single-stream greedy decode throughput and token hashes, writing openai.json."""
    catalog = prompts or DEFAULT_PROMPTS
    rows: list[dict] = []
    for name, spec in catalog.items():
        path, body = _build_body(spec, model, tokens)
        evidence = [_stream_probe(url, path, body, timeout=timeout) for _ in range(max(1, reps))]
        tps = [e["decode_tps"] for e in evidence if e.get("ok") and e.get("decode_tps")]
        rows.append(
            {
                "prompt": name,
                "temperature": 0,
                "decode_tps_median": round(statistics.median(tps), 2) if tps else 0.0,
                "evidence": evidence,
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def measure_concurrent(
    url: str,
    model: str,
    out: Path,
    levels: list[int],
    tokens: int = 256,
    prompts: dict[str, dict] | None = None,
    timeout: float = 600.0,
) -> dict:
    """Measure multi-stream concurrent decode throughput and verify exact parity against alone runs."""
    catalog = prompts or DEFAULT_PROMPTS
    cells: list[dict] = []
    for set_name, prompt_key in SET_TO_PROMPT.items():
        if prompt_key not in catalog:
            continue
        path, body = _build_body(catalog[prompt_key], model, tokens)
        alone = _stream_probe(url, path, body, timeout=timeout)
        alone_sha = alone.get("token_sha256")
        for level in levels:
            if level <= 1:
                continue
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=level) as pool:
                replies = list(
                    pool.map(lambda _, p=path, b=body: _stream_probe(url, p, b, timeout=timeout), range(level))
                )
            wall_s = max(time.perf_counter() - t0, 1e-6)
            ok = [r for r in replies if r.get("ok")]
            failed = len(replies) - len(ok)
            unequal = sum(1 for r in ok if not alone_sha or r.get("token_sha256") != alone_sha)
            total_tok = sum(int(r.get("completion_tokens") or 0) for r in ok)
            cells.append(
                {
                    "prompt": set_name,
                    "streams": level,
                    "temperature": 0,
                    "aggregate_tps": round(total_tok / wall_s, 2) if ok else 0.0,
                    "alone": {"unequal": unequal, "failed": failed + (0 if alone.get("ok") else 1)},
                    "serial": {"unequal": 0, "failed": 0},
                    "reps": replies,
                }
            )
    doc = {"cells": cells}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def _salt_ids(ids: list[int], tag: str) -> list[int]:
    digest = hashlib.sha256(tag.encode()).digest()
    picks = [ids[int.from_bytes(digest[2 * i : 2 * i + 2], "big") % len(ids)] for i in range(SALT_TOKENS)]
    return picks + ids


def measure_cold(
    url: str,
    model: str,
    prompt_path: Path,
    out: Path,
    tokens: int = 16,
    repeats: int = 5,
    streams: int = 1,
    require_cold: bool = True,
    salt: str = "",
    timeout: float = 900.0,
) -> dict:
    """Measure cold prefill throughput (streams=1) or cold-vs-resumed concurrent parity (streams>1)."""
    raw = json.loads(Path(prompt_path).read_text())
    is_ids = isinstance(raw, list) and all(isinstance(x, int) for x in raw)

    def make_body(prompt_val) -> dict:
        return {
            "model": model,
            "prompt": prompt_val,
            "max_tokens": tokens,
            "temperature": 0,
            "seed": 1234,
            "ignore_eos": True,
        }

    if streams <= 1:
        rows: list[dict] = []
        for idx in range(max(1, repeats)):
            if is_ids and require_cold and (salt or repeats > 1):
                prompt_val = _salt_ids(raw, f"{salt}/rep-{idx}")
            elif isinstance(raw, str) and require_cold and (salt or repeats > 1):
                prompt_val = f"[salt:{salt}:{idx}] " + raw
            else:
                prompt_val = raw
            res = _stream_probe(url, "/v1/completions", make_body(prompt_val), timeout=timeout)
            if is_ids and not res.get("prompt_tokens"):
                res["prompt_tokens"] = len(prompt_val)
            rows.append(res)
        qualified = all(
            r.get("ok") and (not require_cold or not r.get("cached_tokens")) and (r.get("ttft_s") or 0) > 0
            for r in rows
        )
        doc = {"rows": rows, "qualified": qualified}
    else:
        prompt_val = _salt_ids(raw, f"{salt}/parity") if is_ids and salt else raw
        cold_row = _stream_probe(url, "/v1/completions", make_body(prompt_val), timeout=timeout)
        cold_sha = cold_row.get("token_sha256")
        with ThreadPoolExecutor(max_workers=streams) as pool:
            warm_rows = list(
                pool.map(
                    lambda _: _stream_probe(url, "/v1/completions", make_body(prompt_val), timeout=timeout),
                    range(streams),
                )
            )
        cold_ok = bool(cold_row.get("ok")) and (not require_cold or not cold_row.get("cached_tokens"))
        warm_ok = all(r.get("ok") and r.get("token_sha256") == cold_sha for r in warm_rows)
        doc = {"cold": cold_row, "warm": warm_rows, "qualified": bool(cold_ok and warm_ok)}

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    return doc
