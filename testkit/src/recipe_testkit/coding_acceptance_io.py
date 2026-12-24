"""Low-level HTTP/SSE, disconnect, needle prompt, and optional CLI helpers for readiness and coding acceptance."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .client import extract_runtime

TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a project file by relative path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files inside a project directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]


def base_url(url: str) -> str:
    clean = url.rstrip("/")
    return clean[:-3] if clean.endswith("/v1") else clean


def http_get(url: str, path: str, timeout: float = 30.0) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(base_url(url) + path, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        return err.code, err.read(1 << 16).decode("utf-8", errors="replace")
    except Exception as err:
        return 0, f"{type(err).__name__}: {err}"


def stream_chat(url: str, model: str, body: dict, timeout: float) -> dict:
    payload = {"model": model, **body, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(
        base_url(url) + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    content: list[str] = []
    reasoning: list[str] = []
    calls_by_idx: dict[int, dict] = {}
    finish: str | None = None
    usage: dict = {}
    spec: dict = {}
    sha: str | None = None
    chunks = 0
    done = False
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if line == "data: [DONE]":
                    done = True
                    break
                if not line.startswith("data:"):
                    continue
                doc = json.loads(line[5:])
                if "error" in doc:
                    return {"ok": False, "status": status, "error": str(doc["error"])}
                if isinstance(doc.get("usage"), dict):
                    usage = doc["usage"]
                if isinstance(doc.get("speculative"), dict):
                    spec = doc["speculative"]
                rt = extract_runtime(doc)
                if rt:
                    sha = rt.get("token_sha256") or rt.get("token_sha") or sha
                for choice in doc.get("choices") or ():
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") or ""
                    rpiece = delta.get("reasoning_content") or ""
                    if piece or rpiece or delta.get("tool_calls"):
                        if first_t is None:
                            first_t = time.perf_counter()
                        chunks += 1
                    if piece:
                        content.append(piece)
                    if rpiece:
                        reasoning.append(rpiece)
                    for tc in delta.get("tool_calls") or ():
                        idx = int(tc.get("index", 0))
                        entry = calls_by_idx.setdefault(
                            idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                        )
                        if tc.get("id"):
                            entry["id"] = str(tc["id"])
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += str(fn["arguments"])
    except urllib.error.HTTPError as err:
        return {"ok": False, "status": err.code, "error": err.read(1 << 16).decode("utf-8", errors="replace")[:200]}
    except Exception as err:
        return {"ok": False, "status": 0, "error": f"{type(err).__name__}: {err}"}

    t1 = time.perf_counter()
    if not done:
        return {"ok": False, "status": status, "error": "stream ended before [DONE]"}
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or chunks)
    details = usage.get("prompt_tokens_details")
    cached_tokens = (
        int(details["cached_tokens"])
        if isinstance(details, dict) and details.get("cached_tokens") is not None
        else None
    )
    ttft_s = max((first_t - t0) if first_t is not None else (t1 - t0), 1e-4)
    gen_s = max((t1 - first_t) if first_t is not None else (t1 - t0), 1e-4)
    decode_tps = round((max(ct - 1, 1)) / gen_s, 2) if ct > 0 else 0.0
    prefill_tps = round(pt / ttft_s, 2) if pt > 0 else 0.0
    ordered_calls = [calls_by_idx[i] for i in sorted(calls_by_idx)]
    return {
        "ok": True,
        "status": status,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": ordered_calls,
        "finish_reason": finish,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cached_tokens": cached_tokens,
        "ttft_s": round(ttft_s, 4),
        "wall_s": round(t1 - t0, 4),
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "token_sha": sha,
        "speculative": spec,
    }


def chat_request(url: str, model: str, body: dict, timeout: float, stream: bool = False) -> dict:
    """Send a chat completion request in streaming or non-streaming mode with a unified result schema."""
    if stream:
        return stream_chat(url, model, body, timeout)
    payload = {"model": model, **body, "stream": False}
    req = urllib.request.Request(
        base_url(url) + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as err:
        return {"ok": False, "status": err.code, "error": err.read(1 << 16).decode("utf-8", errors="replace")[:200]}
    except Exception as err:
        return {"ok": False, "status": 0, "error": f"{type(err).__name__}: {err}"}
    t1 = time.perf_counter()
    if not isinstance(doc, dict) or "error" in doc:
        return {"ok": False, "status": status, "error": str(doc.get("error") if isinstance(doc, dict) else doc)}
    choices = doc.get("choices") or []
    choice = choices[0] if choices else {}
    msg = choice.get("message") or {}
    usage = doc.get("usage") if isinstance(doc.get("usage"), dict) else {}
    spec = doc.get("speculative") if isinstance(doc.get("speculative"), dict) else {}
    rt = extract_runtime(doc)
    details = usage.get("prompt_tokens_details")
    cached_tokens = (
        int(details["cached_tokens"])
        if isinstance(details, dict) and details.get("cached_tokens") is not None
        else None
    )
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    wall_s = max(t1 - t0, 1e-4)
    return {
        "ok": True,
        "status": status,
        "content": str(msg.get("content") or ""),
        "reasoning": str(msg.get("reasoning_content") or ""),
        "tool_calls": list(msg.get("tool_calls") or []),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cached_tokens": cached_tokens,
        "ttft_s": round(wall_s, 4),
        "wall_s": round(wall_s, 4),
        "prefill_tps": round(pt / wall_s, 2) if pt > 0 else 0.0,
        "decode_tps": round(ct / wall_s, 2) if ct > 0 else 0.0,
        "token_sha": rt.get("token_sha256") or rt.get("token_sha"),
        "speculative": spec,
    }


def needle_prompt(tag: str, approx_tokens: int, nonce: str) -> str:
    target_words = max(32, int(approx_tokens * 0.72))
    unit = f"session_{nonce} alpha beta gamma delta epsilon zeta eta theta iota kappa "
    unit_words = len(unit.split())
    half = max(1, (target_words // 2) // unit_words)
    pad_a = unit * half
    pad_b = f"tail_{nonce} lambda mu nu xi omicron pi rho sigma tau upsilon " * half
    return (
        f"Nonce {nonce}. Read the log below carefully.\n{pad_a}\n"
        f"NEEDLE_TOKEN: {tag}\n{pad_b}\n"
        f"Reply with only the exact NEEDLE_TOKEN value ({tag[:4]}...) and nothing else."
    )


def disconnect_probe(url: str, model: str, prompt: str, disconnect_after_s: float) -> bool:
    parsed = urllib.parse.urlparse(base_url(url))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=15)
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode()
    sent = False
    try:
        conn.putrequest("POST", f"{prefix}/v1/chat/completions")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        sent = True
        time.sleep(disconnect_after_s)
    except OSError:
        return False
    finally:
        conn.close()
    if not sent:
        return False
    status, _ = http_get(url, "/health", timeout=15.0)
    if status != 200:
        status, _ = http_get(url, "/healthz", timeout=15.0)
    return status == 200


def run_opencode_probe(url: str, model: str, timeout: float) -> dict:
    binary = shutil.which("opencode")
    if not binary:
        return {"ran": False, "status": "skipped", "reason": "opencode CLI not found on PATH"}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cfg_path = work / "opencode.json"
        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "autoupdate": False,
            "model": f"acceptance/{model}",
            "small_model": f"acceptance/{model}",
            "provider": {
                "acceptance": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Acceptance Target",
                    "options": {"baseURL": base_url(url) + "/v1", "apiKey": "local", "timeout": int(timeout * 1000)},
                    "models": {model: {"name": model, "tool_call": True, "reasoning": True}},
                }
            },
        }
        cfg_path.write_text(json.dumps(cfg, indent=1) + "\n")
        subprocess.run(["git", "-C", str(work), "init", "-q"], check=False)
        env = {**os.environ, "OPENCODE_CONFIG": str(cfg_path)}
        cmd = [
            binary,
            "run",
            "--standalone",
            "--auto",
            "--archived",
            "--format",
            "json",
            "--model",
            f"acceptance/{model}",
            "Use write tool to create hello.txt containing ACCEPTANCE-OK, then confirm.",
        ]
        try:
            proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=timeout)
        except Exception as err:
            return {"ran": True, "status": "failed", "reason": f"{type(err).__name__}: {err}"}
        tool_events = sum(
            1 for line in proc.stdout.splitlines() if '"type":"tool_use"' in line or '"type": "tool_use"' in line
        )
        created = (work / "hello.txt").is_file() and "ACCEPTANCE-OK" in (work / "hello.txt").read_text()
        ok = proc.returncode == 0 and tool_events >= 1 and created
        return {
            "ran": True,
            "status": "passed" if ok else "failed",
            "returncode": proc.returncode,
            "tool_events": tool_events,
            "file_created": created,
        }
