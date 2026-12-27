"""Engine-agnostic OpenAI-compatible HTTP/SSE client reducing replies to gate evidence."""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field

SHA = re.compile(r"[0-9a-f]{12}")
SHA256 = re.compile(r"[0-9a-f]{64}")
RUNTIME_KEYS = ("subframe", "recipe_kit", "rk", "runtime", "x_runtime", "metadata")


def extract_runtime(doc: dict) -> dict:
    """Extract token-hash metadata from standard extension dicts or top-level response keys."""
    if not isinstance(doc, dict):
        return {}
    for key in RUNTIME_KEYS:
        val = doc.get(key)
        if isinstance(val, dict) and ("token_sha256" in val or "token_sha" in val):
            return val
    if "token_sha256" in doc or "token_sha" in doc:
        return {"token_sha256": doc.get("token_sha256"), "token_sha": doc.get("token_sha")}
    return {}


@dataclass
class Reply:
    status: int
    error: str | None = None
    sha: str | None = None
    sha256: str | None = None
    tokens: int | None = None
    prompt_tokens: int | None = None
    text: str = ""
    finish: str | None = None
    tool_calls: list = field(default_factory=list)
    cached_tokens: int | None = None

    def token_hash(self) -> str | None:
        """Full SHA-256 token hash if present, else 12-hex prefix; None for non-evidence replies."""
        if self.error or not self.tokens:
            return None
        return self.sha256 or self.sha

    def matches(self, expected: str) -> bool | None:
        """Whether the reply tokens match expected (12 or 64 lowercase hex); None if no hash present."""
        got = self.token_hash()
        if got is None or (len(expected) == 64 and len(got) != 64):
            return None
        return got.startswith(expected) if len(expected) == 12 else got == expected


class Client:
    def __init__(self, url: str, model: str | None = None, timeout: float = 600):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout

    def post(self, path: str, body: dict, stream: bool = False) -> Reply:
        body = {**({"model": self.model} if self.model else {}), **body}
        if stream:
            body.update(stream=True, stream_options={"include_usage": True})
        request = urllib.request.Request(
            self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                return read_stream(reply) if stream else reply_of(reply.status, json.load(reply))
        except urllib.error.HTTPError as err:
            raw = err.read(1 << 16)
            try:
                doc = json.loads(raw)
            except ValueError:
                doc = {"error": raw.decode(errors="replace")}
            return reply_of(err.code, doc)
        except Exception as err:
            return Reply(0, f"{type(err).__name__}: {err}")

    def json(self, path: str, body: dict) -> dict | None:
        """Plain JSON POST (e.g. /tokenize); returns None if the server does not return a JSON object."""
        request = urllib.request.Request(
            self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                doc = json.load(reply)
        except Exception:
            return None
        return doc if isinstance(doc, dict) else None

    def get(self, path: str) -> tuple[int, bytes]:
        try:
            with urllib.request.urlopen(self.url + path, timeout=30) as reply:
                return reply.status, reply.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read(1 << 16)
        except Exception:
            return 0, b""

    def active(self) -> int | None:
        """Active chat and completion requests from GET /v1/load; None if the server omits it."""
        status, raw = self.get("/v1/load")
        try:
            doc = json.loads(raw) if status == 200 else {}
            open_ = doc.get("http_active", {}) if isinstance(doc, dict) else {}
            seen = [open_.get(k) for k in ("chat_completions", "completions")]
        except (ValueError, AttributeError):
            return None
        counts = [n for n in seen if type(n) is int]
        if counts:
            return sum(counts)
        running = doc.get("running") if isinstance(doc, dict) else None
        return running if type(running) is int else None

    def together(self, calls: list[tuple[str, dict]], stream: bool = False) -> tuple[list[Reply], int | None]:
        """Fire all requests concurrently via a barrier; returns ordered replies and peak open requests."""
        out: list[Reply | None] = [None] * len(calls)
        start, done, peak = threading.Barrier(len(calls)), threading.Event(), [self.active()]

        def run(i):
            start.wait(timeout=60)
            out[i] = self.post(*calls[i], stream=stream)

        def poll():
            while peak[0] is not None and not done.wait(0.005):
                seen = self.active()
                peak[0] = None if seen is None else max(peak[0], seen)

        watcher = threading.Thread(target=poll, daemon=True)
        watcher.start()
        threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(len(calls))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(self.timeout + 60)
        done.set()
        watcher.join(5)
        return [r or Reply(0, "request did not finish") for r in out], peak[0]


def reply_of(status: int, doc) -> Reply:
    doc = doc if isinstance(doc, dict) else {}
    if status != 200 or "error" in doc:
        err = doc.get("error")
        return Reply(status, (err.get("message") if isinstance(err, dict) else err) or f"HTTP {status}")
    choice = (doc.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = message.get("content") if "message" in choice else choice.get("text")
    usage = doc.get("usage") or {}
    return _evidence(status, extract_runtime(doc), usage, text, choice.get("finish_reason"), message.get("tool_calls"))


def read_stream(reply) -> Reply:
    runtime, usage, finish, text, ended = {}, {}, None, [], False
    for raw in reply:
        line = raw.decode().strip()
        if line == "data: [DONE]":
            ended = True
            break
        if not line.startswith("data:"):
            continue
        chunk = json.loads(line[5:])
        if "error" in chunk:
            return reply_of(reply.status, chunk)
        runtime = extract_runtime(chunk) or runtime
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices", []):
            text.append(choice.get("text") or (choice.get("delta") or {}).get("content") or "")
            finish = choice.get("finish_reason") or finish
    if not ended:
        return Reply(reply.status, "the stream ended before [DONE]")
    return _evidence(reply.status, runtime, usage, "".join(text), finish, None)


def _evidence(status, runtime, usage, text, finish, calls) -> Reply:
    runtime = runtime if isinstance(runtime, dict) else {}
    sha, sha256 = runtime.get("token_sha"), runtime.get("token_sha256")
    tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    return Reply(
        status,
        sha=sha if isinstance(sha, str) and SHA.fullmatch(sha) else None,
        sha256=sha256 if isinstance(sha256, str) and SHA256.fullmatch(sha256) else None,
        tokens=tokens if type(tokens) is int and tokens >= 0 else None,
        prompt_tokens=prompt_tokens if type(prompt_tokens) is int and prompt_tokens >= 0 else None,
        text=text if isinstance(text, str) else "",
        finish=finish,
        tool_calls=calls if isinstance(calls, list) else [],
        cached_tokens=cached if type(cached) is int and cached >= 0 else None,
    )
