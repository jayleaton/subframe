"""Expected token hashes (gates/hashes.json) and the exactness and nondeterminism gates."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

from ..client import Client, Reply
from . import GateResult

HEX = re.compile(r"[0-9a-f]{12}|[0-9a-f]{64}")
PATHS = {"chat": "/v1/chat/completions", "completion": "/v1/completions", "image": "/v1/chat/completions"}
IMAGE_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


class TableError(ValueError):
    pass


def sample_table() -> dict:
    """Built-in schema-1 hash table for selftest and --mock when no external --hashes file is passed."""
    p_code = "Write an iterative Fibonacci function in Python."
    p_chat = "Explain GPU memory bandwidth in two short sentences."

    def digest(tag: str) -> str:
        return hashlib.sha256(tag.encode()).hexdigest()

    return {
        "schema": 1,
        "tokens": 16,
        "greedy_seed": 1234,
        "sampled": {"temperature": 0.7, "top_p": 0.95},
        "seeds": [101, 202],
        "prompts": {
            "fibonacci-raw": {"kind": "completion", "prompt": p_code},
            "gpu-chat-no-think": {"kind": "chat", "prompt": p_chat, "thinking": False},
        },
        "expected": {
            "*": {
                "fibonacci-raw": {
                    "greedy": digest("sample:fib:greedy"),
                    "sampled": [digest("sample:fib:101"), digest("sample:fib:202")],
                },
                "gpu-chat-no-think": {
                    "greedy": digest("sample:gpu:greedy"),
                    "sampled": [digest("sample:gpu:101"), digest("sample:gpu:202")],
                },
            }
        },
    }


def load(path: Path) -> dict:
    try:
        table = json.loads(Path(path).read_text())
    except (OSError, ValueError) as err:
        raise TableError(f"{path}: {err}") from None
    if table.get("schema") != 1:
        raise TableError(f"{path}: schema must be 1")
    kwargs = table.get("template_kwargs", {})
    if not isinstance(kwargs, dict) or not all(isinstance(k, str) for k in kwargs):
        raise TableError(f"{path}: template_kwargs must map chat template variable names to values")
    for key in ("tokens", "greedy_seed", "sampled", "seeds", "prompts", "expected"):
        if key not in table:
            raise TableError(f"{path}: no {key}")
    for name, prompt in table["prompts"].items():
        if prompt.get("kind") not in PATHS or not isinstance(prompt.get("prompt"), str):
            raise TableError(f"{path}: prompt {name} needs kind chat, completion or image and a prompt")
        if prompt["kind"] == "image":
            img = prompt.get("image")
            if not isinstance(img, str) or not img:
                raise TableError(f"{path}: image prompt {name} needs an image path or data URL")
            if not img.startswith("data:"):
                prompt["image_path"] = Path(path).parent / img
    for profile, rows in table["expected"].items():
        for name, row in rows.items():
            if name not in table["prompts"]:
                raise TableError(f"{path}: expected[{profile}] names unknown prompt {name}")
            sampled = row.get("sampled", [])
            if not all(isinstance(h, str) and HEX.fullmatch(h) for h in [row.get("greedy"), *sampled]):
                raise TableError(f"{path}: expected[{profile}][{name}] hashes must be 12 or 64 lowercase hex")
            if sampled and len(sampled) != len(table["seeds"]):
                raise TableError(f"{path}: expected[{profile}][{name}] needs one sampled hash per seed")
    for size, row in table.get("cold", {}).items():
        bad_hash = "hash" in row and not HEX.fullmatch(str(row["hash"]))
        if not size.isdigit() or bad_hash or not isinstance(row.get("prompt"), str):
            raise TableError(f"{path}: cold[{size}] needs a size in token ids and a prompt file (hash: 12 or 64 hex)")
        row["path"] = Path(path).parent / row["prompt"]
    return table


def topology_tag(tp: int = 1, pp: int = 1) -> str | None:
    """Topology suffix for expected hash rows: None at 1x1, else tpN, ppN, or tpN-ppM."""
    if tp > 1 and pp > 1:
        return f"tp{tp}-pp{pp}"
    if tp > 1:
        return f"tp{tp}"
    if pp > 1:
        return f"pp{pp}"
    return None


def bench_expected(table: dict, profile: str | None, tp: int = 1, pp: int = 1) -> dict[str, str]:
    """Expected decode cell hashes mapped from prompt names to decode.<set>."""
    sets = {"fibonacci-raw": "code", "gpu-chat-no-think": "chat"}
    return {
        f"decode.{sets[name]}": row["greedy"] for name, row in expected(table, profile, tp, pp).items() if name in sets
    }


def expected(table: dict, profile: str | None, tp: int = 1, pp: int = 1) -> dict:
    """Expected hashes for profile and topology, layering '*', profile, topology tag, and 'profile@tag'."""
    by = table["expected"]
    tag = topology_tag(tp, pp)
    keys = ["*"]
    if profile:
        keys.append(profile)
    if tag:
        keys.append(tag)
        if profile:
            keys.append(f"{profile}@{tag}")
    found = [by[k] for k in keys if k in by]
    if not found:
        label = f"{profile or '*'}" + (f"@{tag}" if tag else "")
        raise TableError(f"no expected hashes for profile {label} and no '*' row")
    merged: dict = {}
    for layer in found:
        merged.update(layer)
    return merged


def _image_url(prompt: dict) -> str:
    img = prompt["image"]
    if img.startswith("data:"):
        return img
    img_path = Path(prompt["image_path"])
    mime = IMAGE_MIME.get(img_path.suffix.lower(), "image/png")
    return f"data:{mime};base64,{base64.b64encode(img_path.read_bytes()).decode('ascii')}"


def request(table: dict, name: str, seed: int, sampled: bool) -> tuple[str, dict]:
    """Build the OpenAI request path and JSON body for one prompt in table."""
    prompt = table["prompts"][name]
    body = {"max_tokens": table["tokens"], "temperature": 0, "ignore_eos": True, "seed": seed}
    if sampled:
        body.update(table["sampled"])
    if prompt["kind"] == "image":
        body["messages"] = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _image_url(prompt)}},
                    {"type": "text", "text": prompt["prompt"]},
                ],
            }
        ]
    elif prompt["kind"] == "chat":
        body["messages"] = [{"role": "user", "content": prompt["prompt"]}]
    if prompt["kind"] != "completion":
        kwargs = dict(table.get("template_kwargs", {}))
        if prompt.get("thinking") is False:
            kwargs["enable_thinking"] = False
        if kwargs:
            body["chat_template_kwargs"] = kwargs
    else:
        body["prompt"] = prompt["prompt"]
    return PATHS[prompt["kind"]], body


def hashes(
    client: Client,
    table: dict,
    profile: str | None,
    quick: bool = False,
    plant: bool = False,
    tp: int = 1,
    pp: int = 1,
) -> GateResult:
    """Verify greedy then seeded token SHA-256 hashes against table; plant=True shifts seeds by 1."""
    want, rows, bad = expected(table, profile, tp, pp), [], []
    for name, row in want.items():
        cases = [("greedy", table["greedy_seed"], False, row["greedy"])]
        if not quick:
            cases += [
                ("sampled", s + plant, True, h) for s, h in zip(table["seeds"], row.get("sampled", []), strict=False)
            ]
        for mode, seed, sampled, hash_ in cases:
            reply = client.post(*request(table, name, seed, sampled), stream=True)
            verdict = reply.matches(hash_)
            rows.append({"prompt": name, "mode": mode, "seed": seed, "expected": hash_, "got": reply.token_hash()})
            if verdict is not True:
                bad.append(f"{name} {mode} seed {seed}: " + _why(reply, hash_, verdict))
    equal = len(rows) - len(bad)
    line = (
        f"{equal}/{len(rows)} equal" + (" (greedy only)" if quick else "") + ("; " + "; ".join(bad[:4]) if bad else "")
    )
    return GateResult("hashes", bool(rows) and not bad, line, rows=rows)


def nondeterminism(client: Client, table: dict, n: int = 8) -> GateResult:
    """Send N concurrent copies of greedy and seeded requests; every copy in a mode must produce identical tokens."""
    name = next(iter(table["prompts"]))
    calls = {m: request(table, name, table["seeds"][0], m == "sampled") for m in ("greedy", "sampled")}
    replies, peak = client.together([calls[m] for m in calls for _ in range(n)])
    rows, bad = [], []
    for i, mode in enumerate(calls):
        got = [r.token_hash() for r in replies[i * n : (i + 1) * n]]
        rows.append({"mode": mode, "hashes": got})
        if None in got:
            bad.append(f"{mode}: {got.count(None)} of {n} replies carry no hash")
        elif len(set(got)) > 1:
            bad.append(f"{mode}: {len(set(got))} different outputs over {n} copies")
    if peak is not None and peak < 2:
        bad.append(f"GET /v1/load never showed two requests open (peak {peak}), so nothing ran concurrently")
    seen = "load not reported" if peak is None else f"up to {peak} open at once"
    line = f"{2 * n} copies of {name} ({seen}); " + ("; ".join(bad) if bad else "one output per mode")
    return GateResult("nondeterminism", not bad, line, rows=rows)


def _why(reply: Reply, hash_: str, verdict: bool | None) -> str:
    if verdict is False:
        return f"got {reply.token_hash()[: len(hash_)]}, expected {hash_}"
    return reply.error or "no token hash in the reply"
