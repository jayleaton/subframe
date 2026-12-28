"""Schema-1 receipts for gates, benchmarks, soaks, rooflines, and scorecards with public-identifier hygiene."""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path

from . import __version__

SCHEMA = 1
KINDS = {
    "gate": ("results",),
    "bench": ("arms", "order", "cells", "samples", "verdict"),
    "soak": ("arm", "soak", "verdict"),
    "roofline": ("ceilings", "probe"),
    "scorecard": ("target", "quality", "speed"),
    "betterbench": ("target", "summary"),
    "betterbench-compare": ("base", "candidate", "verdict", "comparison"),
    "cold-warm": ("target", "verdict", "cold", "warm", "speedup"),
    "coding-acceptance": ("target", "verdict", "gates"),
    "readiness": ("target", "verdict", "checks"),
}
HEAD = ("schema", "kind", "testkit", "kit", "dev", "recipe", "written")
PRIVATE = (
    (re.compile(r"(?<![\w.])(?:/(?!v\d+/)|~/)[A-Za-z0-9._-]+/"), "a filesystem path"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "an IP address"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "an e-mail address"),
    (re.compile(r"\bhttps?://"), "a URL"),
)


class ReceiptError(ValueError):
    pass


def write(path: Path, kind: str, head: dict, body: dict) -> Path:
    """Validate and write a receipt JSON file; rejects paths, IP addresses, URLs, or emails."""
    doc = {
        "schema": SCHEMA,
        "kind": kind,
        "testkit": __version__,
        **head,
        "written": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **body,
    }
    check(doc)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1) + "\n")
    return Path(path)


def verify(path: Path) -> dict:
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as err:
        raise ReceiptError(f"{path}: {err}") from None
    check(doc)
    return doc


def check(doc: dict) -> None:
    problems = []
    if doc.get("schema") != SCHEMA:
        problems.append(f"schema {doc.get('schema')!r}, expected {SCHEMA}")
    if doc.get("kind") not in KINDS:
        problems.append(f"kind {doc.get('kind')!r}")
    missing = [k for k in (*HEAD, *KINDS.get(doc.get("kind"), ())) if k not in doc]
    if missing:
        problems.append(f"missing {', '.join(missing)}")
    if "machine" in doc:
        m = doc["machine"]
        if not isinstance(m, dict) or not {"gpu_sku", "gpu_count", "card_topology"} <= set(m):
            problems.append("machine must be an object with gpu_sku, gpu_count, and card_topology")
    problems += [f"{where}: {what}" for where, what in private(doc)]
    if problems:
        raise ReceiptError("receipt: " + "; ".join(problems[:6]))


def redact(text: str) -> str:
    """Replace any filesystem path, IP address, URL, or email in text with <redacted>."""
    for pattern, _ in PRIVATE:
        text = pattern.sub("<redacted>", text)
    return text


def scrubbed(value):
    """Recursively replace strings containing private identifiers with <redacted>."""
    if isinstance(value, dict):
        return {k: scrubbed(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrubbed(v) for v in value]
    return "<redacted>" if isinstance(value, str) and private(value) else value


def private(value, where: str = "") -> list[tuple[str, str]]:
    """Return (location, reason) pairs for any string containing private identifiers."""
    if isinstance(value, dict):
        return [hit for k, v in value.items() for hit in private(k, where) + private(v, f"{where}.{k}")]
    if isinstance(value, list):
        return [hit for i, v in enumerate(value) for hit in private(v, f"{where}[{i}]")]
    if isinstance(value, str):
        return [(where or "key", what) for pattern, what in PRIVATE if pattern.search(value)][:1]
    return []
