"""Shared gate evaluation datasets addressed as testkit:NAME."""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "testkit:"
SETS = {
    "office-grounded": "office-grounded.jsonl",
    "office-tools": "office-tools.json",
    "mmlu200": "mmlu200.jsonl",
}


def resolve(value: str | Path, root: Path | None = None) -> Path:
    """Resolve a testkit:NAME dataset to its packaged file, or return the given path."""
    text = str(value)
    if not text.startswith(PREFIX):
        return Path(text) if root is None else root / text
    name = text.removeprefix(PREFIX)
    if name not in SETS:
        raise ValueError(f"{text}: no such testkit set (known: {', '.join(SETS)})")
    return HERE / SETS[name]
