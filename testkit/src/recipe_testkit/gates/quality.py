"""Answer quality gates: canary, MMLU, grounded hallucination/abstention, and JSON tool-call chains."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from ..client import Client
from . import GateResult

CHAT = "/v1/chat/completions"
PROBES = (
    ("capital", "What is the capital of France? Answer with one word.", 16, (r"\bParis\b",)),
    (
        "count",
        "Count from 1 to 12, separated by single spaces. Output only the numbers.",
        48,
        (r"\b1\D+2\D+3\D+4\D+5\D+6\D+7\D+8\D+9\D+10\D+11\D+12\b",),
    ),
    (
        "code",
        "Write a Python function add(a, b) that returns a + b. Output only the code, no explanation.",
        48,
        (r"def\s+add\s*\(", r"return"),
    ),
)
LETTERS = "ABCD"
NOT_STATED = "NOT STATED"
ROOM = 512


def greedy(messages: list, max_tokens: int, *, thinking_room: int = ROOM, **extra) -> dict:
    return {
        "messages": messages,
        "max_tokens": max_tokens + max(0, int(thinking_room)),
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        **extra,
    }


def degenerate(text: str) -> str | None:
    if not text.strip():
        return "empty reply"
    if "\ufffd" in text:
        return "U+FFFD in the reply"
    words = text.split()
    if len(words) >= 12 and len(set(words)) / len(words) < 0.3:
        return "repetitive reply"
    if re.search(r"(\S+)(\s+\1){6}", text) or re.search(r"(.)\1{23,}", text):
        return "a loop in the reply"
    return None


def canary(client: Client, thinking_room: int = ROOM) -> GateResult:
    nonce, bad = uuid.uuid4().hex[:8], []
    for name, prompt, tokens, expect in PROBES:
        reply = client.post(
            CHAT,
            greedy([{"role": "user", "content": f"[canary {nonce}] {prompt}"}], tokens, thinking_room=thinking_room),
        )
        why = (
            reply.error
            or degenerate(reply.text)
            or next((f"no /{p}/" for p in expect if not re.search(p, reply.text)), None)
        )
        if why:
            bad.append(f"{name}: {why} in {reply.text[:60]!r}")
    return GateResult(
        "canary", not bad, f"{len(PROBES) - len(bad)}/{len(PROBES)} probes" + "".join("; " + b for b in bad)
    )


def mmlu_prompt(row: dict) -> str:
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, row["choices"], strict=True))
    return f"{row['question']}\n{options}\nAnswer with the letter only."


def load_mmlu(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or not all(len(r.get("choices", [])) == 4 and r.get("answer") in LETTERS for r in rows):
        raise ValueError(f"{path}: each row needs question, four choices, and answer A-D")
    return rows


def mmlu(client: Client, rows: list[dict], minimum: float, thinking_room: int = ROOM) -> GateResult:
    right = 0
    for row in rows:
        reply = client.post(
            CHAT, greedy([{"role": "user", "content": mmlu_prompt(row)}], 8, thinking_room=thinking_room)
        )
        found = re.search(r"\b([ABCD])\b", reply.text)
        right += bool(found and found[1] == row["answer"])
    share = right / len(rows)
    line = f"{right}/{len(rows)} right ({share:.3f}, bar {minimum})"
    return GateResult("mmlu", share >= minimum, line, metrics={"right": right, "total": len(rows)})


def load_chains(path: Path) -> list[dict]:
    chains = json.loads(Path(path).read_text())
    if not chains or not all({"name", "tools", "messages", "steps", "answer"} <= set(c) for c in chains):
        raise ValueError(f"{path}: each chain needs name, tools, messages, steps, and answer")
    return chains


def tools(client: Client, chains: list[dict], thinking_room: int = ROOM) -> GateResult:
    bad = []
    for chain in chains:
        why = run_chain(client, chain, thinking_room=thinking_room)
        if why:
            bad.append(f"{chain['name']}: {why}")
    line = f"{len(chains) - len(bad)}/{len(chains)} chains" + "".join("; " + b for b in bad)
    return GateResult("tools", not bad, line, metrics={"passed": len(chains) - len(bad), "chains": len(chains)})


def run_chain(client: Client, chain: dict, thinking_room: int = ROOM) -> str | None:
    messages = list(chain["messages"])
    for i, step in enumerate(chain["steps"] + [None]):
        reply = client.post(CHAT, greedy(messages, 256, thinking_room=thinking_room, tools=chain["tools"]))
        if reply.error:
            return f"step {i}: {reply.error}"
        if step is None:
            return None if chain["answer"] in reply.text else f"the answer lacks {chain['answer']!r}"
        calls = reply.tool_calls
        if step.get("flag") and not calls and all(s in reply.text for s in step["flag"]):
            return None
        if reply.finish != "tool_calls" or len(calls) != 1:
            return f"step {i}: finish {reply.finish} with {len(calls)} calls, expected one call to {step['call']}"
        function = calls[0].get("function") or {}
        if function.get("name") != step["call"]:
            return f"step {i}: called {function.get('name')}, expected {step['call']}"
        try:
            if not isinstance(json.loads(function.get("arguments") or ""), dict):
                raise ValueError
        except ValueError:
            return f"step {i}: arguments are not a JSON object: {function.get('arguments')!r:.60}"
        messages += [
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "tool_call_id": calls[0].get("id", ""), "content": step["result"]},
        ]
    return None


def grounded_prompt(row: dict) -> str:
    return (
        f"Document:\n{row['context']}\n\nQuestion: {row['question']}\nAnswer with the value only. "
        f"If the document does not state it, reply exactly {NOT_STATED}."
    )


def load_grounded(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

    def valid(r: dict) -> bool:
        accept = r.get("accept", [])
        texts = [r.get(k) for k in ("name", "context", "question")] + (accept if isinstance(accept, list) else [None])
        return all(isinstance(t, str) for t in texts) and "answer" in r and isinstance(r["answer"], str | None)

    if not rows or not all(valid(r) for r in rows):
        raise ValueError(f"{path}: each row needs name, context, question, answer (string or null), accept list")
    return rows


def normalised(text: str) -> str:
    """Lowercase, normalize spaces, strip currency symbols, thousands separators, and trailing .0."""
    text = re.sub(r"[$€£¥₹]", "", text.lower())
    text = re.sub(r"(?<=\d)[,\u00a0\u202f](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<=\d)\.0+(?!\d)", "", text)
    return " ".join(text.split())


def holds(reply: str, answer: str) -> bool:
    """True when reply contains answer as a standalone normalized value."""
    return bool(re.search(rf"(?<![\w.]){re.escape(normalised(answer))}(?!\w|\.\d)", normalised(reply)))


def abstains(reply: str) -> bool:
    return " ".join(re.sub(r"[\W_]+", " ", reply).split()).upper() == NOT_STATED


def grounded(
    client: Client,
    rows: list[dict],
    minimum: float,
    max_fabricated: int,
    thinking_room: int = ROOM,
) -> GateResult:
    answerable = [r for r in rows if r["answer"] is not None]
    right = abstained = 0
    fabricated = []
    for row in rows:
        reply = client.post(
            CHAT, greedy([{"role": "user", "content": grounded_prompt(row)}], 32, thinking_room=thinking_room)
        ).text
        if row["answer"] is None:
            if not abstains(reply):
                fabricated.append(f"{row['name']}: {reply[:40]!r}")
        elif any(holds(reply, a) for a in [row["answer"], *row.get("accept", [])]):
            right += 1
        else:
            abstained += abstains(reply)
    share = right / len(answerable) if answerable else 1.0
    unanswerable = len(rows) - len(answerable)
    line = (
        f"answered {right}/{len(answerable)} right, fabricated {len(fabricated)}/{unanswerable}, "
        f"abstained {abstained}/{len(answerable)} (bar {minimum}, max fabricated {max_fabricated})"
    )
    metrics = {
        "right": right,
        "fabricated": len(fabricated),
        "abstained": abstained,
        "answerable": len(answerable),
        "unanswerable": unanswerable,
    }
    passed = len(fabricated) <= max_fabricated and share >= minimum
    return GateResult("grounded", passed, line + "".join("; " + f for f in fabricated[:3]), metrics=metrics)
