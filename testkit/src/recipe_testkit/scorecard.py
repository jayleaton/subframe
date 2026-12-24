"""Scorecard: shared quality gate counts combined with benchmark receipt throughput and optional SeesaBench."""

from __future__ import annotations

import argparse
import os
import platform
import sys
import tempfile
from pathlib import Path

from . import __version__, receipt, seesa, sets
from .bench import CELL

QUALITY = ("grounded", "tools", "mmlu")
SETS = {"grounded": "testkit:office-grounded", "tool_chains": "testkit:office-tools", "mmlu": "testkit:mmlu200"}


def build(gate: dict, bench_doc: dict | None, target: str, seesa_doc: dict | None = None) -> dict:
    """Combine a gate receipt running QUALITY, an optional bench receipt, and optional SeesaBench split."""
    rows = {r["gate"]: r for r in gate["results"]}
    quality = {
        name: {"passed": rows[name]["passed"], "skipped": rows[name].get("skipped", False), **rows[name]["metrics"]}
        for name in QUALITY
        if name in rows
    }
    card = {"target": target, "mock": gate.get("mock", False), "quality": quality, "speed": speed(bench_doc, target)}
    return card | ({"seesa": seesa_doc} if seesa_doc else {})


def speed(bench_doc: dict | None, target: str) -> dict:
    """Extract TARGET's tok/s and implied latency (ms/token or TTFT) from a bench receipt."""
    if bench_doc is None:
        return {}
    means = bench_doc["verdict"]["means"]
    if target not in means:
        raise ValueError(f"the bench receipt has no arm {target} (it has {', '.join(means)})")
    cells = {}
    for cell, tok_s in means[target].items():
        match = CELL.fullmatch(cell)
        cells[cell] = {"tok_s": round(tok_s, 2)}
        if match and match[3] and tok_s:
            cells[cell]["ttft_s"] = round(int(match[3]) / tok_s, 3)
        elif match and match[2] == "1" and tok_s:
            cells[cell]["ms_per_token"] = round(1000 / tok_s, 2)
    roof = (bench_doc.get("roofline") or {}).get("targets", {}).get(target)
    return {"bench": bench_doc["written"], "cells": cells, **({"roofline": roof} if roof else {})}


def text(card: dict) -> str:
    """Render a scorecard as concise terminal lines."""
    lines = [f"score card: {card['target']}" + (" (stand-in)" if card["mock"] else "")]
    q = {name: row for name, row in card["quality"].items() if not row["skipped"]}
    if g := q.get("grounded"):
        lines.append(
            f"  grounded  right {g['right']}/{g['answerable']}, fabricated {g['fabricated']}/{g['unanswerable']}, "
            f"abstained {g['abstained']}/{g['answerable']}"
        )
    if t := q.get("tools"):
        lines.append(f"  tools     {t['passed']}/{t['chains']} chains")
    if m := q.get("mmlu"):
        lines.append(f"  mmlu200   {m['right']}/{m['total']} right")
    for cell, row in card["speed"].get("cells", {}).items():
        extra = f", {row['ms_per_token']} ms/token" if "ms_per_token" in row else ""
        extra += f", time to first token {row['ttft_s']} s" if "ttft_s" in row else ""
        lines.append(f"  {cell:<9} {row['tok_s']} tok/s{extra}")
    if roof := card["speed"].get("roofline"):
        parts = [f"{k.split('_pct')[0]} {v:.1f}%" for k, v in roof.items() if k.endswith("_pct_of_roof")]
        lines.append("  roof      " + ", ".join(parts) if parts else "  roof      -")
    if s := card.get("seesa"):
        lines.append(
            f"  seesa     strict {s['strict_pass']}, hallucination checks {s['hallucination_checks_pass']} "
            f"({s['hallucination_checks']}), tool tasks {s['tool_tasks_strict']}, tool structured "
            f"{s['tool_structured_checks_pass']}, knowledge work {s['knowledge_work_strict']}"
        )
    if not card["speed"]:
        lines.append("  speed     needs --bench RECEIPT")
    return "\n".join(lines)


def add_parser(commands) -> None:
    sub = commands.add_parser(
        "scorecard",
        help="Score a server on grounded, tools, and MMLU sets, optionally combined with a bench receipt.",
    )
    sub.set_defaults(run=run_cli)
    sub.add_argument("target", nargs="?", default="default", help="Target profile or arm name (default: default)")
    sub.add_argument("--url", help="Running OpenAI-compatible server base URL")
    sub.add_argument("--model", default="mock", help="Served model name")
    sub.add_argument("--bench", type=Path, help="Verified bench receipt containing TARGET as an arm")
    sub.add_argument("--receipt", type=Path, help="Write verified scorecard receipt JSON here")
    sub.add_argument("--seesa-csv", type=Path, help="Optional SeesaBench per-check CSV")
    sub.add_argument(
        "--seesa-runner",
        default=os.environ.get(seesa.RUNNER_ENV),
        help=f"SeesaBench runner command (default ${seesa.RUNNER_ENV})",
    )
    sub.add_argument("--mock", action="store_true", help="Score against the stand-in server")
    sub.add_argument("--fault", help="With --mock: plant this fault in the stand-in")


def run_cli(args: argparse.Namespace) -> int:
    from . import cli

    bench_doc = receipt.verify(args.bench) if args.bench else None
    if bench_doc and bench_doc["kind"] != "bench":
        raise ValueError(f"{args.bench}: a {bench_doc['kind']} receipt, not a bench receipt")
    if args.seesa_runner and args.mock:
        raise ValueError("--seesa-runner runs against a real server, not --mock")
    if not args.mock and not args.url:
        raise ValueError("pass --url URL or --mock")
    speed(bench_doc, args.target)

    with tempfile.TemporaryDirectory(prefix="rk-scorecard-") as tmp:
        gate_receipt = Path(tmp) / "gate.json"
        head = {
            "kit": f"recipe-kit-{__version__}",
            "dev": bool(args.mock),
            "recipe": args.model,
            "target": args.target,
            "machine": {
                "gpu_sku": "mock-gpu" if args.mock else "host",
                "gpu_count": 1,
                "power_cap_w": None,
                "card_topology": "mock" if args.mock else "single",
                "tp": 1,
                "pp": 1,
                "arch": platform.machine(),
            },
        }
        argv = [
            "gate",
            "--only",
            ",".join(QUALITY),
            "--grounded",
            str(sets.resolve(SETS["grounded"])),
            "--tool-chains",
            str(sets.resolve(SETS["tool_chains"])),
            "--mmlu",
            str(sets.resolve(SETS["mmlu"])),
            "--model",
            args.model,
            "--receipt",
            str(gate_receipt),
            "--head",
            json_dumps(head),
        ]
        if args.mock:
            argv.append("--mock")
            if args.fault:
                argv += ["--fault", args.fault]
        else:
            argv += ["--url", args.url]
        code = cli.main(argv)
        doc = receipt.verify(gate_receipt)
        csv_path = args.seesa_csv
        if args.seesa_runner and not csv_path:
            csv_path = seesa.run(args.seesa_runner, args.url, args.model, Path(tmp) / "seesa.csv")
        card = build(doc, bench_doc, args.target, seesa.split(seesa.load(csv_path)) if csv_path else None)

    print(text(card))
    if args.receipt:
        receipt.write(args.receipt, "scorecard", head, card)
        print(f"scorecard: wrote {args.receipt}", file=sys.stderr)
    return code


def json_dumps(obj: dict) -> str:
    import json

    return json.dumps(obj)
