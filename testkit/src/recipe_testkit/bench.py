"""ABBA benchmark harness: two arms on one host, each cell from a fresh server, judged against a bar.

Cells are ``decode.<set>.x<N>`` (code or chat: single-stream decode at x1, concurrent decode at xN with exact
parity checked against alone runs) and ``cold.<size>`` (salted cold prefill of that many token ids plus resumed
concurrent cache parity).

The order is A B B A for each two rounds, inside a control arm that runs first and last. The window is void when
the control moves more than the bar on any cell. B is better when the first cell gains the bar and no cell loses
it, worse when any cell loses it, otherwise no different; differing tokens decide before speed does.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import secrets
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import __version__, probe_clients, receipt
from .gates import hashes
from .server import Rank, Server, ServerError, ServerSpec, binary_hashes, drop_page_cache

COLD_REPEATS = 5
CELL = re.compile(r"decode\.(code|chat)\.x([1-9][0-9]*)|cold\.([1-9][0-9]*)")
OPENAI = {"fibonacci-raw": "code", "gpu-chat-no-think": "chat"}
TOKENS = 256
SALT_TOKENS = 16


class BenchError(ValueError):
    pass


@dataclass
class Sample:
    arm: str
    metrics: dict[str, float] = field(default_factory=dict)
    hashes: dict[str, str] = field(default_factory=dict)
    unequal: int = 0
    problems: list[str] = field(default_factory=list)
    boot_s: float | None = None
    bench_s: float | None = None
    clients_s: float | None = None
    cell_s: float | None = None
    cache: str = ""
    salt: str = ""


def parse_cells(cells: list[str]) -> list[str]:
    if bad := [c for c in cells if not CELL.fullmatch(c)]:
        raise BenchError(f"cells {bad}: each is decode.code.xN, decode.chat.xN or cold.SIZE")
    if not cells:
        raise BenchError("no bench cells")
    return list(cells)


def salted(prompt: Path, salt: str, out: Path, name: str = "salted") -> Path:
    """Prefix PROMPT's token ids with SALT_TOKENS deterministic ids chosen by SALT so every prompt cache misses."""
    ids = json.loads(Path(prompt).read_text())
    digest = hashlib.sha256(salt.encode()).digest()
    picks = [ids[int.from_bytes(digest[2 * i : 2 * i + 2], "big") % len(ids)] for i in range(SALT_TOKENS)]
    path = out / f"{Path(prompt).stem}-{name}.json"
    path.write_text(json.dumps(picks + ids))
    return path


def new_salt() -> str:
    return secrets.token_hex(6)


def measure(
    url: str,
    model: str,
    cells: list[str],
    cold: dict[str, Path],
    out: Path,
    salt: str = "",
    tokens: int = TOKENS,
    cold_repeats: int = COLD_REPEATS,
) -> Sample:
    """Run built-in engine-agnostic probes for CELLS against a running OpenAI-compatible server."""
    out.mkdir(parents=True, exist_ok=True)
    parsed = [CELL.fullmatch(c) for c in parse_cells(cells)]
    levels = sorted({int(m[2]) for m in parsed if m and m[1] and int(m[2]) > 1})
    sizes = [m[3] for m in parsed if m and m[3]]
    failed: list[str] = []
    begin = time.perf_counter()

    if any(c.endswith(".x1") for c in cells):
        rows = probe_clients.measure_openai(url, model, out / "openai.json", tokens=tokens)
        if not all(r.get("decode_tps_median") for r in rows):
            failed.append("openai decode measurement incomplete")
    for size in sizes:
        if size not in cold:
            raise BenchError(f"cold.{size}: no prompt file supplied for {size} token ids")
        prompt = salted(cold[size], f"{salt}/{size}", out) if salt else cold[size]
        doc = probe_clients.measure_cold(
            url,
            model,
            prompt,
            out / f"cold-{size}.json",
            tokens=16,
            repeats=cold_repeats,
            streams=1,
            require_cold=True,
            salt=f"{salt}/{size}",
        )
        if not doc.get("qualified"):
            failed.append(f"cold-{size} did not qualify as cold")
    if levels:
        probe_clients.measure_concurrent(url, model, out / "concurrent.json", levels=levels, tokens=tokens)
    for size in sizes:
        prompt = salted(cold[size], f"{salt}/{size}/parity", out, "parity")
        probe_clients.measure_cold(
            url,
            model,
            prompt,
            out / f"parity-{size}.json",
            tokens=16,
            repeats=2,
            streams=2,
            require_cold=True,
            salt=f"{salt}/{size}/parity",
        )

    clients_s = time.perf_counter() - begin
    sample = read(out, cells)
    sample.problems, sample.clients_s, sample.salt = sample.problems + failed, round(clients_s, 3), salt
    if salt:
        sample.hashes = {cell: sha for cell, sha in sample.hashes.items() if not cell.startswith("cold.")}
    return sample


def read(cell: Path, cells: list[str], arm: str = "") -> Sample:
    """Read a cell directory's JSON outputs into a Sample."""
    sample = Sample(arm)
    for row in _load(cell / "openai.json") or []:
        if row.get("temperature") == 0 and row.get("prompt") in OPENAI:
            name = OPENAI[row["prompt"]]
            if row.get("decode_tps_median"):
                sample.metrics[f"decode.{name}.x1"] = float(row["decode_tps_median"])
            if sha := _first_sha(row.get("evidence")):
                sample.hashes[f"decode.{name}.x1"] = sha
    for c in (_load(cell / "concurrent.json") or {}).get("cells", []):
        if c.get("temperature", 0) != 0 or c.get("streams") == 1:
            continue
        key = f"decode.{c['prompt']}.x{c['streams']}"
        sample.metrics[key] = float(c.get("aggregate_tps") or 0.0)
        for check in ("alone", "serial"):
            sample.unequal += (c.get(check) or {}).get("unequal", 0) + (c.get(check) or {}).get("failed", 0)
        if sha := _first_sha(c.get("reps")):
            sample.hashes[key] = sha
    for path in cell.glob("cold-*.json"):
        rows = [r for r in (_load(path) or {}).get("rows") or [] if r.get("ttft_s") and not r.get("cached_tokens")]
        size = path.stem.split("-", 1)[1]
        if rows:
            tps = sorted(r["prompt_tokens"] / r["ttft_s"] for r in rows)
            sample.metrics[f"cold.{size}"] = round(tps[len(tps) // 2])
            sample.hashes[f"cold.{size}"] = rows[0].get("token_sha256") or rows[0].get("token_sha") or ""
    for path in cell.glob("parity-*.json"):
        if (_load(path) or {}).get("qualified") is not True:
            sample.problems.append(f"parity.{path.stem.split('-', 1)[1]}: a resumed reply differs from the cold one")
    sample.metrics = {c: sample.metrics[c] for c in cells if c in sample.metrics}
    sample.hashes = {c: sample.hashes[c] for c in cells if c in sample.hashes}
    sample.problems += [f"{c} not measured" for c in cells if c not in sample.metrics]
    return sample


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _first_sha(x) -> str | None:
    if isinstance(x, dict):
        if isinstance(x.get("token_sha256"), str):
            return x["token_sha256"]
        if isinstance(x.get("token_sha"), str):
            return x["token_sha"]
        x = list(x.values())
    for v in x if isinstance(x, list) else []:
        if found := _first_sha(v):
            return found
    return None


def order(a: str, b: str, rounds: int, control: str | None) -> list[str]:
    """A B B A for each two rounds (one round: A B), inside the control arm."""
    if rounds < 1 or (rounds > 1 and rounds % 2):
        raise BenchError(f"rounds {rounds}: 1 (a quick A B pass, not a verdict) or an even number")
    middle = [a, b] if rounds == 1 else [a, b, b, a] * (rounds // 2)
    return [control, *middle, control] if control else middle


def abba(
    arms: dict[str, ServerSpec],
    a: str,
    b: str,
    control: str | None,
    cells: list[str],
    rounds: int,
    bar: float,
    out: Path,
    model: str,
    cold: dict[str, Path],
    expected: dict[str, dict[str, str]],
    drop_cache: bool = True,
    tokens: int = TOKENS,
    cold_repeats: int = COLD_REPEATS,
    log=print,
) -> dict:
    """Run the ABBA schedule, one fresh server per cell, and return a receipt body with verdict."""
    cells, samples, start, run = parse_cells(cells), [], time.perf_counter(), new_salt()
    binaries = {name: binary_hashes(arms[name].binary) for name in dict.fromkeys(filter(None, (a, b, control)))}
    for i, name in enumerate(order(a, b, rounds, control), 1):
        cell_t0, where = time.perf_counter(), out / f"{i:02d}-{name}"
        cache = drop_page_cache() if drop_cache else "kept"
        sample = Sample(name, problems=[f"{c} not measured" for c in cells])
        for attempt in (1, 2):
            try:
                with Server(arms[name], where) as server:
                    begin = time.perf_counter()
                    sample = measure(
                        arms[name].url,
                        model,
                        cells,
                        cold,
                        where,
                        f"{run}-{i:02d}",
                        tokens=tokens,
                        cold_repeats=cold_repeats,
                    )
                    sample.arm, sample.boot_s, sample.cache = name, server.boot_s, cache
                    sample.bench_s = round(time.perf_counter() - begin, 3)
                break
            except ServerError as err:
                sample.problems.append(f"boot {attempt}: {str(err).split(';')[0]}")
        sample.cell_s = round(time.perf_counter() - cell_t0, 3)
        boot = f"boot {sample.boot_s:.2f} s, bench {sample.bench_s:.2f} s" if sample.boot_s else "no boot"
        log(f"cell {i} {name}: page cache {cache}, {boot}; " + line(sample))
        samples.append(sample)
    verdict = decide(samples, a, b, bar, control, expected, quick=rounds == 1)
    return {
        "arms": {n: {**receipt.scrubbed(arms[n].settings), "binary": binaries[n]} for n in binaries},
        "order": [s.arm for s in samples],
        "cells": cells,
        "bar": bar,
        "samples": [asdict(s) for s in samples],
        "verdict": verdict,
        "seconds": round(time.perf_counter() - start, 3),
    }


def line(sample: Sample) -> str:
    parts = [f"{k}={v:.1f}" for k, v in sample.metrics.items()]
    return " ".join(parts + [f"unequal={sample.unequal}"] + [f"PROBLEM {p}" for p in sample.problems])


def decide(
    samples: list[Sample],
    a: str,
    b: str,
    bar: float,
    control: str | None = None,
    expected: dict[str, dict[str, str]] | None = None,
    quick: bool = False,
) -> dict:
    """Compute the verdict on B against A over recorded samples; pure and deterministic."""
    cells = list(dict.fromkeys(k for s in samples if s.arm in (a, b) for k in s.metrics))
    by = {name: [s for s in samples if s.arm == name] for name in dict.fromkeys(s.arm for s in samples)}
    for name in (a, b):
        if not by.get(name):
            raise BenchError(f"no samples of arm {name}")
    mean = {
        name: {
            c: statistics.mean(s.metrics[c] for s in got if c in s.metrics)
            for c in cells
            if any(c in s.metrics for s in got)
        }
        for name, got in by.items()
    }
    change = {c: mean[b][c] / mean[a][c] - 1 for c in cells if mean[a].get(c) and c in mean[b]}
    tokens = token_problems(samples, expected or {})
    problems = [f"{s.arm}: {p}" for s in samples for p in s.problems] + tokens
    problems += [
        f"{s.arm}: {s.unequal} concurrent replies differ from their alone or undrafted run"
        for s in samples
        if s.unequal
    ]
    drift = {}
    if control and len(by.get(control, [])) >= 2:
        first, last = by[control][0].metrics, by[control][-1].metrics
        drift = {c: last[c] / first[c] - 1 for c in cells if first.get(c) and c in last}
    moved = {c: d for c, d in drift.items() if abs(d) > bar}
    primary = cells[0] if cells else None
    worse = {c: d for c, d in change.items() if d <= -bar}
    if problems:
        word = "tokens differ" if tokens else "unmeasured"
    elif moved:
        word = "void"
    elif worse:
        word = "worse"
    elif primary in change and change[primary] >= bar:
        word = "better"
    else:
        word = "no difference"
    return {
        "a": a,
        "b": b,
        "bar": bar,
        "verdict": word,
        "quick": quick,
        "primary": primary,
        "means": mean,
        "change": change,
        "control": control,
        "control_drift": drift,
        "problems": problems,
    }


def token_problems(samples: list[Sample], expected: dict[str, dict[str, str]]) -> list[str]:
    """Flag any token hash that disagrees with its arm's expected contract or peer arms sharing that contract."""
    seen, out = {}, []
    for s in samples:
        arm_want = expected.get(s.arm) or {}
        contract = tuple(sorted(arm_want.items()))
        for key, sha in s.hashes.items():
            want = seen.setdefault((contract, key), arm_want.get(key) or arm_want.get(key.rsplit(".", 1)[0]) or sha)
            n = min(len(want), len(sha))
            if not sha or not n or sha[:n] != want[:n]:
                out.append(f"{s.arm} {key}: tokens {sha[:12] or 'missing'}, expected {want[:12]}")
    return out


def table(verdict: dict) -> str:
    """Format a verdict as a Markdown table."""
    a, means = verdict["a"], verdict["means"]
    cells = list(verdict["change"]) or list(means[a])
    rows = ["| arm | " + " | ".join(cells) + " |", "|---" * (len(cells) + 1) + "|"]
    for name, got in means.items():
        parts = [
            f"{got[c]:.1f} ({(got[c] / means[a][c] - 1) * 100:+.1f}%)" if c in got and means[a].get(c) else "-"
            for c in cells
        ]
        rows.append(f"| {name} | " + " | ".join(parts) + " |")
    drift = verdict["control_drift"]
    tail = (
        [f"control {verdict['control']} moved " + ", ".join(f"{c} {d * 100:+.1f}%" for c, d in drift.items())]
        if drift
        else []
    )
    word = verdict["verdict"] + (" (quick: one A B pass, not a verdict)" if verdict["quick"] else "")
    change = verdict["change"].get(verdict["primary"])
    gain = f"; {verdict['primary']} {change * 100:+.1f}%" if change is not None else ""
    head = f"{verdict['b']} against {verdict['a']}, bar {verdict['bar'] * 100:.1f}%: {word}{gain}"
    return "\n".join([*rows, "", *tail, head, *verdict["problems"]])


def add_parser(commands) -> None:
    sub = commands.add_parser("abba", help="Run an ABBA benchmark with fresh servers per cell (or --mock).")
    sub.set_defaults(run=run_abba_cli)
    sub.add_argument("--a-cmd", help="Shell command launching arm A (must listen on --port)")
    sub.add_argument("--b-cmd", help="Shell command launching arm B (must listen on --port)")
    sub.add_argument("--control-cmd", help="Optional control arm command")
    sub.add_argument("--a-name", default="arm-a", help="Name of arm A (default: arm-a)")
    sub.add_argument("--b-name", default="arm-b", help="Name of arm B (default: arm-b)")
    sub.add_argument("--control-name", default="control", help="Name of control arm (default: control)")
    sub.add_argument("--port", type=int, default=18090, help="Local port for arm servers")
    sub.add_argument("--model", default="mock", help="Served model name")
    sub.add_argument("--cells", default="decode.code.x1,decode.chat.x1", help="Comma-separated bench cells")
    sub.add_argument("--rounds", type=int, default=2, help="Number of rounds (1 for quick A B, or even for A B B A)")
    sub.add_argument("--bar", type=float, default=0.03, help="Minimum relative change to decide (default: 0.03)")
    sub.add_argument("--tokens", type=int, default=32, help="Decode tokens per probe")
    sub.add_argument("--hashes", type=Path, help="Optional expected hashes table")
    sub.add_argument("--profile", help="Optional profile row in hashes table")
    sub.add_argument("--out", type=Path, help="Directory for cell artifacts")
    sub.add_argument("--receipt", type=Path, help="Write verified bench receipt JSON here")
    sub.add_argument("--mock", action="store_true", help="Run end-to-end ABBA against local stand-in servers")
    sub.add_argument("--mock-a-tps", type=float, default=400.0, help="Stand-in arm A decode tok/s")
    sub.add_argument("--mock-b-tps", type=float, default=800.0, help="Stand-in arm B decode tok/s")
    sub.add_argument("--no-drop-cache", action="store_true", help="Do not attempt to drop page cache between cells")


def run_abba_cli(args) -> int:
    import shlex

    cells = parse_cells([c.strip() for c in args.cells.split(",") if c.strip()])
    url = f"http://127.0.0.1:{args.port}"
    table_doc = hashes.load(args.hashes) if args.hashes else None
    cold = {size: row["path"] for size, row in (table_doc or {}).get("cold", {}).items()}
    arms: dict[str, ServerSpec] = {}
    control_name: str | None = None

    if args.mock:
        base_cmd = [sys.executable, "-m", "recipe_testkit", "mock", "--port", str(args.port), "--name", args.model]
        arms[args.a_name] = ServerSpec(
            name=args.a_name,
            ranks=[Rank(argv=[*base_cmd, "--tps", str(args.mock_a_tps)])],
            url=url,
            binary=Path(sys.executable),
            settings={"arm": args.a_name, "tps": args.mock_a_tps},
            boot_timeout=30.0,
        )
        arms[args.b_name] = ServerSpec(
            name=args.b_name,
            ranks=[Rank(argv=[*base_cmd, "--tps", str(args.mock_b_tps)])],
            url=url,
            binary=Path(sys.executable),
            settings={"arm": args.b_name, "tps": args.mock_b_tps},
            boot_timeout=30.0,
        )
        control_name = args.control_name
        arms[control_name] = ServerSpec(
            name=control_name,
            ranks=[Rank(argv=[*base_cmd, "--tps", str(args.mock_a_tps)])],
            url=url,
            binary=Path(sys.executable),
            settings={"arm": control_name, "tps": args.mock_a_tps},
            boot_timeout=30.0,
        )
    else:
        if not (args.a_cmd and args.b_cmd):
            raise BenchError("pass --a-cmd and --b-cmd, or --mock")
        for name, cmd in ((args.a_name, args.a_cmd), (args.b_name, args.b_cmd)):
            argv = shlex.split(cmd)
            arms[name] = ServerSpec(
                name=name, ranks=[Rank(argv=argv)], url=url, binary=Path(argv[0]), settings={"arm": name}
            )
        if args.control_cmd:
            control_name = args.control_name
            argv = shlex.split(args.control_cmd)
            arms[control_name] = ServerSpec(
                name=control_name,
                ranks=[Rank(argv=argv)],
                url=url,
                binary=Path(argv[0]),
                settings={"arm": control_name},
            )

    expected = (
        {arm: hashes.bench_expected(table_doc, args.profile) for arm in arms}
        if table_doc
        else {arm: {} for arm in arms}
    )
    with tempfile.TemporaryDirectory(prefix="rk-abba-") as tmp:
        out_dir = args.out or Path(tmp)
        body = abba(
            arms=arms,
            a=args.a_name,
            b=args.b_name,
            control=control_name,
            cells=cells,
            rounds=args.rounds,
            bar=args.bar,
            out=out_dir,
            model=args.model,
            cold=cold,
            expected=expected,
            drop_cache=not (args.no_drop_cache or args.mock),
            tokens=args.tokens,
        )
    print(table(body["verdict"]))
    if args.receipt:
        head = {
            "kit": f"recipe-kit-{__version__}",
            "dev": bool(args.mock),
            "recipe": args.model,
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
        receipt.write(args.receipt, "bench", head, body)
    return 0 if body["verdict"]["verdict"] in ("better", "no difference", "worse") else 1
