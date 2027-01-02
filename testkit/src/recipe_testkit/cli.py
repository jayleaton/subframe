"""CLI entry point for `python -m recipe_testkit` (gates, selftest, abba, soak, scorecard, results, scrub)."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import (
    bench,
    betterbench,
    coding_acceptance,
    cold_warm_check,
    opencode_concurrency,
    prefix_cache_check,
    readiness,
    receipt,
    results,
    roofline,
    scorecard,
    scrub,
    seesa,
    soak,
)
from .client import Client
from .gates import GateResult, hashes, kl_eval, parity, quality, skipped, timed
from .mock.server import FAULTS, SOAK_FAULTS, Mock
from .selftest import FAULT as FAULT
from .selftest import recorded, run_selftest, stand_in
from .selftest import selftest as selftest
from .sets import resolve

ORDER = (
    "hashes",
    "cache_parity",
    "long_context",
    "nondeterminism",
    "canary",
    "mmlu",
    "grounded",
    "tools",
    "readiness",
    "image_prefix_cache",
    "cold_warm",
    "coding_acceptance",
    "kl_eval",
)
QUICK = ("hashes",)
SAMPLE_MMLU = [
    {
        "question": "Which planet is closest to the Sun?",
        "choices": ["Venus", "Mercury", "Mars", "Earth"],
        "answer": "B",
    },
    {"question": "What is 7 times 8?", "choices": ["54", "56", "64", "48"], "answer": "B"},
]
MEMO = "Office move: staff move to the third floor on 14 March. The movers' quote is $4,200, paid by facilities."
SAMPLE_GROUNDED = [
    {"name": "floor", "context": MEMO, "question": "Which floor do staff move to?", "answer": "third", "accept": ["3"]},
    {"name": "quote", "context": MEMO, "question": "What is the movers' quote?", "answer": "4200"},
    {"name": "parking", "context": MEMO, "question": "How many parking spaces come with the floor?", "answer": None},
    {"name": "budget", "context": MEMO, "question": "What is the furniture budget?", "answer": None},
]
SAMPLE_CHAINS = [
    {
        "name": "weather",
        "messages": [{"role": "user", "content": "What is the weather in Oslo?"}],
        "tools": [
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {}}}},
            }
        ],
        "steps": [{"call": "get_weather", "result": "4 C and rain"}],
        "answer": "rain",
    }
]


@dataclass
class Inputs:
    table: dict | None
    profile: str | None
    mmlu: list | None
    mmlu_min: float
    chains: list | None
    repeats: int
    model: str | None = None
    quick: bool = False
    tp: int = 1
    pp: int = 1
    long_context: tuple[int, ...] = ()
    grounded: list | None = None
    grounded_min: float = 0.8
    grounded_max_fabricated: int = 0
    kl_cmd: str | None = None
    kl_receipt: Path | None = None
    release_candidate: bool = False
    max_mean_kl: float = kl_eval.DEFAULT_MAX_MEAN_KL
    max_p99_kl: float = kl_eval.DEFAULT_MAX_P99_KL
    max_peak_kl: float = kl_eval.DEFAULT_MAX_PEAK_KL
    min_top1: float = kl_eval.DEFAULT_MIN_TOP1
    min_kl_tokens: int | None = None
    required_regimes: tuple[str, ...] | None = None
    thinking_room: int = quality.ROOM
    cold_warm_max_tokens: int = 32
    mock: bool = False


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, OSError) as err:
        print(f"recipe_testkit {args.command}: {err}", file=sys.stderr)
        return 2


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="recipe_testkit", description=__doc__)
    commands = top.add_subparsers(dest="command", required=True)

    gate = commands.add_parser("gate", help="Run verification gates against a server URL (or --mock).")
    gate.set_defaults(run=run_gate)
    _inputs(gate)
    gate.add_argument("--url", help="Running OpenAI-compatible server base URL")
    gate.add_argument("--model", help="Served model name")
    gate.add_argument("--quick", action="store_true", help="Greedy hashes only")
    gate.add_argument(
        "--release-candidate",
        action="store_true",
        help="Fail-closed RC mode: mandatory independent-ref multi-regime KL + precision matrix, zero skipped gates",
    )
    gate.add_argument("--skip", default="", help=f"Comma-separated gates to skip: {', '.join(ORDER)}")
    gate.add_argument("--only", default="", help="Comma-separated gates to run, and nothing else")
    gate.add_argument("--mock", action="store_true", help="Run against the stand-in server")
    gate.add_argument("--fault", choices=FAULTS, help="With --mock: plant this fault in the stand-in")
    gate.add_argument("--output", type=Path, help="Write the results as JSON")
    gate.add_argument("--receipt", type=Path, help="Write a verified receipt of the run")
    gate.add_argument(
        "--head",
        default="{}",
        help=(
            "Receipt header JSON (required with --receipt): "
            '{"kit":"...","dev":"...","recipe":"...",'
            '"machine":{"gpu_sku":"...","gpu_count":0,"card_topology":"..."}}'
        ),
    )

    test = commands.add_parser("selftest", help="Every gate on the stand-in: green clean, red with its planted fault.")
    test.set_defaults(run=run_selftest)
    _inputs(test)

    mock = commands.add_parser("mock", help="Serve the stand-in OpenAI server until interrupted.")
    mock.set_defaults(run=run_mock)
    _inputs(mock)
    mock.add_argument("--fault", choices=FAULTS + SOAK_FAULTS)
    mock.add_argument("--port", type=int, help="Serve one stand-in on this port")
    mock.add_argument("--name", default="mock", help="Served model name")
    mock.add_argument("--tps", type=float, help="Pace streams at this many tokens/s")
    mock.add_argument("--prefill-tps", type=float, help="Pace prefill at this many tokens/s")
    mock.add_argument("--no-cache", action="store_true", help="Disable prompt cache")

    bench.add_parser(commands)

    replay = commands.add_parser("decide", help="Replay a recorded ABBA window's cells to its verdict.")
    replay.set_defaults(run=run_decide)
    replay.add_argument("cells_dir", type=Path, help="One directory per cell, named ARM-N (or NN-ARM)")
    replay.add_argument("a")
    replay.add_argument("b")
    replay.add_argument("--control", help="Control arm running first and last in the window")
    replay.add_argument("--bar", type=float, default=0.03, help="Minimum relative change to count (default: 0.03)")
    replay.add_argument("--cells", default="decode.code.x1,decode.chat.x1,decode.code.x16,decode.chat.x16")
    replay.add_argument("--hashes", type=Path, help="Expected hashes table")
    replay.add_argument("--profile", action="append", default=[], help="Profile for every arm, or ARM=PROFILE")

    soak_ = commands.add_parser("soak", help="Soak a running server (or --mock), or --replay a soak log directory.")
    soak_.set_defaults(run=run_soak)
    _inputs(soak_)
    soak_.add_argument("--url", help="Running OpenAI-compatible server base URL")
    soak_.add_argument("--model", default="mock", help="Served model name")
    soak_.add_argument("--minutes", type=float, default=30)
    soak_.add_argument("--workers", type=int, default=4)
    soak_.add_argument("--probe-min", type=float, default=5, help="Minutes between fixed probes")
    soak_.add_argument("--floor-gib", type=float, help="Free memory floor (GiB)")
    soak_.add_argument("--hard-c", type=float, help="Hard temperature limit (C)")
    soak_.add_argument("--unified", action="store_true", help="Unified host/device memory: read MemAvailable")
    soak_.add_argument("--mock", action="store_true", help="Soak the stand-in server")
    soak_.add_argument("--fault", choices=SOAK_FAULTS, help="With --mock: plant this soak fault")
    soak_.add_argument("--replay", type=Path, metavar="DIR", help="Replay a legacy soak log directory")
    soak_.add_argument("--out", type=Path, help="Directory for probe logs")

    scorecard.add_parser(commands)
    results.add_parser(commands)
    roofline.add_parser(commands)
    seesa.add_parser(commands)
    betterbench.add_parser(commands)
    cold_warm_check.add_parser(commands)
    opencode_concurrency.add_parser(commands)
    coding_acceptance.add_parser(commands)
    readiness.add_parser(commands)
    scrub.add_parser(commands)

    check = commands.add_parser("receipt", help="Verify receipts: schema, fields, and public-identifier hygiene.")
    check.set_defaults(run=run_receipt)
    check.add_argument("files", type=Path, nargs="+")

    mock_kl = commands.add_parser("_mock-kl", help=argparse.SUPPRESS)
    mock_kl.set_defaults(run=run_mock_kl)
    mock_kl.add_argument("--url", required=True)
    mock_kl.add_argument("--out", type=Path, required=True)

    return top


def _inputs(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--hashes", type=Path, help="Expected token hashes table (gates/hashes.json)")
    sub.add_argument("--profile", help="Profile row in the hashes table")
    sub.add_argument("--tp", type=int, default=1, help="Tensor-parallel degree (default: 1)")
    sub.add_argument("--pp", type=int, default=1, help="Pipeline-parallel degree (default: 1)")
    sub.add_argument("--repeats", type=int, default=8, help="Concurrent copies per mode in nondeterminism gate")
    sub.add_argument("--mmlu", type=resolve, help="MMLU rows as JSONL (or testkit:mmlu200)")
    sub.add_argument("--mmlu-min", type=float, default=0.7, help="Minimum MMLU accuracy share")
    sub.add_argument("--tool-chains", type=resolve, help="Tool chains JSON (or testkit:office-tools)")
    sub.add_argument("--long-context", default="", help="Comma-separated long-context probe lengths (e.g. 262144)")
    sub.add_argument("--grounded", type=resolve, help="Grounded QA JSONL (or testkit:office-grounded)")
    sub.add_argument("--grounded-min", type=float, default=0.8, help="Minimum grounded answerable accuracy share")
    sub.add_argument("--grounded-max-fabricated", type=int, default=0, help="Max fabricated unanswerable rows")
    sub.add_argument("--kl-cmd", help="Model-core KL eval command ({url}, {model}, {out} placeholders)")
    sub.add_argument("--kl-receipt", type=Path, help="Pre-recorded KL JSON receipt to evaluate in kl_eval gate")
    sub.add_argument("--max-mean-kl", type=float, default=kl_eval.DEFAULT_MAX_MEAN_KL, help="Max allowed mean KL")
    sub.add_argument("--max-p99-kl", type=float, default=kl_eval.DEFAULT_MAX_P99_KL, help="Max allowed p99 KL")
    sub.add_argument("--max-peak-kl", type=float, default=kl_eval.DEFAULT_MAX_PEAK_KL, help="Max allowed peak KL")
    sub.add_argument("--min-top1", type=float, default=kl_eval.DEFAULT_MIN_TOP1, help="Min top-1 agreement rate")
    sub.add_argument("--min-kl-tokens", type=int, help="Min scored positions per KL regime (default: 256 in RC mode)")
    sub.add_argument(
        "--required-regimes",
        default="",
        help="Comma-separated required KL regimes in RC mode (default: decode,prefill,batched_decode)",
    )
    sub.add_argument(
        "--thinking-room",
        type=int,
        default=quality.ROOM,
        help=f"Extra completion-token headroom for reasoning models in quality gates (default: {quality.ROOM})",
    )
    sub.add_argument(
        "--cold-warm-max-tokens",
        type=int,
        default=32,
        help="Completion token budget for the cold_warm gate (default: 32)",
    )


def inputs(args, samples: bool = False) -> Inputs:
    """Resolve gate inputs from CLI flags, supplying built-in samples when samples=True (selftest / --mock)."""
    mmlu = quality.load_mmlu(args.mmlu) if args.mmlu else (SAMPLE_MMLU if samples else None)
    grounded = quality.load_grounded(args.grounded) if args.grounded else (SAMPLE_GROUNDED if samples else None)
    chains = quality.load_chains(args.tool_chains) if args.tool_chains else (SAMPLE_CHAINS if samples else None)
    table = hashes.load(args.hashes) if args.hashes else (hashes.sample_table() if samples else None)
    model, quick = getattr(args, "model", None), getattr(args, "quick", False)
    tp, pp = getattr(args, "tp", 1), getattr(args, "pp", 1)
    raw_lc = getattr(args, "long_context", "") or ""
    long_ctx = tuple(int(p) for p in raw_lc.split(",") if p.strip()) if raw_lc else ((256,) if samples else ())
    kl_receipt = getattr(args, "kl_receipt", None)
    kl_cmd = getattr(args, "kl_cmd", None) or (kl_eval.mock_kl_command() if samples and not kl_receipt else None)
    raw_regimes = getattr(args, "required_regimes", "") or ""
    req_regimes = tuple(r.strip() for r in raw_regimes.split(",") if r.strip()) if raw_regimes else None
    return Inputs(
        table=table,
        profile=args.profile,
        mmlu=mmlu,
        mmlu_min=args.mmlu_min,
        chains=chains,
        repeats=args.repeats,
        model=model,
        quick=quick,
        tp=tp,
        pp=pp,
        long_context=long_ctx,
        grounded=grounded,
        grounded_min=args.grounded_min,
        grounded_max_fabricated=args.grounded_max_fabricated,
        kl_cmd=kl_cmd,
        kl_receipt=kl_receipt,
        release_candidate=bool(getattr(args, "release_candidate", False)),
        max_mean_kl=getattr(args, "max_mean_kl", kl_eval.DEFAULT_MAX_MEAN_KL),
        max_p99_kl=getattr(args, "max_p99_kl", kl_eval.DEFAULT_MAX_P99_KL),
        max_peak_kl=getattr(args, "max_peak_kl", kl_eval.DEFAULT_MAX_PEAK_KL),
        min_top1=getattr(args, "min_top1", kl_eval.DEFAULT_MIN_TOP1),
        min_kl_tokens=getattr(args, "min_kl_tokens", None),
        required_regimes=req_regimes,
        thinking_room=getattr(args, "thinking_room", quality.ROOM),
        cold_warm_max_tokens=getattr(args, "cold_warm_max_tokens", 32),
        mock=samples or bool(getattr(args, "mock", False)),
    )


def gates(given: Inputs, url: str, names, echo: bool = True) -> list[GateResult]:
    """Run each named gate in ORDER against URL; gates with missing inputs are skipped with a reason."""
    client, out = Client(url, given.model), []
    for name in [n for n in ORDER if n in names]:
        out.append(_gate(name, given, client))
        if echo:
            print(out[-1], flush=True)
    return out


def _gate(name: str, given: Inputs, client: Client) -> GateResult:
    if name in ("hashes", "nondeterminism") and given.table is None:
        return skipped(name, "needs --hashes")
    if name == "hashes":
        return timed(hash_gate, client, given.table, given.profile, given.quick, given.tp, given.pp)
    if name == "cache_parity":
        return timed(parity.cache_parity, client)
    if name == "long_context":
        if not given.long_context:
            return skipped(name, "needs --long-context")
        return timed(parity.long_context_probe, client, given.long_context)
    if name == "nondeterminism":
        return timed(hashes.nondeterminism, client, given.table, given.repeats)
    if name == "canary":
        return timed(quality.canary, client, given.thinking_room)
    if name == "mmlu":
        return (
            timed(quality.mmlu, client, given.mmlu, given.mmlu_min, given.thinking_room)
            if given.mmlu
            else skipped(name, "needs --mmlu")
        )
    if name == "grounded":
        if not given.grounded:
            return skipped(name, "needs --grounded")
        return timed(
            quality.grounded,
            client,
            given.grounded,
            given.grounded_min,
            given.grounded_max_fabricated,
            given.thinking_room,
        )
    if name == "tools":
        return (
            timed(quality.tools, client, given.chains, given.thinking_room)
            if given.chains
            else skipped(name, "needs --tool-chains")
        )
    if name == "readiness":
        return timed(readiness.gate, client.url, given.model, given.mock)
    if name == "image_prefix_cache":
        return timed(prefix_cache_check.image_prefix_cache_gate, client.url, given.model, given.mock)
    if name == "cold_warm":
        return timed(
            cold_warm_check.gate,
            client.url,
            given.model,
            given.mock,
            max_tokens=given.cold_warm_max_tokens,
            thinking_room=max(0, given.thinking_room - quality.ROOM),
        )
    if name == "coding_acceptance":
        return timed(coding_acceptance.gate, client.url, given.model, given.mock)
    if name == "kl_eval":
        min_tok = (
            given.min_kl_tokens
            if given.min_kl_tokens is not None
            else (kl_eval.DEFAULT_RC_MIN_TOKENS if given.release_candidate else 1)
        )
        if given.kl_receipt:
            return timed(
                kl_eval.kl_eval_receipt,
                given.kl_receipt,
                given.max_mean_kl,
                given.max_peak_kl,
                min_tok,
                release_candidate=given.release_candidate,
                max_p99_kl=given.max_p99_kl,
                min_top1=given.min_top1,
                required_regimes=given.required_regimes,
            )
        if not given.kl_cmd:
            return kl_eval.rc_missing_gate_result() if given.release_candidate else skipped(name, "needs --kl-cmd")
        return timed(
            kl_eval.kl_eval,
            given.kl_cmd,
            client.url,
            given.model,
            given.max_mean_kl,
            given.max_peak_kl,
            min_tok,
            release_candidate=given.release_candidate,
            max_p99_kl=given.max_p99_kl,
            min_top1=given.min_top1,
            required_regimes=given.required_regimes,
        )
    raise ValueError(f"unknown gate {name}")


def hash_gate(client, table, profile, quick, tp: int = 1, pp: int = 1) -> GateResult:
    """Verify hashes and confirm that shifting every sampled seed turns the gate red."""
    result = hashes.hashes(client, table, profile, quick, tp=tp, pp=pp)
    if quick or not result.passed:
        return result
    if hashes.hashes(client, table, profile, plant=True, tp=tp, pp=pp).passed:
        return GateResult("hashes", False, result.line + "; with every seed moved it stayed green", rows=result.rows)
    result.line += "; red with every seed moved"
    return result


def chosen(args) -> list[str]:
    rc = bool(getattr(args, "release_candidate", False))
    if rc and getattr(args, "quick", False):
        raise ValueError("--release-candidate cannot be combined with --quick")
    names = [n for n in (args.only.split(",") if args.only else (QUICK if args.quick else ORDER)) if n]
    skip = [n for n in args.skip.split(",") if n]
    if unknown := [n for n in names + skip if n not in ORDER]:
        raise ValueError(f"unknown gates {unknown}: choose from {', '.join(ORDER)}")
    if rc and "kl_eval" in skip:
        raise ValueError("--release-candidate cannot skip kl_eval")
    selected = [n for n in names if n not in skip]
    if not selected:
        raise ValueError("no gates selected")
    if rc and "kl_eval" not in selected:
        raise ValueError("--release-candidate requires kl_eval in selected gates")
    return selected


def run_gate(args) -> int:
    names, given, start = chosen(args), inputs(args, samples=args.mock), time.perf_counter()
    explicit = bool(args.only or args.quick)
    rc = bool(getattr(args, "release_candidate", False))
    if args.mock:
        with stand_in(given, args.fault) as server:
            gate_results = gates(given, server.url, names)
    elif not args.url:
        raise ValueError("pass --url, or --mock")
    else:
        gate_results = gates(given, args.url, names)
    failed = [r for r in gate_results if not r.skipped and not r.passed]
    skipped_rows = [r for r in gate_results if r.skipped]
    ran = len(gate_results) - len(skipped_rows)
    passed = ran - len(failed)
    skipped_required = skipped_rows if (explicit or rc) else []
    problems: list[str] = []
    if ran == 0:
        problems.append("0 gates executed")
    if skipped_required:
        details = ", ".join(f"{r.gate} ({r.line})" for r in skipped_required)
        label = "release-candidate gate(s) skipped" if rc else "requested gate(s) skipped"
        problems.append(f"{label}: {details}")
    ok = not failed and not problems
    kl_verdict = next(
        (r.metrics.get("verdict") for r in gate_results if r.gate == "kl_eval" and not r.skipped),
        None,
    )
    coverage = " (partial coverage)" if ok and skipped_rows else ""
    verdict_note = f", kl_verdict={kl_verdict}" if kl_verdict else ""
    print(
        f"gate: {passed} passed, {len(failed)} failed, {len(skipped_rows)} skipped{coverage}{verdict_note} "
        f"in {time.perf_counter() - start:.2f} s"
    )
    for problem in problems:
        print(f"FAIL gate: {problem}", file=sys.stderr)
    if args.output:
        args.output.write_text(json.dumps([r.__dict__ for r in gate_results], indent=1) + "\n")
    if args.receipt:
        rows = [{k: v for k, v in r.__dict__.items() if k != "rows"} for r in gate_results]
        body = {
            "mock": args.mock,
            "release_candidate": rc,
            "results": rows,
            "passed": ok,
            "requested": names if (explicit or rc) else [],
            **({"kl_verdict": kl_verdict} if kl_verdict else {}),
        }
        receipt.write(args.receipt, "gate", json.loads(args.head), body)
    return 0 if ok else 1


def _cell_key(directory: Path) -> tuple[int, str]:
    name = directory.name
    if "-" in name:
        head, tail = name.split("-", 1)
        if head.isdigit():
            return int(head), tail
        head2, tail2 = name.rsplit("-", 1)
        if tail2.isdigit():
            return int(tail2), head2
    return 0, name


def run_decide(args) -> int:
    cells = bench.parse_cells([c for c in args.cells.split(",") if c])
    dirs = sorted((d for d in args.cells_dir.iterdir() if d.is_dir()), key=lambda d: _cell_key(d)[0])
    samples = [bench.read(d, cells, _cell_key(d)[1]) for d in dirs]
    table = hashes.load(args.hashes) if args.hashes else None
    named = dict(p.split("=", 1) for p in args.profile if "=" in p)
    common = next((p for p in args.profile if "=" not in p), None)
    expected = {s.arm: hashes.bench_expected(table, named.get(s.arm, common)) for s in samples} if table else {}
    verdict = bench.decide(samples, args.a, args.b, args.bar, args.control, expected)
    print(bench.table(verdict))
    return 0


def run_soak(args) -> int:
    table = hashes.load(args.hashes) if args.hashes else (hashes.sample_table() if args.mock else None)
    expected = hashes.bench_expected(table, args.profile, args.tp, args.pp) if table else {}
    floors = soak.Floors(args.floor_gib, args.hard_c)
    if args.replay:
        record = soak.from_soak_sh(args.replay)
    else:
        cold = {size: row["path"] for size, row in (table or {}).get("cold", {}).items()}
        probe_tokens = int(table["tokens"]) if table else bench.TOKENS
        options = soak.Options(
            minutes=args.minutes,
            workers=args.workers,
            probe_s=args.probe_min * 60,
            drain_s=5 if args.mock else 120,
            poll_s=0.2 if args.mock else 10,
            step_s=(0.5, 1.0) if args.mock else (45, 120),
            probe_tokens=probe_tokens,
        )
        with tempfile.TemporaryDirectory(prefix="rk-soak-") as tmp:
            out = args.out or Path(tmp)
            if args.mock:
                with Mock(
                    args.model,
                    recorded(table, args.profile, args.tp, args.pp),
                    fault=args.fault,
                    cache_words=4000,
                    tps=4000,
                    prefill_tps=1e5,
                    delay=0.001,
                ) as m:
                    record = soak.run(m.url, args.model, cold, out, options, soak.mock_meter(m.url))
            elif args.url:
                record = soak.run(args.url, args.model, cold, out, options, soak.meter(args.unified))
            else:
                raise ValueError("pass --url, --mock, or --replay")
    verdict = soak.verdict(record, floors, expected)
    print(verdict["summary"])
    for ln in soak.lines(verdict):
        print("  " + ln)
    return 0 if verdict["verdict"] == "STABLE" else 1


def run_receipt(args) -> int:
    for path in args.files:
        doc = receipt.verify(path)
        print(f"{path.name}: {doc['kind']} receipt, testkit {doc['testkit']}, kit {doc['kit']}: valid")
    return 0


def run_mock_kl(args) -> int:
    return kl_eval.run_mock_kl_cli(args.url, args.out)


def run_mock(args) -> int:
    given = inputs(args, samples=True)
    if args.port:
        mock = Mock(
            name=args.name,
            recorded=recorded(given.table, given.profile),
            mmlu=given.mmlu or (),
            chains=given.chains or (),
            grounded=given.grounded or (),
            fault=args.fault,
            port=args.port,
            tps=args.tps,
            prefill_tps=args.prefill_tps,
            cache_words=0 if args.no_cache else 4000,
        )
        with mock, contextlib.suppress(KeyboardInterrupt):
            while True:
                time.sleep(3600)
        return 0
    with stand_in(given, args.fault) as server:
        print(f"stand-in at {server.url}; interrupt to stop", flush=True)
        with contextlib.suppress(KeyboardInterrupt):
            while True:
                time.sleep(3600)
    return 0
