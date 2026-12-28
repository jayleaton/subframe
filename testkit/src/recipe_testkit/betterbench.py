"""BetterBench schema-v2 results: default speed/comparison runner, summarizer, comparator, and receipts."""

from __future__ import annotations

import json
import os
import platform
import shlex
import statistics
import subprocess
import tempfile
from pathlib import Path

from . import __version__, receipt

RUNNER_ENV = "RECIPE_BETTERBENCH_RUNNER"
DEFAULT_RUNNER = "betterbench run --no-update-check --endpoint {url}/v1 --model {model} --out {out}"
DEFAULT_BENCHMARK = "betterbench"
SECTIONS = ("single_stream", "concurrency", "prefill")
MOCK_CATEGORIES = ("code", "chat", "reasoning", "math", "file_edit", "json", "prose", "summarization")


def load(path: Path) -> dict:
    """Load and validate a BetterBench schema-v2 results JSON file."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise ValueError(f"{path}: {err}") from None
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: BetterBench results must be a JSON object")
    schema = doc.get("schema")
    if type(schema) is not int or schema < 2:
        raise ValueError(f"{path}: BetterBench results must have integer schema >= 2, got {schema!r}")
    if not any(doc.get(k) is not None for k in SECTIONS):
        raise ValueError(f"{path}: BetterBench results must include at least one of {', '.join(SECTIONS)}")
    if doc.get("single_stream") is not None and not isinstance(doc["single_stream"], dict):
        raise ValueError(f"{path}: single_stream must be a JSON object")
    if doc.get("concurrency") is not None and not isinstance(doc["concurrency"], list):
        raise ValueError(f"{path}: concurrency must be a JSON list")
    if doc.get("prefill") is not None and not isinstance(doc["prefill"], list):
        raise ValueError(f"{path}: prefill must be a JSON list")
    return doc


def load_summary(path: Path) -> dict:
    """Load a BetterBench summary from either a raw schema-v2 results file or a verified betterbench receipt."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise ValueError(f"{path}: {err}") from None
    if isinstance(doc, dict) and doc.get("kind") == "betterbench" and isinstance(doc.get("summary"), dict):
        verified = receipt.verify(path)
        return verified["summary"]
    return summarize(load(path))


def _num(value) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), 2)
    return None


def _med(values) -> float | None:
    if isinstance(values, (int, float)) and not isinstance(values, bool):
        return round(float(values), 2)
    if not isinstance(values, list):
        return None
    nums = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(statistics.median(nums), 2) if nums else None


def _summarize_single_stream(raw: dict | None) -> dict | None:
    if raw is None:
        return None
    all_tps: list[float] = []
    all_ttft: list[float] = []
    by_category: dict[str, float | None] = {}
    ok_count = 0
    total_count = 0
    for cat, items in sorted(raw.items()):
        if not isinstance(items, list):
            raise ValueError(f"single_stream.{cat} must be a list")
        cat_tps: list[float] = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"single_stream.{cat} items must be objects")
            total_count += 1
            if item.get("ok"):
                ok_count += 1
                tps = _num(item.get("decode_tps"))
                if tps is not None:
                    cat_tps.append(tps)
                    all_tps.append(tps)
                ttft = _num(item.get("ttft_ms"))
                if ttft is not None:
                    all_ttft.append(ttft)
        by_category[cat] = _med(cat_tps)
    return {
        "decode_tps": _med(all_tps),
        "ttft_p50_ms": _med(all_ttft),
        "ok": ok_count,
        "total": total_count,
        "by_category": by_category,
    }


def _summarize_concurrency(raw: list | None) -> list[dict]:
    if raw is None:
        return []
    rows = []
    for item in raw:
        if not isinstance(item, dict) or type(item.get("level")) is not int:
            raise ValueError("concurrency entries must be objects with integer level")
        rows.append(
            {
                "level": item["level"],
                "requests": int(item.get("requests", 0)),
                "ok": int(item.get("ok", 0)),
                "aggregate_tps": _num(item.get("aggregate_tps")),
                "decode_tps_med": _med(item.get("decode_tps")),
                "ttft_p50_ms": _med(item.get("ttft_ms")),
            }
        )
    return sorted(rows, key=lambda r: r["level"])


def _summarize_prefill(raw: list | None) -> list[dict]:
    if raw is None:
        return []
    rows = []
    for item in raw:
        if not isinstance(item, dict) or type(item.get("target_depth")) is not int:
            raise ValueError("prefill entries must be objects with integer target_depth")
        rows.append(
            {
                "target_depth": item["target_depth"],
                "pp_tps_med": _med(item.get("pp_tps")),
                "ttft_p50_ms": _med(item.get("ttft_ms")),
            }
        )
    return sorted(rows, key=lambda r: r["target_depth"])


def summarize(doc: dict) -> dict:
    """Summarize a BetterBench schema-v2 document into median decode, concurrency, and prefill metrics."""
    return {
        "schema": doc.get("schema"),
        "betterbench_version": doc.get("betterbench_version"),
        "corpus_version": doc.get("corpus_version"),
        "single_stream": _summarize_single_stream(doc.get("single_stream")),
        "concurrency": _summarize_concurrency(doc.get("concurrency")),
        "prefill": _summarize_prefill(doc.get("prefill")),
    }


def _rel_delta(base: float | None, cand: float | None) -> float | None:
    if not isinstance(base, (int, float)) or not isinstance(cand, (int, float)) or base <= 0:
        return None
    return round(cand / base - 1.0, 4)


def compare(
    base_summary: dict,
    cand_summary: dict,
    base_name: str = "baseline",
    cand_name: str = "candidate",
    bar: float = 0.03,
) -> dict:
    """Compare two BetterBench summaries head-to-head across single-stream, concurrency, and prefill."""
    problems: list[str] = []
    b_ss = base_summary.get("single_stream") or {}
    c_ss = cand_summary.get("single_stream") or {}
    for label, ss in ((base_name, b_ss), (cand_name, c_ss)):
        if ss and ss.get("total", 0) > 0 and ss.get("ok", 0) < ss.get("total", 0):
            problems.append(f"{label} single_stream had {ss['ok']}/{ss['total']} ok requests")

    ss_decode_delta = _rel_delta(b_ss.get("decode_tps"), c_ss.get("decode_tps"))
    ss_ttft_delta = _rel_delta(b_ss.get("ttft_p50_ms"), c_ss.get("ttft_p50_ms"))

    b_conc = {r["level"]: r for r in base_summary.get("concurrency") or [] if isinstance(r, dict) and "level" in r}
    c_conc = {r["level"]: r for r in cand_summary.get("concurrency") or [] if isinstance(r, dict) and "level" in r}
    conc_rows: list[dict] = []
    for level in sorted(set(b_conc) & set(c_conc)):
        br, cr = b_conc[level], c_conc[level]
        if br.get("requests", 0) > 0 and br.get("ok", 0) < br.get("requests", 0):
            problems.append(f"{base_name} concurrency c{level} had {br['ok']}/{br['requests']} ok")
        if cr.get("requests", 0) > 0 and cr.get("ok", 0) < cr.get("requests", 0):
            problems.append(f"{cand_name} concurrency c{level} had {cr['ok']}/{cr['requests']} ok")
        conc_rows.append(
            {
                "level": level,
                "base_aggregate_tps": br.get("aggregate_tps"),
                "cand_aggregate_tps": cr.get("aggregate_tps"),
                "delta": _rel_delta(br.get("aggregate_tps"), cr.get("aggregate_tps")),
            }
        )

    b_pref = {
        r["target_depth"]: r for r in base_summary.get("prefill") or [] if isinstance(r, dict) and "target_depth" in r
    }
    c_pref = {
        r["target_depth"]: r for r in cand_summary.get("prefill") or [] if isinstance(r, dict) and "target_depth" in r
    }
    pref_rows: list[dict] = []
    for depth in sorted(set(b_pref) & set(c_pref)):
        br, cr = b_pref[depth], c_pref[depth]
        pref_rows.append(
            {
                "target_depth": depth,
                "base_pp_tps": br.get("pp_tps_med"),
                "cand_pp_tps": cr.get("pp_tps_med"),
                "delta": _rel_delta(br.get("pp_tps_med"), cr.get("pp_tps_med")),
            }
        )

    throughput_deltas: list[tuple[str, float]] = []
    if ss_decode_delta is not None:
        throughput_deltas.append(("single_stream.decode_tps", ss_decode_delta))
    for r in conc_rows:
        if r["delta"] is not None:
            throughput_deltas.append((f"concurrency.c{r['level']}.aggregate_tps", r["delta"]))
    for r in pref_rows:
        if r["delta"] is not None:
            throughput_deltas.append((f"prefill.{r['target_depth']}.pp_tps", r["delta"]))

    regressions = [name for name, d in throughput_deltas if d <= -bar]
    gains = [name for name, d in throughput_deltas if d >= bar]
    ttft_gain_bar = max(bar, 0.10)
    if ss_ttft_delta is not None and ss_ttft_delta <= -ttft_gain_bar:
        gains.append("single_stream.ttft_p50_ms")
    if problems or not throughput_deltas:
        verdict = "incomplete"
    elif regressions:
        verdict = "worse"
    elif gains:
        verdict = "better"
    else:
        verdict = "no difference"

    return {
        "benchmark": DEFAULT_BENCHMARK,
        "base": base_name,
        "candidate": cand_name,
        "bar": bar,
        "verdict": verdict,
        "single_stream": {
            "base_decode_tps": b_ss.get("decode_tps"),
            "cand_decode_tps": c_ss.get("decode_tps"),
            "decode_delta": ss_decode_delta,
            "base_ttft_p50_ms": b_ss.get("ttft_p50_ms"),
            "cand_ttft_p50_ms": c_ss.get("ttft_p50_ms"),
            "ttft_delta": ss_ttft_delta,
        },
        "concurrency": conc_rows,
        "prefill": pref_rows,
        "gains": gains,
        "regressions": regressions,
        "problems": problems,
    }


def compare_text(report: dict) -> str:
    """Format a BetterBench head-to-head comparison report as Markdown."""
    base, cand = report["base"], report["candidate"]
    lines = [
        f"### BetterBench comparison (`{cand}` vs `{base}`, bar {report['bar'] * 100:.1f}%): {report['verdict']}",
        "",
        f"| Metric | {base} | {cand} | Delta |",
        "|---|---:|---:|---:|",
    ]
    ss = report.get("single_stream") or {}
    if ss.get("base_decode_tps") is not None or ss.get("cand_decode_tps") is not None:
        delta = f"{ss['decode_delta'] * 100:+.1f}%" if ss.get("decode_delta") is not None else "-"
        lines.append(
            f"| single_stream decode (tok/s) | {ss.get('base_decode_tps', '-')} | "
            f"{ss.get('cand_decode_tps', '-')} | {delta} |"
        )
    if ss.get("base_ttft_p50_ms") is not None or ss.get("cand_ttft_p50_ms") is not None:
        delta = f"{ss['ttft_delta'] * 100:+.1f}%" if ss.get("ttft_delta") is not None else "-"
        lines.append(
            f"| single_stream TTFT p50 (ms) | {ss.get('base_ttft_p50_ms', '-')} | "
            f"{ss.get('cand_ttft_p50_ms', '-')} | {delta} |"
        )
    for row in report.get("concurrency") or ():
        delta = f"{row['delta'] * 100:+.1f}%" if row.get("delta") is not None else "-"
        lines.append(
            f"| concurrency c{row['level']} agg (tok/s) | {row.get('base_aggregate_tps', '-')} | "
            f"{row.get('cand_aggregate_tps', '-')} | {delta} |"
        )
    for row in report.get("prefill") or ():
        delta = f"{row['delta'] * 100:+.1f}%" if row.get("delta") is not None else "-"
        lines.append(
            f"| prefill {row['target_depth']} (tok/s) | {row.get('base_pp_tps', '-')} | "
            f"{row.get('cand_pp_tps', '-')} | {delta} |"
        )
    for prob in report.get("problems") or ():
        lines.append(f"PROBLEM: {prob}")
    return "\n".join(lines)


def run(command: str, url: str, model: str, out: Path, extra_args: list[str] | None = None) -> Path:
    """Run BetterBench COMMAND with {url}, {model}, and {out} filled in, plus extra_args."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    base_url = url.rstrip("/")
    argv = [
        part.replace("{url}", base_url).replace("{model}", model).replace("{out}", str(out))
        for part in shlex.split(command)
    ]
    if extra_args:
        argv.extend(extra_args)
    code = subprocess.run(argv).returncode
    if code or not out.is_file():
        wrote = "" if out.is_file() else f" and wrote no {out.name}"
        raise ValueError(f"the BetterBench runner exited {code}{wrote}")
    return out


def mock_results(model: str, tps: float = 200.0) -> dict:
    """Generate a deterministic synthetic BetterBench schema-2 JSON document for --mock runs."""
    single_stream = {}
    for i, cat in enumerate(MOCK_CATEGORIES):
        scale = 0.96 + (i % 5) * 0.02
        single_stream[cat] = [
            {"ok": True, "decode_tps": round(tps * scale, 2), "ttft_ms": round(24.0 + i * 1.5, 2)},
            {"ok": True, "decode_tps": round(tps * (scale + 0.01), 2), "ttft_ms": round(26.0 + i * 1.5, 2)},
        ]
    concurrency = []
    for level, eff in ((1, 1.0), (2, 0.94), (4, 0.86), (8, 0.75)):
        per_req = round(tps * eff, 2)
        agg = round(per_req * level, 2)
        concurrency.append(
            {
                "level": level,
                "requests": level * 2,
                "ok": level * 2,
                "wall_s": round(256.0 * (level * 2) / agg, 3),
                "aggregate_tps": agg,
                "ttft_ms": [round(25.0 + level * 4.0, 2)] * (level * 2),
                "decode_tps": [per_req] * (level * 2),
            }
        )
    prefill = []
    for depth, pp_scale in ((2000, 60.0), (8000, 90.0), (16000, 100.0), (32000, 105.0)):
        pp_tps = round(tps * pp_scale, 2)
        ttft = round(depth / pp_tps * 1000.0, 2)
        prefill.append(
            {
                "target_depth": depth,
                "prompt_tokens": [depth, depth],
                "ttft_ms": [ttft, round(ttft * 1.02, 2)],
                "pp_tps": [pp_tps, round(pp_tps * 0.98, 2)],
            }
        )
    return {
        "schema": 2,
        "betterbench_version": "0.0.0-mock",
        "corpus_version": "mock-v1",
        "model": model,
        "single_stream": single_stream,
        "concurrency": concurrency,
        "prefill": prefill,
    }


def text(summary: dict) -> str:
    """Concise multi-line human summary of a BetterBench summary dict."""
    lines: list[str] = []
    ss = summary.get("single_stream")
    if isinstance(ss, dict):
        dec = f"{ss['decode_tps']:.1f} tok/s" if isinstance(ss.get("decode_tps"), (int, float)) else "-"
        ttft = f"{ss['ttft_p50_ms']:.1f} ms" if isinstance(ss.get("ttft_p50_ms"), (int, float)) else "-"
        lines.append(f"single_stream  decode {dec}, ttft p50 {ttft} ({ss['ok']}/{ss['total']} ok)")
        cats = [f"{k} {v:.1f}" for k, v in ss.get("by_category", {}).items() if isinstance(v, (int, float))]
        if cats:
            lines.append("  categories   " + ", ".join(cats))
    conc = summary.get("concurrency") or []
    if conc:
        parts = [
            f"c{r['level']} {r['aggregate_tps']:.1f} agg ({r['decode_tps_med']:.1f}/req)"
            for r in conc
            if isinstance(r.get("aggregate_tps"), (int, float)) and isinstance(r.get("decode_tps_med"), (int, float))
        ]
        if parts:
            lines.append("concurrency    " + ", ".join(parts))
    pref = summary.get("prefill") or []
    if pref:
        parts = [
            f"{r['target_depth']} {r['pp_tps_med']:.0f} tok/s"
            for r in pref
            if isinstance(r.get("pp_tps_med"), (int, float))
        ]
        if parts:
            lines.append("prefill        " + ", ".join(parts))
    return "\n".join(lines) or "betterbench: no metrics"


def _default_head(model: str, mock: bool, head_json: str | None) -> dict:
    if head_json:
        return json.loads(head_json)
    return {
        "kit": f"recipe-kit-{__version__}",
        "dev": bool(mock),
        "recipe": model,
        "machine": {
            "gpu_sku": "mock-gpu" if mock else "host",
            "gpu_count": 1,
            "power_cap_w": None,
            "card_topology": "mock" if mock else "single",
            "tp": 1,
            "pp": 1,
            "arch": platform.machine(),
        },
    }


def _add_common_args(sub) -> None:
    sub.add_argument("files", type=Path, nargs="*", help="Existing BetterBench schema-v2 JSON files to summarize")
    sub.add_argument("--url", help="Running OpenAI-compatible server base URL for a BetterBench run")
    sub.add_argument("--model", default="mock", help="Served model name (default: mock)")
    sub.add_argument(
        "--runner",
        default=os.environ.get(RUNNER_ENV) or DEFAULT_RUNNER,
        help=f"BetterBench runner template with {{url}}, {{model}}, {{out}} (default: {DEFAULT_RUNNER})",
    )
    sub.add_argument("--target", default="default", help="Target label recorded in receipts (default: default)")
    sub.add_argument(
        "--compare", type=Path, nargs=2, metavar=("BASE", "CAND"), help="Compare two BetterBench JSON/receipts"
    )
    sub.add_argument(
        "--compare-urls",
        nargs=2,
        metavar=("BASE_URL", "CAND_URL"),
        help="Run BetterBench head-to-head against two live OpenAI-compatible server URLs",
    )
    sub.add_argument("--base-name", default="baseline", help="Baseline label for comparison (default: baseline)")
    sub.add_argument("--cand-name", default="candidate", help="Candidate label for comparison (default: candidate)")
    sub.add_argument("--bar", type=float, default=0.03, help="Minimum relative change to decide (default: 0.03)")
    sub.add_argument("--mock", action="store_true", help="Generate deterministic mock BetterBench schema-2 results")
    sub.add_argument("--compare-mock", action="store_true", help="Compare two mock BetterBench runs head-to-head")
    sub.add_argument("--mock-tps", type=float, default=200.0, help="Mock single-stream decode tok/s (default: 200)")
    sub.add_argument("--mock-base-tps", type=float, default=180.0, help="Mock baseline tok/s when comparing")
    sub.add_argument("--mock-cand-tps", type=float, default=220.0, help="Mock candidate tok/s when comparing")
    sub.add_argument("--out", type=Path, help="Write JSON summary, raw output, or comparison report here")
    sub.add_argument("--receipt", type=Path, help="Write a verified betterbench or betterbench-compare receipt here")
    sub.add_argument("--head", help="Optional receipt header JSON (kit, dev, recipe, machine)")
    sub.add_argument(
        "--extra-arg", action="append", default=[], help="Extra argument forwarded to the BetterBench runner"
    )


def add_parser(commands) -> None:
    sub = commands.add_parser(
        "betterbench",
        help="Run, summarize, or compare BetterBench schema-v2 speed benchmarks (default standard benchmark).",
    )
    sub.set_defaults(run=run_cli)
    _add_common_args(sub)

    bench_sub = commands.add_parser(
        "bench",
        help="Default speed and head-to-head comparison benchmark (BetterBench by default; no biased benchmarks).",
    )
    bench_sub.set_defaults(run=run_bench_cli)
    bench_sub.add_argument(
        "--benchmark",
        default=DEFAULT_BENCHMARK,
        help="Benchmark suite to run (default: betterbench; non-default requires --allow-custom-benchmark)",
    )
    bench_sub.add_argument(
        "--allow-custom-benchmark",
        action="store_true",
        help="Explicitly approve a non-BetterBench custom benchmark (required when --benchmark != betterbench)",
    )
    _add_common_args(bench_sub)


def run_bench_cli(args) -> int:
    suite = (args.benchmark or DEFAULT_BENCHMARK).strip().lower()
    if suite != DEFAULT_BENCHMARK:
        if not args.allow_custom_benchmark:
            raise ValueError(
                f"benchmark {suite!r} rejected: BetterBench is the required default unbiased benchmark for speed "
                "checks and comparisons; pass --allow-custom-benchmark only when explicitly approved"
            )
        raise ValueError(
            f"approved custom benchmark {suite!r}: invoke its dedicated harness directly (e.g. `recipe_testkit abba`)"
        )
    return run_cli(args)


def run_cli(args) -> int:
    if args.compare:
        base_sum = load_summary(args.compare[0])
        cand_sum = load_summary(args.compare[1])
        return _finish_compare(args, base_sum, cand_sum)

    if args.compare_urls or args.compare_mock:
        if args.compare_urls:
            with tempfile.TemporaryDirectory(prefix="rk-betterbench-") as tmp:
                base_raw = run(args.runner, args.compare_urls[0], args.model, Path(tmp) / "base.json", args.extra_arg)
                cand_raw = run(args.runner, args.compare_urls[1], args.model, Path(tmp) / "cand.json", args.extra_arg)
                base_sum = summarize(load(base_raw))
                cand_sum = summarize(load(cand_raw))
        else:
            base_sum = summarize(mock_results(args.model, tps=args.mock_base_tps))
            cand_sum = summarize(mock_results(args.model, tps=args.mock_cand_tps))
        return _finish_compare(args, base_sum, cand_sum)

    if args.url or args.mock:
        if args.mock:
            doc = mock_results(args.model, tps=args.mock_tps)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(doc, indent=1) + "\n")
            summary = summarize(doc)
        else:
            with tempfile.TemporaryDirectory(prefix="rk-betterbench-") as tmp:
                raw_out = args.out or (Path(tmp) / "betterbench.json")
                run(args.runner, args.url, args.model, raw_out, args.extra_arg)
                summary = summarize(load(raw_out))
        print(text(summary))
        if args.receipt:
            head = _default_head(args.model, args.mock, args.head)
            receipt.write(args.receipt, "betterbench", head, {"target": args.target, "summary": summary})
        return 0

    if not args.files:
        raise ValueError("pass --url URL, --mock, --compare BASE CAND, --compare-urls URL_A URL_B, or JSON file(s)")

    out = {path.stem: summarize(load(path)) for path in args.files}
    rendered = json.dumps(out, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n")
    print(rendered)
    return 0


def _finish_compare(args, base_sum: dict, cand_sum: dict) -> int:
    report = compare(base_sum, cand_sum, base_name=args.base_name, cand_name=args.cand_name, bar=args.bar)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(compare_text(report))
    if args.receipt:
        head = _default_head(args.model, bool(args.mock or args.compare_mock), args.head)
        receipt.write(
            args.receipt,
            "betterbench-compare",
            head,
            {
                "base": args.base_name,
                "candidate": args.cand_name,
                "verdict": report["verdict"],
                "comparison": report,
            },
        )
    return 0 if report["verdict"] in ("better", "no difference", "worse") else 1
