"""BetterBench schema-v2 results: load, summarize, mock generation, and runner hook."""

from __future__ import annotations

import json
import shlex
import statistics
import subprocess
from pathlib import Path

RUNNER_ENV = "RECIPE_BETTERBENCH_RUNNER"
DEFAULT_RUNNER = "betterbench run --no-update-check --endpoint {url}/v1 --model {model} --out {out}"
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


def add_parser(commands) -> None:
    sub = commands.add_parser("betterbench", help="Summarize BetterBench schema-v2 results JSON files.")
    sub.set_defaults(run=run_summarize)
    sub.add_argument("files", type=Path, nargs="+", help="BetterBench results.json files")
    sub.add_argument("--out", type=Path, help="Also write the JSON summary here")


def run_summarize(args) -> int:
    out = {path.stem: summarize(load(path)) for path in args.files}
    rendered = json.dumps(out, indent=1)
    if args.out:
        args.out.write_text(rendered + "\n")
    print(rendered)
    return 0
