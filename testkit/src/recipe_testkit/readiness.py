"""Unified live readiness suite: tool calling, multi-turn prefix cache, and cold prefill utilization."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .gates import GateResult
from .prefill_utilization_check import PrefillUtilizationConfig, run_prefill_utilization_check
from .prefix_cache_check import PrefixCacheConfig, run_prefix_cache_check
from .tool_call_check import ToolCallConfig, run_tool_call_check

SCHEMA = 1
CHECK_NAMES = ("tool_call", "prefix_cache", "prefill_utilization")


@dataclass(frozen=True)
class ReadinessConfig:
    tool_call: ToolCallConfig = field(default_factory=ToolCallConfig)
    prefix_cache: PrefixCacheConfig = field(default_factory=PrefixCacheConfig)
    prefill_utilization: PrefillUtilizationConfig = field(default_factory=PrefillUtilizationConfig)
    enabled: tuple[str, ...] = CHECK_NAMES
    mock: bool = False


def resolve_checks(only: str = "", skip: str = "") -> tuple[str, ...]:
    """Select an ordered subset of readiness checks from --only and --skip lists."""
    names = [n.strip() for n in only.split(",") if n.strip()] if only else list(CHECK_NAMES)
    skipped = {n.strip() for n in skip.split(",") if n.strip()}
    unknown = [n for n in (*names, *skipped) if n not in CHECK_NAMES]
    if unknown:
        raise ValueError(f"unknown readiness checks {unknown}: choose from {', '.join(CHECK_NAMES)}")
    chosen = tuple(n for n in CHECK_NAMES if n in names and n not in skipped)
    if not chosen:
        raise ValueError("no readiness checks selected")
    return chosen


def run_readiness(
    url: str,
    model: str,
    cfg: ReadinessConfig | None = None,
    telemetry_sampler: Callable[[], list[dict]] | None = None,
) -> dict:
    """Execute the default readiness checks against URL and return a schema-1 readiness report."""
    cfg = cfg or ReadinessConfig()
    checks: dict[str, dict] = {}
    for name in cfg.enabled:
        if name == "tool_call":
            tc_cfg = ToolCallConfig(**{**asdict(cfg.tool_call), "mock": cfg.mock or cfg.tool_call.mock})
            checks[name] = run_tool_call_check(url, model, tc_cfg)
        elif name == "prefix_cache":
            pc_cfg = PrefixCacheConfig(**{**asdict(cfg.prefix_cache), "mock": cfg.mock or cfg.prefix_cache.mock})
            checks[name] = run_prefix_cache_check(url, model, pc_cfg)
        elif name == "prefill_utilization":
            pu_cfg = PrefillUtilizationConfig(
                **{**asdict(cfg.prefill_utilization), "mock": cfg.mock or cfg.prefill_utilization.mock}
            )
            checks[name] = run_prefill_utilization_check(url, model, pu_cfg, telemetry_sampler=telemetry_sampler)
    passed = bool(checks) and all(c.get("passed") for c in checks.values())
    return {
        "schema": SCHEMA,
        "verdict": "PASS" if passed else "FAIL",
        "mock": cfg.mock,
        "model": model,
        "checks": checks,
    }


def gate(url: str, model: str | None = None, mock: bool = False) -> GateResult:
    """Run readiness as a served verification gate returning a GateResult."""
    doc = run_readiness(url, model or "mock", ReadinessConfig(mock=mock))
    passed = doc["verdict"] == "PASS"
    ok_count = sum(1 for c in doc["checks"].values() if c.get("passed"))
    total = len(doc["checks"])
    bad = [
        f"{name}: {(c.get('failures') or ['failed'])[0]}" for name, c in doc["checks"].items() if not c.get("passed")
    ]
    line = f"{ok_count}/{total} checks" + ("; " + "; ".join(bad[:3]) if bad else "")
    return GateResult("readiness", passed, line, metrics={"passed": ok_count, "total": total})


def load(path: Path) -> dict:
    """Load and validate a schema-1 readiness.json document."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise ValueError(f"{path}: {err}") from None
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: readiness document must be a JSON object")
    if type(doc.get("schema")) is not int or doc["schema"] < 1:
        raise ValueError(f"{path}: readiness requires integer schema >= 1")
    if doc.get("verdict") not in ("PASS", "FAIL"):
        raise ValueError(f"{path}: verdict must be PASS or FAIL")
    checks = doc.get("checks")
    if not isinstance(checks, dict) or not checks:
        raise ValueError(f"{path}: missing checks object")
    for name, check in checks.items():
        if name not in CHECK_NAMES or not isinstance(check, dict) or type(check.get("passed")) is not bool:
            raise ValueError(f"{path}: invalid check entry {name!r}")
    return doc


def text(doc: dict) -> str:
    """Concise human summary of a readiness report."""
    lines = [f"readiness: {doc.get('verdict')} (model={doc.get('model')}, mock={bool(doc.get('mock'))})"]
    checks = doc.get("checks") or {}
    for name in CHECK_NAMES:
        if name not in checks:
            continue
        c = checks[name]
        tag = "PASS" if c.get("passed") else "FAIL"
        if not c.get("passed"):
            detail = "; ".join(c.get("failures") or ["failed"])
        elif name == "tool_call":
            detail = (
                f"{c.get('cases_passed', 0)}/{c.get('cases_total', 0)} matrix cases ({c.get('duration_s', 0):.2f}s)"
            )
        elif name == "prefix_cache":
            ratios = c.get("ratios") or {}
            detail = (
                f"t2/t1={ratios.get('turn2_vs_turn1_ttft')}, t3/t1={ratios.get('turn3_vs_turn1_ttft')} "
                f"({c.get('duration_s', 0):.2f}s)"
            )
        else:
            telem = c.get("telemetry_summary") or {}
            detail = (
                f"drop={c.get('drop_ratio')}x, tdp_peak={telem.get('tdp_pct_peak')}% ({c.get('duration_s', 0):.2f}s)"
            )
        lines.append(f"  {tag}  {name:20s}  {detail}")
        for warn in c.get("warnings") or ():
            lines.append(f"        WARN: {warn}")
    return "\n".join(lines)


def add_parser(commands) -> None:
    sub = commands.add_parser(
        "readiness",
        help="Run default readiness checks: tool calling, prefix cache, and cold prefill utilization.",
    )
    sub.set_defaults(run=run_cli)
    sub.add_argument("--url", help="Running OpenAI-compatible server base URL")
    sub.add_argument("--model", default="mock", help="Served model name")
    sub.add_argument("--only", default="", help=f"Comma-separated subset: {', '.join(CHECK_NAMES)}")
    sub.add_argument("--skip", default="", help=f"Comma-separated checks to skip: {', '.join(CHECK_NAMES)}")
    sub.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens for tool probes")
    sub.add_argument("--with-opencode", action="store_true", help="Run optional real opencode CLI 3-task smoke")
    sub.add_argument("--require-opencode", action="store_true", help="Fail if opencode smoke is skipped or fails")
    sub.add_argument("--prefix-tokens", type=int, default=6144, help="Shared prefix size for prefix_cache")
    sub.add_argument("--warm-ttft-ratio-max", type=float, default=0.5, help="Max warm/cold TTFT ratio")
    sub.add_argument("--depths", default="2048,8192,16384,32768", help="Comma-separated cold prefill depths")
    sub.add_argument("--min-tdp-pct", type=float, default=50.0, help="Min GPU TDP%% at high util")
    sub.add_argument("--max-prefill-drop-ratio", type=float, default=2.5, help="Max 2K->32K tok/s drop")
    sub.add_argument("--warn-only-power", action="store_true", help="Warn instead of failing on low GPU TDP%%")
    sub.add_argument("--mock", action="store_true", help="Run against the local stand-in server, no GPU")
    sub.add_argument("--out", type=Path, help="Write readiness.json here")


def run_cli(args) -> int:
    from .mock.server import Mock

    enabled = resolve_checks(args.only, args.skip)
    depths = tuple(int(d.strip()) for d in args.depths.split(",") if d.strip())
    cfg = ReadinessConfig(
        tool_call=ToolCallConfig(
            max_tokens=args.max_tokens,
            with_opencode=bool(args.with_opencode or args.require_opencode),
            require_opencode=bool(args.require_opencode),
            mock=args.mock,
        ),
        prefix_cache=PrefixCacheConfig(
            prefix_tokens=args.prefix_tokens,
            warm_ttft_ratio_max=args.warm_ttft_ratio_max,
            mock=args.mock,
        ),
        prefill_utilization=PrefillUtilizationConfig(
            depths=depths,
            min_tdp_pct=args.min_tdp_pct,
            max_prefill_drop_ratio=args.max_prefill_drop_ratio,
            fail_on_underutilized_power=not args.warn_only_power,
            mock=args.mock,
        ),
        enabled=enabled,
        mock=args.mock,
    )
    if args.mock:
        with Mock(
            name=args.model, delay=0.002, together_s=0.02, chunk_delay=0.0002, cache_words=2000, prefill_tps=4000.0
        ) as m:
            doc = run_readiness(m.url, args.model, cfg)
    else:
        if not args.url:
            raise ValueError("pass --url URL or --mock")
        doc = run_readiness(args.url, args.model, cfg)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(text(doc))
    return 0 if doc["verdict"] == "PASS" else 1
