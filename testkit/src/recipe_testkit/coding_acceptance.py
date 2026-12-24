"""Coding-workflow and multi-chat acceptance gates (Gates A-D) with engine-agnostic metrics discovery."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .coding_acceptance_io import (
    TOOL_DEFS,
    disconnect_probe,
    http_get,
    needle_prompt,
    run_opencode_probe,
    stream_chat,
)
from .gates import GateResult
from .prefill_utilization_check import PrefillUtilizationConfig, run_prefill_utilization_check
from .prefix_cache_check import PrefixCacheConfig, run_prefix_cache_check
from .tool_call_check import ToolCallConfig, run_tool_call_check

SCHEMA = 1
GATE_NAMES = ("tool_calling", "multi_chat", "nvme_kv", "observability")
READINESS_GATES = ("tool_call_matrix", "prefix_cache", "prefill_utilization")
ALL_GATES = (*GATE_NAMES, *READINESS_GATES)
DEFAULT_METRIC_PREFIX = "rk:"


@dataclass(frozen=True)
class Config:
    sessions: int = 2
    prompt_tokens: int = 16384
    spill_sessions: int = 2
    spill_tokens: int = 8192
    max_tokens: int = 512
    timeout_s: float = 300.0
    interleave_delay_s: float = 0.05
    disconnect_after_s: float = 0.05
    max_interleaved_ttft_s: float = 10.0
    min_interleaved_decode_tps: float = 10.0
    min_tiered_prefill_tps: float = 100.0
    min_tiered_decode_tps: float = 15.0
    require_parallel_tools: bool = False
    require_metrics: bool = True
    metrics_prefix: str = DEFAULT_METRIC_PREFIX
    run_opencode: bool = False
    require_opencode: bool = False
    include_readiness: bool = True
    cold_url: str | None = None
    mock: bool = False


def gate_tool_calling(url: str, model: str, cfg: Config) -> dict:
    """Gate A: streaming OpenAI tools, valid JSON arguments, role=tool round-trip, parallel calls."""
    t0 = time.perf_counter()
    failures: list[str] = []
    turn1 = stream_chat(
        url,
        model,
        {
            "messages": [{"role": "user", "content": "Call read_file with path='README.md' to inspect the project."}],
            "tools": TOOL_DEFS,
            "temperature": 0.0,
            "max_tokens": cfg.max_tokens,
        },
        cfg.timeout_s,
    )
    valid_json_calls = 0
    calls = turn1.get("tool_calls") or []
    if not turn1.get("ok"):
        failures.append(f"turn1 failed: {turn1.get('error')}")
    elif turn1.get("finish_reason") != "tool_calls" or not calls:
        failures.append(f"turn1 expected tool_calls, got finish={turn1.get('finish_reason')} calls={len(calls)}")
    else:
        for tc in calls:
            name = (tc.get("function") or {}).get("name", "")
            raw_args = (tc.get("function") or {}).get("arguments", "")
            try:
                parsed = json.loads(raw_args) if raw_args else {}
                if name and isinstance(parsed, dict):
                    valid_json_calls += 1
                else:
                    failures.append(f"invalid tool call payload: name={name!r}")
            except ValueError as err:
                failures.append(f"malformed tool call JSON for {name!r}: {err}")

    roundtrip_ok = False
    if calls and not failures:
        assistant_msg = {"role": "assistant", "content": None, "tool_calls": calls}
        tool_msgs = [
            {"role": "tool", "tool_call_id": tc.get("id") or f"call_{i}", "content": "Project marker: READY-4242"}
            for i, tc in enumerate(calls)
        ]
        turn2 = stream_chat(
            url,
            model,
            {
                "messages": [
                    {"role": "user", "content": "Call read_file with path='README.md' to inspect the project."},
                    assistant_msg,
                    *tool_msgs,
                ],
                "tools": TOOL_DEFS,
                "temperature": 0.0,
                "max_tokens": cfg.max_tokens,
            },
            cfg.timeout_s,
        )
        roundtrip_ok = (
            bool(turn2.get("ok"))
            and turn2.get("finish_reason") in ("stop", "length")
            and bool((turn2.get("content") or "").strip())
        )
        if not roundtrip_ok:
            failures.append(
                f"turn2 tool round-trip failed: finish={turn2.get('finish_reason')} err={turn2.get('error')}"
            )

    parallel = stream_chat(
        url,
        model,
        {
            "messages": [
                {
                    "role": "user",
                    "content": "In a single turn, call BOTH list_dir(path='.') AND read_file(path='README.md').",
                }
            ],
            "tools": TOOL_DEFS,
            "temperature": 0.0,
            "max_tokens": cfg.max_tokens,
        },
        cfg.timeout_s,
    )
    if not parallel.get("ok"):
        failures.append(f"parallel tool probe failed: {parallel.get('error')}")
    p_valid = 0
    for tc in parallel.get("tool_calls") or []:
        try:
            if isinstance(json.loads((tc.get("function") or {}).get("arguments") or "{}"), dict):
                p_valid += 1
        except ValueError:
            failures.append("malformed JSON in parallel tool call")
    if cfg.require_parallel_tools and p_valid < 2:
        failures.append(f"parallel probe emitted {p_valid} valid calls (need >= 2)")

    opencode_res = (
        run_opencode_probe(url, model, cfg.timeout_s) if cfg.run_opencode else {"ran": False, "status": "skipped"}
    )
    if cfg.require_opencode and opencode_res.get("status") != "passed":
        failures.append(f"opencode probe did not pass: {opencode_res.get('status')}")

    return {
        "passed": not failures,
        "duration_s": round(time.perf_counter() - t0, 3),
        "turn1_calls": len(calls),
        "valid_json_calls": valid_json_calls,
        "roundtrip_ok": roundtrip_ok,
        "parallel_calls": p_valid,
        "opencode": opencode_res,
        "failures": failures,
    }


def gate_multi_chat(url: str, model: str, cfg: Config) -> dict:
    """Gate B: multi-slot long-context needle recall, interleaved decode fairness, and disconnect abort."""
    t0 = time.perf_counter()
    failures: list[str] = []
    n_sessions = max(2, cfg.sessions)
    prompt_len = min(cfg.prompt_tokens, 256) if cfg.mock else cfg.prompt_tokens
    long_results: list[dict | None] = [None] * n_sessions
    short_result: list[dict | None] = [None]
    barrier = threading.Barrier(n_sessions + 1)

    def run_long(idx: int) -> None:
        tag = f"SLOT{idx}-NEEDLE-{7100 + idx}"
        prompt = needle_prompt(tag, prompt_len, f"mc{idx}_{int(t0)}")
        barrier.wait(timeout=30)
        res = stream_chat(
            url,
            model,
            {"messages": [{"role": "user", "content": prompt}], "max_tokens": cfg.max_tokens, "temperature": 0.0},
            cfg.timeout_s,
        )
        res["expected_needle"] = tag
        res["needle_ok"] = bool(res.get("ok")) and tag in (res.get("content") or "")
        long_results[idx] = res

    def run_short() -> None:
        barrier.wait(timeout=30)
        time.sleep(cfg.interleave_delay_s)
        short_result[0] = stream_chat(
            url,
            model,
            {
                "messages": [{"role": "user", "content": "Count from 1 to 12."}],
                "max_tokens": min(cfg.max_tokens, 64),
                "temperature": 0.0,
            },
            cfg.timeout_s,
        )

    threads = [threading.Thread(target=run_long, args=(i,), daemon=True) for i in range(n_sessions)]
    threads.append(threading.Thread(target=run_short, daemon=True))
    for th in threads:
        th.start()
    for th in threads:
        th.join(cfg.timeout_s + 30)

    sessions_ok = 0
    session_metrics = []
    for i, res in enumerate(long_results):
        if res is None or not res.get("ok"):
            failures.append(f"session {i} failed: {None if res is None else res.get('error')}")
            continue
        if not res.get("needle_ok"):
            failures.append(f"session {i} missed needle {res.get('expected_needle')}")
        else:
            sessions_ok += 1
        session_metrics.append(
            {
                "slot": i,
                "prompt_tokens": res.get("prompt_tokens", 0),
                "ttft_s": res.get("ttft_s"),
                "decode_tps": res.get("decode_tps"),
                "needle_ok": res.get("needle_ok"),
            }
        )

    short = short_result[0] or {"ok": False, "error": "interleaved probe did not complete"}
    if not short.get("ok"):
        failures.append(f"interleaved decode failed: {short.get('error')}")
    else:
        if short["ttft_s"] > cfg.max_interleaved_ttft_s:
            failures.append(f"interleaved TTFT {short['ttft_s']}s > {cfg.max_interleaved_ttft_s}s")
        if short["decode_tps"] < cfg.min_interleaved_decode_tps:
            failures.append(f"interleaved decode {short['decode_tps']} tok/s < {cfg.min_interleaved_decode_tps}")

    abort_prompt = needle_prompt("ABORT-CHECK", prompt_len, f"abort_{int(t0)}")
    disconnect_ok = disconnect_probe(url, model, abort_prompt, cfg.disconnect_after_s)
    followup = stream_chat(
        url,
        model,
        {"messages": [{"role": "user", "content": "What is 17*23?"}], "max_tokens": 16, "temperature": 0.0},
        cfg.timeout_s,
    )
    if not disconnect_ok or not followup.get("ok"):
        failures.append(f"post-disconnect recovery failed (health={disconnect_ok}, followup={followup.get('ok')})")

    return {
        "passed": not failures,
        "duration_s": round(time.perf_counter() - t0, 3),
        "sessions_requested": n_sessions,
        "sessions_passed": sessions_ok,
        "prompt_tokens_target": prompt_len,
        "sessions": session_metrics,
        "interleaved": {
            "ok": bool(short.get("ok")),
            "ttft_s": short.get("ttft_s"),
            "decode_tps": short.get("decode_tps"),
        },
        "disconnect_recovery_ok": bool(disconnect_ok and followup.get("ok")),
        "failures": failures,
    }


def gate_nvme_kv(url: str, model: str, cfg: Config) -> dict:
    """Gate C: hot device KV vs forced-cold tiered KV parity and prefill/decode throughput floors."""
    t0 = time.perf_counter()
    failures: list[str] = []
    prompt_len = min(cfg.prompt_tokens, 256) if cfg.mock else min(cfg.prompt_tokens, 16384)
    spill_len = min(cfg.spill_tokens, 256) if cfg.mock else cfg.spill_tokens
    tag = "TIERED-NEEDLE-9041"
    prompt = needle_prompt(tag, prompt_len, "nvme_parity_fixed")
    req_body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": cfg.max_tokens,
        "temperature": 0.0,
        "seed": 42,
    }
    hot = stream_chat(url, model, req_body, cfg.timeout_s)
    if not hot.get("ok"):
        failures.append(f"hot pass failed: {hot.get('error')}")
    elif tag not in (hot.get("content") or ""):
        failures.append("hot pass missed needle")

    cold_target = cfg.cold_url or url
    if not cfg.cold_url:
        for i in range(max(1, cfg.spill_sessions)):
            filler = needle_prompt(f"SPILL-{i}", spill_len, f"spill_{i}_{int(t0)}")
            spill = stream_chat(
                url,
                model,
                {"messages": [{"role": "user", "content": filler}], "max_tokens": 8, "temperature": 0.0},
                cfg.timeout_s,
            )
            if not spill.get("ok"):
                failures.append(f"spill session {i} failed: {spill.get('error')}")

    cold = stream_chat(cold_target, model, req_body, cfg.timeout_s)
    if not cold.get("ok"):
        failures.append(f"cold tiered pass failed: {cold.get('error')}")
    elif tag not in (cold.get("content") or ""):
        failures.append("cold tiered pass missed needle")

    sha_match: bool | None = None
    if hot.get("token_sha") and cold.get("token_sha"):
        sha_match = hot["token_sha"] == cold["token_sha"]
        if not sha_match:
            failures.append(f"hot/cold token_sha mismatch ({hot['token_sha'][:12]} != {cold['token_sha'][:12]})")
    elif hot.get("ok") and cold.get("ok") and (hot.get("content") or "").strip() != (cold.get("content") or "").strip():
        failures.append("hot/cold deterministic content mismatch")

    if cold.get("ok"):
        if cold["decode_tps"] < cfg.min_tiered_decode_tps:
            failures.append(f"tiered decode {cold['decode_tps']} tok/s < {cfg.min_tiered_decode_tps}")
        if cold.get("prompt_tokens", 0) > 0 and cold["prefill_tps"] < cfg.min_tiered_prefill_tps:
            failures.append(f"tiered prefill {cold['prefill_tps']} tok/s < {cfg.min_tiered_prefill_tps}")

    return {
        "passed": not failures,
        "duration_s": round(time.perf_counter() - t0, 3),
        "hot": {
            "ok": bool(hot.get("ok")),
            "prefill_tps": hot.get("prefill_tps"),
            "decode_tps": hot.get("decode_tps"),
            "ttft_s": hot.get("ttft_s"),
        },
        "cold": {
            "ok": bool(cold.get("ok")),
            "prefill_tps": cold.get("prefill_tps"),
            "decode_tps": cold.get("decode_tps"),
            "ttft_s": cold.get("ttft_s"),
        },
        "sha_match": sha_match,
        "failures": failures,
    }


def gate_observability(url: str, cfg: Config) -> dict:
    """Gate D: /health, /v1/models, and Prometheus /metrics exposition check."""
    t0 = time.perf_counter()
    failures: list[str] = []
    h_status, _ = http_get(url, "/health", timeout=15.0)
    health_path = "/health"
    if h_status != 200:
        h_status, _ = http_get(url, "/healthz", timeout=15.0)
        health_path = "/healthz"
    if h_status != 200:
        failures.append(f"health check returned HTTP {h_status}")

    m_status, m_body = http_get(url, "/v1/models", timeout=15.0)
    models_ok = False
    if m_status == 200:
        try:
            models_ok = isinstance(json.loads(m_body).get("data"), list)
        except ValueError:
            models_ok = False
    if not models_ok:
        failures.append(f"/v1/models check failed (HTTP {m_status})")

    p_status, p_body = http_get(url, "/metrics", timeout=15.0)
    prefix = cfg.metrics_prefix
    series = [
        line
        for line in p_body.splitlines()
        if line and not line.startswith("#") and (not prefix or line.startswith(prefix))
    ]
    metrics_ok = p_status == 200 and len(series) >= 1
    if cfg.require_metrics and not metrics_ok:
        failures.append(f"/metrics missing {prefix or 'Prometheus'} series (HTTP {p_status}, count={len(series)})")

    return {
        "passed": not failures,
        "duration_s": round(time.perf_counter() - t0, 3),
        "health_ok": h_status == 200,
        "health_path": health_path,
        "models_ok": models_ok,
        "metrics_ok": metrics_ok,
        "metrics_prefix": prefix,
        "metrics_count": len(series),
        "failures": failures,
    }


def run_all(url: str, model: str, cfg: Config | None = None) -> dict:
    """Execute Gates A-D and optional readiness checks against URL."""
    cfg = cfg or Config()
    gates = {
        "tool_calling": gate_tool_calling(url, model, cfg),
        "multi_chat": gate_multi_chat(url, model, cfg),
        "nvme_kv": gate_nvme_kv(url, model, cfg),
        "observability": gate_observability(url, cfg),
    }
    if cfg.include_readiness:
        gates["tool_call_matrix"] = run_tool_call_check(
            url,
            model,
            ToolCallConfig(
                max_tokens=cfg.max_tokens,
                timeout_s=cfg.timeout_s,
                require_parallel_tools=cfg.require_parallel_tools,
                with_opencode=False,
                mock=cfg.mock,
            ),
        )
        gates["prefix_cache"] = run_prefix_cache_check(
            url,
            model,
            PrefixCacheConfig(timeout_s=cfg.timeout_s, mock=cfg.mock),
        )
        gates["prefill_utilization"] = run_prefill_utilization_check(
            url,
            model,
            PrefillUtilizationConfig(timeout_s=cfg.timeout_s, mock=cfg.mock),
        )
    passed = all(g["passed"] for g in gates.values())
    thresholds = {k: v for k, v in asdict(cfg).items() if k not in ("cold_url", "mock")}
    return {
        "schema": SCHEMA,
        "verdict": "PASS" if passed else "FAIL",
        "mock": cfg.mock,
        "model": model,
        "thresholds": thresholds,
        "gates": gates,
    }


def gate(url: str, model: str | None = None, mock: bool = False) -> GateResult:
    """Run coding acceptance Gates A-D as a served verification gate returning a GateResult."""
    cfg = Config(include_readiness=False, mock=mock)
    doc = run_all(url, model or "mock", cfg)
    passed = doc["verdict"] == "PASS"
    ok_count = sum(1 for g in doc["gates"].values() if g.get("passed"))
    total = len(doc["gates"])
    bad = [f"{name}: {(g.get('failures') or ['failed'])[0]}" for name, g in doc["gates"].items() if not g.get("passed")]
    line = f"{ok_count}/{total} gates" + ("; " + "; ".join(bad[:3]) if bad else "")
    return GateResult("coding_acceptance", passed, line, metrics={"passed": ok_count, "total": total})


def load(path: Path) -> dict:
    """Load and validate a coding-acceptance.json document."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise ValueError(f"{path}: {err}") from None
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: coding-acceptance document must be a JSON object")
    if type(doc.get("schema")) is not int or doc["schema"] < 1:
        raise ValueError(f"{path}: coding-acceptance requires integer schema >= 1")
    if doc.get("verdict") not in ("PASS", "FAIL"):
        raise ValueError(f"{path}: verdict must be PASS or FAIL")
    gates = doc.get("gates")
    if not isinstance(gates, dict):
        raise ValueError(f"{path}: missing gates object")
    for name in GATE_NAMES:
        g = gates.get(name)
        if not isinstance(g, dict) or type(g.get("passed")) is not bool:
            raise ValueError(f"{path}: gate {name!r} must be an object with boolean passed")
    return doc


def text(doc: dict) -> str:
    """Concise multi-line human summary of a coding-acceptance report."""
    lines = [f"coding-acceptance: {doc.get('verdict')} (model={doc.get('model')}, mock={bool(doc.get('mock'))})"]
    gates = doc.get("gates") or {}
    for name in ALL_GATES:
        if name not in gates:
            continue
        g = gates[name] or {}
        tag = "PASS" if g.get("passed") else "FAIL"
        detail = "; ".join(g.get("failures") or []) if not g.get("passed") else f"{g.get('duration_s', 0):.2f}s"
        lines.append(f"  {tag}  {name:20s}  {detail}")
    return "\n".join(lines)


def add_parser(commands) -> None:
    sub = commands.add_parser("coding-acceptance", help="Run Gates A-D (tool calling, multi-chat, NVMe KV, /metrics).")
    sub.set_defaults(run=run_cli)
    sub.add_argument("--url", help="Running OpenAI-compatible server base URL")
    sub.add_argument("--cold-url", help="Optional forced-cold NVMe server URL for Gate C")
    sub.add_argument("--model", default="mock", help="Served model name")
    sub.add_argument("--sessions", type=int, default=2, help="Concurrent long-context sessions for Gate B")
    sub.add_argument("--prompt-tokens", type=int, default=16384, help="Target prompt tokens per long session")
    sub.add_argument("--spill-sessions", type=int, default=2, help="Eviction filler sessions for Gate C")
    sub.add_argument("--spill-tokens", type=int, default=8192, help="Filler tokens per eviction pass in Gate C")
    sub.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens per probe")
    sub.add_argument("--min-decode-tps", type=float, default=10.0, help="Floor for Gate B interleaved decode tok/s")
    sub.add_argument("--min-tiered-decode-tps", type=float, default=15.0, help="Floor for Gate C tiered decode tok/s")
    sub.add_argument("--min-tiered-prefill-tps", type=float, default=100.0, help="Floor for Gate C tiered prefill")
    sub.add_argument("--metrics-prefix", default=DEFAULT_METRIC_PREFIX, help="Required Prometheus metric prefix")
    sub.add_argument("--opencode", action="store_true", help="Also run optional opencode CLI agentic probe")
    sub.add_argument("--mock", action="store_true", help="Run Gates A-D against the local stand-in server")
    sub.add_argument("--out", type=Path, help="Write coding-acceptance.json here")


def run_cli(args) -> int:
    from .mock.server import Mock

    cfg = Config(
        sessions=args.sessions,
        prompt_tokens=args.prompt_tokens,
        spill_sessions=args.spill_sessions,
        spill_tokens=args.spill_tokens,
        max_tokens=args.max_tokens,
        min_interleaved_decode_tps=args.min_decode_tps,
        min_tiered_decode_tps=args.min_tiered_decode_tps,
        min_tiered_prefill_tps=args.min_tiered_prefill_tps,
        metrics_prefix=args.metrics_prefix,
        run_opencode=args.opencode,
        cold_url=args.cold_url,
        mock=args.mock,
    )
    if args.mock:
        with Mock(name=args.model, delay=0.002, together_s=0.02, chunk_delay=0.0002, cache_words=500) as m:
            doc = run_all(m.url, args.model, cfg)
    else:
        if not args.url:
            raise ValueError("pass --url URL or --mock")
        doc = run_all(args.url, args.model, cfg)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(text(doc))
    return 0 if doc["verdict"] == "PASS" else 1
