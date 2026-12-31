"""Cold-start vs warm-start latency, boot readiness, KV prefix-cache hit, and steady decode verification."""

from __future__ import annotations

import json
import platform
import secrets
import shlex
import socket
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import __version__, receipt
from .coding_acceptance_io import chat_request, http_get
from .gates import GateResult
from .prefix_cache_check import _build_filler
from .server import Rank, Server, ServerSpec, drop_page_cache

SCHEMA = 1


@dataclass(frozen=True)
class ColdWarmConfig:
    prefix_tokens: int = 4096
    extension_tokens: int = 64
    max_tokens: int = 32
    thinking_room: int = 0
    enable_thinking: bool = False
    warm_repeats: int = 2
    warm_ttft_ratio_max: float = 0.65
    min_cached_ratio: float = 0.5
    min_cold_ttft_for_ratio_s: float = 0.015
    timeout_s: float = 180.0
    mock: bool = False


def _probe_health_ms(url: str) -> tuple[bool, float]:
    t0 = time.perf_counter()
    status, _ = http_get(url, "/health", timeout=15.0)
    if status != 200:
        status, _ = http_get(url, "/healthz", timeout=15.0)
    return status == 200, round((time.perf_counter() - t0) * 1000.0, 2)


def _run_view(res: dict) -> dict:
    return {
        "ok": bool(res.get("ok")),
        "prompt_tokens": res.get("prompt_tokens"),
        "completion_tokens": res.get("completion_tokens"),
        "cached_tokens": res.get("cached_tokens"),
        "ttft_s": res.get("ttft_s"),
        "wall_s": res.get("wall_s"),
        "prefill_tps": res.get("prefill_tps"),
        "decode_tps": res.get("decode_tps"),
    }


def run_cold_warm_check(
    url: str,
    model: str,
    cfg: ColdWarmConfig | None = None,
    boot_s: float | None = None,
    page_cache: str = "kept",
) -> dict:
    """Measure cold first-request latency/miss vs warm shared-prefix cache-hit speedup and steady decode tok/s."""
    cfg = cfg or ColdWarmConfig()
    if cfg.warm_repeats < 1:
        raise ValueError("warm_repeats must be >= 1")
    t0 = time.perf_counter()
    failures: list[str] = []
    warnings: list[str] = []

    healthy, health_probe_ms = _probe_health_ms(url)
    if not healthy:
        failures.append("server /health readiness probe failed")

    prefix_tokens = min(cfg.prefix_tokens, 160) if cfg.mock else cfg.prefix_tokens
    ext_tokens = min(cfg.extension_tokens, 20) if cfg.mock else cfg.extension_tokens
    nonce = secrets.token_hex(8)
    shared_doc = _build_filler(nonce, prefix_tokens, "cw")
    system_msg = {
        "role": "system",
        "content": f"Cold-warm session {nonce}. Reply concisely in plain text.",
    }
    cold_user = {
        "role": "user",
        "content": f"Document ({nonce}):\n{shared_doc}\nSummarize the document header in one short sentence.",
    }
    base_messages = [system_msg, cold_user]

    effective_max_tokens = cfg.max_tokens + max(0, int(cfg.thinking_room))
    chat_kwargs = {"enable_thinking": bool(cfg.enable_thinking)}

    cold = chat_request(
        url,
        model,
        {
            "messages": list(base_messages),
            "temperature": 0.0,
            "max_tokens": effective_max_tokens,
            "chat_template_kwargs": chat_kwargs,
        },
        cfg.timeout_s,
        stream=True,
    )
    if not cold.get("ok"):
        failures.append(f"cold request failed: {cold.get('error')}")
        return {
            "schema": SCHEMA,
            "check": "cold_warm",
            "verdict": "FAIL",
            "passed": False,
            "boot_s": round(boot_s, 3) if boot_s is not None else None,
            "page_cache": page_cache,
            "health_probe_ms": health_probe_ms,
            "cold": _run_view(cold),
            "warm": {},
            "warm_runs": [],
            "speedup": {},
            "duration_s": round(time.perf_counter() - t0, 3),
            "failures": failures,
            "warnings": warnings,
        }

    cold_cached = cold.get("cached_tokens")
    cold_cached_i = int(cold_cached) if cold_cached is not None else None
    cold_pt = int(cold.get("prompt_tokens") or 0)
    if cold_cached_i is not None and cold_cached_i > 0:
        if boot_s is not None:
            failures.append(f"cold request was not cold: cached_tokens={cold_cached_i} (expected 0 on fresh server)")
        else:
            max_header_overlap = max(32, int(cold_pt * 0.15)) if cold_pt > 0 else 32
            if cold_cached_i > max_header_overlap:
                failures.append(
                    f"cold request had unexpected prefix hit: cached_tokens={cold_cached_i} > {max_header_overlap}"
                )
            else:
                warnings.append(
                    f"cold request had {cold_cached_i} cached template-header token(s) on already-running server"
                )

    asst_reply = {"role": "assistant", "content": cold.get("content") or "Acknowledged."}
    warm_runs: list[dict] = []
    for idx in range(cfg.warm_repeats):
        ext = _build_filler(f"{nonce}_{idx}", ext_tokens, "warm")
        msgs = [
            *base_messages,
            asst_reply,
            {"role": "user", "content": f"Warm follow-up #{idx + 1}:\n{ext}\nReply with one short confirmation."},
        ]
        res = chat_request(
            url,
            model,
            {
                "messages": msgs,
                "temperature": 0.0,
                "max_tokens": effective_max_tokens,
                "chat_template_kwargs": chat_kwargs,
            },
            cfg.timeout_s,
            stream=True,
        )
        warm_runs.append(res)
        if not res.get("ok"):
            failures.append(f"warm request #{idx + 1} failed: {res.get('error')}")

    ok_warm = [r for r in warm_runs if r.get("ok")]
    warm_summary: dict = {}
    speedup: dict = {}

    if ok_warm:
        cold_ttft = float(cold.get("ttft_s") or 0.0)
        cold_pt = int(cold.get("prompt_tokens") or 0)
        cold_decode = float(cold.get("decode_tps") or 0.0)
        warm_ttfts = [float(r.get("ttft_s") or 0.0) for r in ok_warm]
        warm_decodes = [float(r.get("decode_tps") or 0.0) for r in ok_warm]
        warm_cached_vals = [int(r["cached_tokens"]) for r in ok_warm if r.get("cached_tokens") is not None]

        warm_ttft_med = round(statistics.median(warm_ttfts), 4)
        warm_decode_med = round(statistics.median(warm_decodes), 2)
        warm_cached_med = int(statistics.median(warm_cached_vals)) if warm_cached_vals else None

        warm_summary = {
            "ok": len(ok_warm),
            "total": len(warm_runs),
            "ttft_s": warm_ttft_med,
            "decode_tps": warm_decode_med,
            "cached_tokens": warm_cached_med,
        }
        ttft_ratio = round(warm_ttft_med / cold_ttft, 4) if cold_ttft > 0 else None
        ttft_speedup_x = round(cold_ttft / warm_ttft_med, 3) if warm_ttft_med > 0 and cold_ttft > 0 else None
        speedup = {
            "ttft_ratio": ttft_ratio,
            "ttft_speedup_x": ttft_speedup_x,
            "decode_tps_cold": cold_decode,
            "decode_tps_warm": warm_decode_med,
        }

        if warm_cached_med is None:
            warnings.append("server omitted prompt_tokens_details.cached_tokens; relying on TTFT ratio")
        else:
            min_expected = max(1, int(cold_pt * cfg.min_cached_ratio)) if cold_pt > 0 else 1
            if warm_cached_med <= 0:
                failures.append(f"warm request had cached_tokens={warm_cached_med} (expected > 0 cache hit)")
            elif cold_cached_i is not None and warm_cached_med <= cold_cached_i:
                failures.append(
                    f"warm cached_tokens={warm_cached_med} did not exceed cold cached_tokens={cold_cached_i}"
                )
            elif warm_cached_med < min_expected:
                failures.append(
                    f"warm cached_tokens={warm_cached_med} < {min_expected} "
                    f"({cfg.min_cached_ratio:.0%} of cold {cold_pt})"
                )

        if cold_ttft >= cfg.min_cold_ttft_for_ratio_s:
            if warm_ttft_med >= cold_ttft:
                failures.append(f"warm TTFT ({warm_ttft_med:.4f}s) not faster than cold TTFT ({cold_ttft:.4f}s)")
            elif warm_ttft_med > cfg.warm_ttft_ratio_max * cold_ttft:
                failures.append(
                    f"warm TTFT ({warm_ttft_med:.4f}s) > {cfg.warm_ttft_ratio_max:.2f}x cold TTFT ({cold_ttft:.4f}s)"
                )
        elif warm_cached_med is None:
            failures.append(
                f"cold TTFT ({cold_ttft:.4f}s) below ratio floor and cached_tokens missing: warm speedup unverified"
            )
        else:
            warnings.append(
                f"cold TTFT ({cold_ttft:.4f}s) below {cfg.min_cold_ttft_for_ratio_s:.3f}s; "
                "relying on cached_tokens for warm-hit verification"
            )

        if warm_decode_med <= 0:
            failures.append("warm decode_tps was 0")

    passed = not failures
    return {
        "schema": SCHEMA,
        "check": "cold_warm",
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "boot_s": round(boot_s, 3) if boot_s is not None else None,
        "page_cache": page_cache,
        "health_probe_ms": health_probe_ms,
        "cold": _run_view(cold),
        "warm": warm_summary,
        "warm_runs": [_run_view(r) for r in warm_runs],
        "speedup": speedup,
        "duration_s": round(time.perf_counter() - t0, 3),
        "failures": failures,
        "warnings": warnings,
    }


def run_managed_cold_warm(
    server_cmd: str,
    port: int,
    model: str,
    cfg: ColdWarmConfig | None = None,
    boot_timeout: float = 300.0,
    drop_cache: bool = False,
) -> dict:
    """Spawn a fresh server process, measure cold boot readiness latency, and run the cold-vs-warm check."""
    argv = shlex.split(server_cmd)
    if not argv:
        raise ValueError("empty --server-cmd")
    url = f"http://127.0.0.1:{port}"
    spec = ServerSpec(
        name="cold-warm",
        ranks=[Rank(argv=argv)],
        url=url,
        binary=Path(argv[0]),
        boot_timeout=boot_timeout,
    )
    cache_state = drop_page_cache() if drop_cache else "kept"
    with tempfile.TemporaryDirectory(prefix="rk-cold-warm-") as tmp, Server(spec, Path(tmp)) as server:
        return run_cold_warm_check(url, model, cfg, boot_s=server.boot_s, page_cache=cache_state)


def gate(
    url: str,
    model: str | None = None,
    mock: bool = False,
    *,
    max_tokens: int = 32,
    thinking_room: int = 0,
) -> GateResult:
    """Run cold-start vs warm-start verification as a served gate returning GateResult."""
    cfg = ColdWarmConfig(max_tokens=max_tokens, thinking_room=thinking_room, mock=mock)
    doc = run_cold_warm_check(url, model or "mock", cfg)
    passed = bool(doc.get("passed"))
    cold = doc.get("cold") or {}
    warm = doc.get("warm") or {}
    sp = doc.get("speedup") or {}
    if passed:
        line = (
            f"cold_ttft={cold.get('ttft_s')}s warm_ttft={warm.get('ttft_s')}s "
            f"speedup={sp.get('ttft_speedup_x')}x warm_cached={warm.get('cached_tokens')} "
            f"warm_decode={warm.get('decode_tps')} tok/s"
        )
    else:
        line = "; ".join(doc.get("failures") or ["failed"])[:220]
    return GateResult(
        "cold_warm",
        passed,
        line,
        metrics={
            "cold_ttft_s": cold.get("ttft_s"),
            "warm_ttft_s": warm.get("ttft_s"),
            "ttft_speedup_x": sp.get("ttft_speedup_x"),
            "warm_cached_tokens": warm.get("cached_tokens"),
            "warm_decode_tps": warm.get("decode_tps"),
        },
    )


def text(doc: dict) -> str:
    """Concise multi-line human summary of a cold-warm benchmark report."""
    cold = doc.get("cold") or {}
    warm = doc.get("warm") or {}
    sp = doc.get("speedup") or {}
    boot = f"{doc['boot_s']:.3f}s" if isinstance(doc.get("boot_s"), (int, float)) else "n/a (live server)"
    lines = [
        f"cold-warm: {doc.get('verdict')} (boot={boot}, health={doc.get('health_probe_ms')}ms)",
        f"  cold     ttft={cold.get('ttft_s')}s, decode={cold.get('decode_tps')} tok/s, "
        f"cached={cold.get('cached_tokens')}/{cold.get('prompt_tokens')}",
        f"  warm     ttft={warm.get('ttft_s')}s, decode={warm.get('decode_tps')} tok/s, "
        f"cached={warm.get('cached_tokens')}, speedup={sp.get('ttft_speedup_x')}x",
    ]
    for warn in doc.get("warnings") or ():
        lines.append(f"  WARN: {warn}")
    for fail in doc.get("failures") or ():
        lines.append(f"  FAIL: {fail}")
    return "\n".join(lines)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def add_parser(commands) -> None:
    sub = commands.add_parser(
        "cold-warm",
        help="Measure cold-start boot/TTFT/cache-miss vs warm-start shared-prefix cache-hit speedup and decode tok/s.",
    )
    sub.set_defaults(run=run_cli)
    sub.add_argument("--url", help="Running OpenAI-compatible server base URL")
    sub.add_argument("--server-cmd", help="Command to launch a fresh server on --port to also measure cold boot time")
    sub.add_argument("--port", type=int, default=18091, help="Local port for --server-cmd (default: 18091)")
    sub.add_argument("--boot-timeout", type=float, default=300.0, help="Cold boot timeout in seconds (default: 300)")
    sub.add_argument("--drop-cache", action="store_true", help="Attempt to drop OS page cache before --server-cmd")
    sub.add_argument("--model", default="mock", help="Served model name (default: mock)")
    sub.add_argument("--target", default="default", help="Target label recorded in receipts (default: default)")
    sub.add_argument("--prefix-tokens", type=int, default=4096, help="Shared prefix size in tokens (default: 4096)")
    sub.add_argument("--max-tokens", type=int, default=32, help="Completion tokens per request (default: 32)")
    sub.add_argument(
        "--thinking-room",
        type=int,
        default=0,
        help="Extra completion-token headroom for models that emit reasoning before visible text (default: 0)",
    )
    sub.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Pass chat_template_kwargs.enable_thinking=true instead of disabling thinking",
    )
    sub.add_argument("--warm-repeats", type=int, default=2, help="Number of warm follow-up probes (default: 2)")
    sub.add_argument("--warm-ttft-ratio-max", type=float, default=0.65, help="Max warm/cold TTFT ratio (default: 0.65)")
    sub.add_argument(
        "--mock", action="store_true", help="Run against a fresh stand-in server (measures boot + cold/warm)"
    )
    sub.add_argument("--fault", choices=("cold_warm",), help="With --mock: plant the cold_warm fault")
    sub.add_argument("--out", type=Path, help="Write JSON report here")
    sub.add_argument("--receipt", type=Path, help="Write a verified cold-warm receipt JSON here")
    sub.add_argument("--head", help="Optional receipt header JSON")


def run_cli(args) -> int:
    cfg = ColdWarmConfig(
        prefix_tokens=args.prefix_tokens,
        max_tokens=args.max_tokens,
        thinking_room=args.thinking_room,
        enable_thinking=args.enable_thinking,
        warm_repeats=args.warm_repeats,
        warm_ttft_ratio_max=args.warm_ttft_ratio_max,
        mock=args.mock,
    )
    if args.mock:
        port = _free_port()
        cmd = [
            sys.executable,
            "-m",
            "recipe_testkit",
            "mock",
            "--port",
            str(port),
            "--name",
            args.model,
            "--prefill-tps",
            "4000",
            "--tps",
            "800",
        ]
        if args.fault:
            cmd += ["--fault", args.fault]
        doc = run_managed_cold_warm(shlex.join(cmd), port, args.model, cfg, boot_timeout=30.0, drop_cache=False)
    elif args.server_cmd:
        doc = run_managed_cold_warm(
            args.server_cmd,
            args.port,
            args.model,
            cfg,
            boot_timeout=args.boot_timeout,
            drop_cache=args.drop_cache,
        )
    elif args.url:
        doc = run_cold_warm_check(args.url, args.model, cfg)
    else:
        raise ValueError("pass --url URL, --server-cmd CMD, or --mock")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1) + "\n")
    if args.receipt:
        head = (
            json.loads(args.head)
            if args.head
            else {
                "kit": f"subframe-{__version__}",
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
        )
        receipt.write(args.receipt, "cold-warm", head, {"target": args.target, **doc})
    print(text(doc))
    return 0 if doc["verdict"] == "PASS" else 1
