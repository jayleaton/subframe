"""Cold prefill depth sweep with concurrent GPU power/utilization telemetry and MTP metrics."""

from __future__ import annotations

import json
import random
import re
import secrets
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .coding_acceptance_io import chat_request, http_get
from .gpus import AMD_VENDOR, MIB, SYSFS, num

METRIC_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")


@dataclass(frozen=True)
class PrefillUtilizationConfig:
    depths: tuple[int, ...] = (2048, 8192, 16384, 32768)
    max_tokens: int = 16
    sample_interval_s: float = 0.1
    min_tdp_pct: float = 50.0
    high_util_pct: float = 80.0
    max_prefill_drop_ratio: float = 2.5
    fail_on_underutilized_power: bool = True
    timeout_s: float = 300.0
    mock: bool = False


def _run_cmd(argv: list[str]) -> str:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _read_text(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def sample_nvidia_telemetry() -> list[dict]:
    """Query nvidia-smi for per-GPU power draw, power limit, utilization, VRAM, and SM clock."""
    query = "--query-gpu=index,power.draw,power.limit,utilization.gpu,memory.used,memory.total,clocks.current.sm"
    out = _run_cmd(["nvidia-smi", query, "--format=csv,noheader,nounits"])
    rows: list[dict] = []
    for line in out.splitlines():
        cols = [num(c.strip()) for c in line.split(",")]
        if len(cols) != 7:
            continue
        idx, power_w, limit_w, util_pct, mem_used, mem_total, sm_clk = cols
        tdp_pct = round((power_w / limit_w) * 100.0, 2) if power_w is not None and limit_w and limit_w > 0 else None
        rows.append(
            {
                "index": int(idx) if idx is not None else len(rows),
                "power_w": power_w,
                "power_limit_w": limit_w,
                "tdp_pct": tdp_pct,
                "util_pct": util_pct,
                "vram_used_mib": mem_used,
                "vram_total_mib": mem_total,
                "sm_clock_mhz": sm_clk,
            }
        )
    return rows


def sample_amd_telemetry(sysfs: Path = SYSFS) -> list[dict]:
    """Query AMD sysfs hwmon/drm (with rocm-smi fallback) for GPU power, utilization, and VRAM."""
    rows: list[dict] = []
    for idx, dev in enumerate(sorted(sysfs.glob("class/drm/card[0-9]*/device"))):
        if _read_text(dev / "vendor").lower() != AMD_VENDOR:
            continue
        used = num(_read_text(dev / "mem_info_vram_used"))
        total = num(_read_text(dev / "mem_info_vram_total"))
        util = num(_read_text(dev / "gpu_busy_percent"))
        powers = [num(_read_text(p)) for p in dev.glob("hwmon/hwmon*/power1_average")]
        caps = [num(_read_text(p)) for p in dev.glob("hwmon/hwmon*/power1_cap")]
        power_w = next((p / 1e6 for p in powers if p is not None), None)
        limit_w = next((c / 1e6 for c in caps if c is not None), None)
        tdp_pct = round((power_w / limit_w) * 100.0, 2) if power_w is not None and limit_w and limit_w > 0 else None
        rows.append(
            {
                "index": idx,
                "power_w": round(power_w, 2) if power_w is not None else None,
                "power_limit_w": round(limit_w, 2) if limit_w is not None else None,
                "tdp_pct": tdp_pct,
                "util_pct": util,
                "vram_used_mib": round(used / MIB, 1) if used is not None else None,
                "vram_total_mib": round(total / MIB, 1) if total is not None else None,
                "sm_clock_mhz": None,
            }
        )
    if rows:
        return rows
    try:
        data = json.loads(
            _run_cmd(["rocm-smi", "--showpower", "--showmaxpower", "--showuse", "--showmeminfo", "vram", "--json"])
        )
    except ValueError:
        return []
    for key, card in data.items() if isinstance(data, dict) else ():
        if not (re.fullmatch(r"card\d+", key) and isinstance(card, dict)):
            continue
        fields = {k.lower(): num(re.sub(r"[^0-9.]", "", str(v)) or None) for k, v in card.items()}
        power_w = next((v for k, v in fields.items() if "power" in k and "max" not in k and "cap" not in k), None)
        limit_w = next((v for k, v in fields.items() if "power" in k and ("max" in k or "cap" in k)), None)
        util = next((v for k, v in fields.items() if "gpu use" in k or "busy" in k), None)
        used = next((v for k, v in fields.items() if "vram" in k and "used" in k), None)
        total = next((v for k, v in fields.items() if "vram" in k and "total" in k and "used" not in k), None)
        tdp_pct = round((power_w / limit_w) * 100.0, 2) if power_w is not None and limit_w and limit_w > 0 else None
        rows.append(
            {
                "index": int(key[4:]),
                "power_w": power_w,
                "power_limit_w": limit_w,
                "tdp_pct": tdp_pct,
                "util_pct": util,
                "vram_used_mib": round(used / MIB, 1) if used is not None else None,
                "vram_total_mib": round(total / MIB, 1) if total is not None else None,
                "sm_clock_mhz": None,
            }
        )
    return rows


def sample_gpu_telemetry() -> list[dict]:
    return sample_nvidia_telemetry() or sample_amd_telemetry()


def parse_mtp_metrics(metrics_text: str) -> dict[str, float]:
    """Extract speculative / MTP acceptance counters from Prometheus or JSON /metrics text."""
    found: dict[str, float] = {}
    stripped = metrics_text.strip()
    if stripped.startswith("{"):
        try:
            doc = json.loads(stripped)
        except ValueError:
            doc = None
        if isinstance(doc, dict):
            for name, val in doc.items():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    lower = str(name).lower()
                    if any(k in lower for k in ("speculative", "mtp", "draft_accept", "draft_token")):
                        found[str(name)] = float(val)
            return found
    for raw in metrics_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = METRIC_LINE.match(line)
        if not match:
            continue
        name, val_s = match.group(1), match.group(2)
        lower = name.lower()
        if any(k in lower for k in ("speculative", "mtp", "draft_accept", "draft_token")):
            try:
                found[name] = found.get(name, 0.0) + float(val_s)
            except ValueError:
                continue
    return found


_COLD_PROMPT_VOCAB = (
    "the",
    "data",
    "code",
    "read",
    "write",
    "line",
    "file",
    "list",
    "node",
    "edge",
    "path",
    "port",
    "time",
    "step",
    "loop",
    "task",
    "work",
    "plan",
    "test",
    "run",
    "open",
    "save",
    "load",
    "send",
    "wait",
    "done",
    "next",
    "prev",
    "main",
    "core",
    "host",
    "disk",
    "page",
    "slot",
    "copy",
    "sort",
    "find",
    "make",
    "build",
    "check",
    "parse",
    "state",
    "value",
    "index",
    "table",
    "count",
    "total",
    "limit",
    "cache",
    "queue",
    "stack",
    "frame",
    "block",
    "chunk",
    "token",
    "batch",
    "input",
    "model",
    "graph",
    "layer",
    "query",
    "reply",
    "field",
    "entry",
)


def _cold_prompt(depth: int, nonce: str) -> str:
    # Bust radix prefix caches from token 0 with a single unique header nonce plus
    # deterministic nonce-seeded ordinary words so BPE tokenization stays near ~1.0x depth.
    target_words = max(24, int(depth * 0.85))
    rng = random.Random(f"{nonce}:{depth}")
    body = " ".join(rng.choices(_COLD_PROMPT_VOCAB, k=target_words))
    return f"{nonce} cold prefill probe (depth={depth}):\n{body}\nReply with OK."


def _summarize_samples(samples: list[list[dict]]) -> dict:
    flat = [gpu for snap in samples for gpu in snap]
    if not flat:
        return {"sample_count": 0}

    def _vals(key: str) -> list[float]:
        return [float(g[key]) for g in flat if g.get(key) is not None]

    powers, limits, tdps, utils = _vals("power_w"), _vals("power_limit_w"), _vals("tdp_pct"), _vals("util_pct")
    vram_used, vram_total, clocks = _vals("vram_used_mib"), _vals("vram_total_mib"), _vals("sm_clock_mhz")
    return {
        "sample_count": len(samples),
        "power_w_mean": round(sum(powers) / len(powers), 2) if powers else None,
        "power_w_peak": round(max(powers), 2) if powers else None,
        "power_limit_w": round(max(limits), 2) if limits else None,
        "tdp_pct_mean": round(sum(tdps) / len(tdps), 2) if tdps else None,
        "tdp_pct_peak": round(max(tdps), 2) if tdps else None,
        "util_pct_mean": round(sum(utils) / len(utils), 2) if utils else None,
        "util_pct_peak": round(max(utils), 2) if utils else None,
        "vram_used_mib_peak": round(max(vram_used), 1) if vram_used else None,
        "vram_total_mib": round(max(vram_total), 1) if vram_total else None,
        "sm_clock_mhz_mean": round(sum(clocks) / len(clocks), 1) if clocks else None,
    }


def _mtp_summary(before: dict[str, float], after: dict[str, float], resp_acc: int, resp_draft: int) -> dict:
    deltas = {k: round(after.get(k, 0.0) - before.get(k, 0.0), 4) for k in sorted(set(before) | set(after))}
    accepted = sum(
        v for k, v in deltas.items() if "accept" in k.lower() and "rate" not in k.lower() and "mean" not in k.lower()
    )
    drafted = sum(
        v
        for k, v in deltas.items()
        if any(w in k.lower() for w in ("drafted", "draft_token", "proposed")) and "accept" not in k.lower()
    )
    emitted_keys = [k for k in deltas if "speculative_mtp_bonus_emitted" in k.lower()]
    delivered_keys = [k for k in deltas if "speculative_mtp_bonus_delivered" in k.lower()]
    mtp_bonus = sum(max(0.0, deltas[k]) for k in (emitted_keys or delivered_keys))
    mtp_capacity = sum(max(0.0, v) for k, v in deltas.items() if "speculative_mtp_capacity_tokens" in k.lower())
    mtp_steps = sum(max(0.0, v) for k, v in deltas.items() if "speculative_mtp_steps" in k.lower())
    if drafted <= 0 and mtp_capacity > 0:
        accepted, drafted = mtp_bonus, mtp_capacity
    if accepted <= 0 and drafted <= 0 and resp_draft > 0:
        accepted, drafted = float(resp_acc), float(resp_draft)
    rate = round(accepted / drafted, 4) if drafted > 0 else None
    if rate is None:
        direct = next((v for k, v in after.items() if "accept" in k.lower() and "rate" in k.lower()), None)
        if direct is not None:
            rate = round(direct, 4)
    bonus_per_step = round(mtp_bonus / mtp_steps, 4) if mtp_steps > 0 else None
    return {
        "acceptance_rate": rate,
        "accepted": round(accepted, 2) if accepted else 0.0,
        "drafted": round(drafted, 2) if drafted else 0.0,
        "bonus_per_step": bonus_per_step,
        "mtp_steps": round(mtp_steps, 2) if mtp_steps > 0 else 0.0,
        "metrics_delta": deltas,
    }


def run_prefill_utilization_check(
    url: str,
    model: str,
    cfg: PrefillUtilizationConfig | None = None,
    telemetry_sampler: Callable[[], list[dict]] | None = None,
) -> dict:
    """Sweep cold prefill across depths while sampling GPU power/utilization and checking depth scaling."""
    cfg = cfg or PrefillUtilizationConfig()
    t0 = time.perf_counter()
    failures: list[str] = []
    warnings: list[str] = []
    depths = (64, 128, 256, 512) if cfg.mock else cfg.depths
    sampler = telemetry_sampler or (sample_gpu_telemetry if not cfg.mock else (lambda: []))

    m0_status, m0_body = http_get(url, "/metrics", timeout=15.0)
    mtp_before = parse_mtp_metrics(m0_body) if m0_status == 200 else {}

    rows: list[dict] = []
    all_samples: list[list[dict]] = []
    resp_accepted = 0
    resp_drafted = 0

    for depth in depths:
        nonce = secrets.token_hex(8)
        prompt = _cold_prompt(depth, nonce)
        stop = threading.Event()
        depth_samples: list[list[dict]] = []

        def _poll(ev: threading.Event = stop, buf: list[list[dict]] = depth_samples) -> None:
            while not ev.is_set():
                snap = sampler()
                if snap:
                    buf.append(snap)
                ev.wait(cfg.sample_interval_s)

        poller = threading.Thread(target=_poll, daemon=True)
        poller.start()
        try:
            res = chat_request(
                url,
                model,
                {"messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": cfg.max_tokens},
                cfg.timeout_s,
                stream=True,
            )
        finally:
            stop.set()
            poller.join(timeout=5.0)
        if not depth_samples:
            snap = sampler()
            if snap:
                depth_samples.append(snap)
        all_samples.extend(depth_samples)
        telem = _summarize_samples(depth_samples)

        if not res.get("ok"):
            failures.append(f"cold prefill depth {depth} failed: {res.get('error')}")
            rows.append({"depth": depth, "ok": False, "error": res.get("error"), "telemetry": telem})
            continue

        spec = res.get("speculative") or {}
        if isinstance(spec, dict):
            resp_accepted += int(spec.get("accepted") or 0)
            resp_drafted += int(spec.get("drafted") or 0)

        cached = res.get("cached_tokens")
        prompt_tokens = int(res.get("prompt_tokens") or 0)
        if cached is not None and cached > max(16, int(prompt_tokens * 0.05)):
            warnings.append(f"depth {depth} reported cached_tokens={cached} on a fresh salted cold prompt")

        rows.append(
            {
                "depth": depth,
                "ok": True,
                "prompt_tokens": res.get("prompt_tokens"),
                "cached_tokens": cached,
                "ttft_s": res.get("ttft_s"),
                "prefill_tps": res.get("prefill_tps"),
                "telemetry": telem,
            }
        )

        tdp_peak = telem.get("tdp_pct_peak")
        util_mean = telem.get("util_pct_mean")
        if (
            tdp_peak is not None
            and util_mean is not None
            and util_mean >= cfg.high_util_pct
            and tdp_peak < cfg.min_tdp_pct
        ):
            msg = (
                f"cold prefill under-utilized at depth {depth}: "
                f"{telem.get('power_w_peak')}W / {telem.get('power_limit_w')}W ({tdp_peak:.1f}% TDP < "
                f"{cfg.min_tdp_pct:.1f}%) at {util_mean:.1f}% GPU util"
            )
            warnings.append(msg)
            if cfg.fail_on_underutilized_power:
                failures.append(msg)

    m1_status, m1_body = http_get(url, "/metrics", timeout=15.0)
    mtp_after = parse_mtp_metrics(m1_body) if m1_status == 200 else {}
    mtp = _mtp_summary(mtp_before, mtp_after, resp_accepted, resp_drafted)

    ok_rows = [r for r in rows if r.get("ok") and (r.get("prefill_tps") or 0) > 0]
    drop_ratio: float | None = None
    if len(ok_rows) >= 2:
        first_tps = float(ok_rows[0]["prefill_tps"])
        last_tps = float(ok_rows[-1]["prefill_tps"])
        drop_ratio = round(first_tps / last_tps, 3) if last_tps > 0 else None
        if drop_ratio is not None and drop_ratio > cfg.max_prefill_drop_ratio:
            failures.append(
                f"cold prefill tok/s degraded {drop_ratio:.2f}x from depth {ok_rows[0]['depth']} "
                f"({first_tps:.1f} tok/s) to depth {ok_rows[-1]['depth']} ({last_tps:.1f} tok/s) "
                f"> {cfg.max_prefill_drop_ratio:.2f}x"
            )

    summary = _summarize_samples(all_samples)
    if summary.get("sample_count", 0) == 0 and not cfg.mock:
        warnings.append("no GPU telemetry samples collected on this host")

    return {
        "check": "prefill_utilization",
        "passed": not failures,
        "duration_s": round(time.perf_counter() - t0, 3),
        "depths": rows,
        "drop_ratio": drop_ratio,
        "telemetry_summary": summary,
        "mtp_acceptance": mtp,
        "failures": failures,
        "warnings": warnings,
    }
