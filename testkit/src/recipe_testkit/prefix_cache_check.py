"""Multi-turn prompt prefix cache reuse and interleaved side-request retention check."""

from __future__ import annotations

import base64
import json
import re
import secrets
import struct
import time
import zlib
from dataclasses import dataclass

from .coding_acceptance_io import chat_request, http_get

METRIC_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")
PREFIX_METRIC_KEYS = ("prefix_cache", "prompt_cache", "cached_tokens")


@dataclass(frozen=True)
class PrefixCacheConfig:
    prefix_tokens: int = 6144
    extension_tokens: int = 200
    max_tokens: int = 32
    warm_ttft_ratio_max: float = 0.5
    min_cached_ratio: float = 0.5
    min_retention_ratio: float = 0.75
    min_cold_ttft_for_ratio_s: float = 0.02
    timeout_s: float = 180.0
    mock: bool = False


def parse_prefix_cache_metrics(metrics_text: str) -> dict[str, float]:
    """Sum Prometheus or JSON /metrics counters relating to prefix-cache hits and cached tokens."""
    totals: dict[str, float] = {}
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
                    if any(k in lower for k in PREFIX_METRIC_KEYS):
                        totals[str(name)] = float(val)
            return totals
    for raw in metrics_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = METRIC_LINE.match(line)
        if not match:
            continue
        name, raw_val = match.group(1), match.group(2)
        lower = name.lower()
        if any(k in lower for k in PREFIX_METRIC_KEYS):
            try:
                totals[name] = totals.get(name, 0.0) + float(raw_val)
            except ValueError:
                continue
    return totals


def _build_filler(nonce: str, approx_tokens: int, tag: str) -> str:
    vocab = ("harbor", "basin", "lumen", "orbit", "grove", "pine", "quay", "ridge", "amber", "flint")
    target_words = max(24, int(approx_tokens * 0.75))
    chunks = [f"{tag}_{nonce}_{i % 97} {vocab[i % len(vocab)]}" for i in range(max(1, target_words // 2))]
    return " ".join(chunks)


def _metric_deltas(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    keys = sorted(set(before) | set(after))
    return {k: round(after.get(k, 0.0) - before.get(k, 0.0), 4) for k in keys}


def _make_solid_png_data_url(rgb: tuple[int, int, int], width: int = 28, height: int = 28) -> str:
    """Build a minimal valid RGB PNG data URL using stdlib zlib only."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    raw = zlib.compress(row * height)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", raw) + _chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _turn_view(res: dict) -> dict:
    return {
        "ok": bool(res.get("ok")),
        "prompt_tokens": res.get("prompt_tokens"),
        "cached_tokens": res.get("cached_tokens"),
        "ttft_s": res.get("ttft_s"),
        "wall_s": res.get("wall_s"),
    }


def run_prefix_cache_check(url: str, model: str, cfg: PrefixCacheConfig | None = None) -> dict:
    """Verify multi-turn shared-prefix reuse and resilience against interleaved short side-requests."""
    cfg = cfg or PrefixCacheConfig()
    t0 = time.perf_counter()
    failures: list[str] = []
    warnings: list[str] = []

    prefix_tokens = min(cfg.prefix_tokens, 128) if cfg.mock else cfg.prefix_tokens
    ext_tokens = min(cfg.extension_tokens, 24) if cfg.mock else cfg.extension_tokens
    nonce = secrets.token_hex(8)

    m0_status, m0_body = http_get(url, "/metrics", timeout=15.0)
    metrics_before = parse_prefix_cache_metrics(m0_body) if m0_status == 200 else {}

    system_msg = {
        "role": "system",
        "content": f"Session {nonce}. You are a concise coding assistant reviewing a repository context.",
    }
    long_doc = _build_filler(nonce, prefix_tokens, "ctx")
    turn1_user = {
        "role": "user",
        "content": f"Repository digest ({nonce}):\n{long_doc}\nAcknowledge receipt in one short sentence.",
    }
    messages = [system_msg, turn1_user]

    turn1 = chat_request(
        url,
        model,
        {"messages": list(messages), "temperature": 0.0, "max_tokens": cfg.max_tokens},
        cfg.timeout_s,
        stream=True,
    )
    if not turn1.get("ok"):
        failures.append(f"turn1 cold prefill failed: {turn1.get('error')}")
        return {
            "check": "prefix_cache",
            "passed": False,
            "duration_s": round(time.perf_counter() - t0, 3),
            "turns": {"turn1": turn1},
            "side_request": None,
            "ratios": {},
            "metrics_delta": {},
            "failures": failures,
            "warnings": warnings,
        }

    messages.append({"role": "assistant", "content": turn1.get("content") or "Acknowledged."})
    turn2_ext = _build_filler(nonce, ext_tokens, "turn2")
    messages.append(
        {"role": "user", "content": f"Follow-up diff chunk:\n{turn2_ext}\nReply with one short confirmation."}
    )

    turn2 = chat_request(
        url,
        model,
        {"messages": list(messages), "temperature": 0.0, "max_tokens": cfg.max_tokens},
        cfg.timeout_s,
        stream=True,
    )
    if not turn2.get("ok"):
        failures.append(f"turn2 warm extension failed: {turn2.get('error')}")

    side = chat_request(
        url,
        model,
        {
            "messages": [
                {
                    "role": "user",
                    "content": f"Side task {nonce}: write a 4-word title for a Python refactoring session.",
                }
            ],
            "temperature": 0.0,
            "max_tokens": 16,
        },
        cfg.timeout_s,
        stream=True,
    )
    if not side.get("ok"):
        failures.append(f"interleaved side-request failed: {side.get('error')}")

    messages.append({"role": "assistant", "content": turn2.get("content") or "Confirmed."})
    turn3_ext = _build_filler(nonce, ext_tokens, "turn3")
    messages.append({"role": "user", "content": f"Second diff chunk:\n{turn3_ext}\nReply with one short confirmation."})
    turn3 = chat_request(
        url,
        model,
        {"messages": list(messages), "temperature": 0.0, "max_tokens": cfg.max_tokens},
        cfg.timeout_s,
        stream=True,
    )
    if not turn3.get("ok"):
        failures.append(f"turn3 post-side-request extension failed: {turn3.get('error')}")

    m1_status, m1_body = http_get(url, "/metrics", timeout=15.0)
    metrics_after = parse_prefix_cache_metrics(m1_body) if m1_status == 200 else {}
    deltas = _metric_deltas(metrics_before, metrics_after)

    ratios: dict[str, float | None] = {"turn2_vs_turn1_ttft": None, "turn3_vs_turn1_ttft": None}
    if turn1.get("ok") and turn2.get("ok") and turn3.get("ok"):
        t1_ttft = float(turn1.get("ttft_s") or 0.0)
        t2_ttft = float(turn2.get("ttft_s") or 0.0)
        t3_ttft = float(turn3.get("ttft_s") or 0.0)
        if t1_ttft > 0:
            ratios["turn2_vs_turn1_ttft"] = round(t2_ttft / t1_ttft, 4)
            ratios["turn3_vs_turn1_ttft"] = round(t3_ttft / t1_ttft, 4)
        if t1_ttft >= cfg.min_cold_ttft_for_ratio_s:
            if t2_ttft > cfg.warm_ttft_ratio_max * t1_ttft:
                failures.append(
                    f"turn2 warm TTFT ({t2_ttft:.4f}s) > {cfg.warm_ttft_ratio_max:.2f}x cold turn1 TTFT "
                    f"({t1_ttft:.4f}s): prefix cache not reused"
                )
            if t3_ttft > cfg.warm_ttft_ratio_max * t1_ttft:
                failures.append(
                    f"turn3 post-side-request TTFT ({t3_ttft:.4f}s) > {cfg.warm_ttft_ratio_max:.2f}x cold turn1 TTFT "
                    f"({t1_ttft:.4f}s): interleaved side-request evicted prefix cache"
                )
        else:
            warnings.append(
                f"cold turn1 TTFT ({t1_ttft:.4f}s) below {cfg.min_cold_ttft_for_ratio_s:.3f}s; "
                "relying on cached_tokens / metrics for prefix reuse verification"
            )

        t1_pt = int(turn1.get("prompt_tokens") or 0)
        t2_cached = turn2.get("cached_tokens")
        t3_cached = turn3.get("cached_tokens")
        if t2_cached is not None and t1_pt > 0:
            min_expected = max(1, int(t1_pt * cfg.min_cached_ratio))
            if t2_cached < min_expected:
                failures.append(
                    f"turn2 cached_tokens={t2_cached} < {min_expected} ({cfg.min_cached_ratio:.0%} of turn1 {t1_pt})"
                )
        if t3_cached is not None and t2_cached is not None and t2_cached > 0:
            min_kept = max(1, int(t2_cached * cfg.min_retention_ratio))
            if t3_cached < min_kept:
                failures.append(
                    f"interleaved side-request evicted prefix cache: turn3 cached_tokens={t3_cached} "
                    f"< {min_kept} (turn2 had {t2_cached})"
                )
        if t2_cached is None and t1_ttft < cfg.min_cold_ttft_for_ratio_s and not any(v > 0 for v in deltas.values()):
            failures.append("neither TTFT speedup, cached_tokens, nor /metrics proved prefix cache reuse")

    return {
        "check": "prefix_cache",
        "passed": not failures,
        "duration_s": round(time.perf_counter() - t0, 3),
        "prefix_tokens_target": prefix_tokens,
        "extension_tokens_target": ext_tokens,
        "turns": {"turn1": _turn_view(turn1), "turn2": _turn_view(turn2), "turn3": _turn_view(turn3)},
        "side_request": _turn_view(side),
        "ratios": ratios,
        "metrics_delta": deltas,
        "failures": failures,
        "warnings": warnings,
    }


def run_multimodal_prefix_cache_check(url: str, model: str, cfg: PrefixCacheConfig | None = None) -> dict:
    """Verify image turns reuse prior text prefix, cache post-image context, and invalidate on image change."""
    cfg = cfg or PrefixCacheConfig()
    t0 = time.perf_counter()
    failures: list[str] = []
    warnings: list[str] = []

    prefix_tokens = min(cfg.prefix_tokens, 128) if cfg.mock else cfg.prefix_tokens
    ext_tokens = min(cfg.extension_tokens, 24) if cfg.mock else cfg.extension_tokens
    nonce = secrets.token_hex(8)
    img_a = _make_solid_png_data_url((220, 30, 30), width=56, height=56)
    img_b = _make_solid_png_data_url((30, 80, 220), width=56, height=56)

    system_msg = {"role": "system", "content": f"Multimodal session {nonce}. Describe attached images concisely."}
    long_doc = _build_filler(nonce, prefix_tokens, "mmctx")
    turn1_user = {
        "role": "user",
        "content": f"Context digest ({nonce}):\n{long_doc}\nAcknowledge receipt in one short sentence.",
    }
    base_messages = [system_msg, turn1_user]

    turn1 = chat_request(
        url,
        model,
        {"messages": list(base_messages), "temperature": 0.0, "max_tokens": cfg.max_tokens},
        cfg.timeout_s,
        stream=True,
    )
    if not turn1.get("ok"):
        failures.append(f"turn1 cold text prefill failed: {turn1.get('error')}")
        return {
            "check": "multimodal_prefix_cache",
            "passed": False,
            "duration_s": round(time.perf_counter() - t0, 3),
            "turns": {"turn1_text": _turn_view(turn1)},
            "ratios": {},
            "failures": failures,
            "warnings": warnings,
        }

    asst1 = {"role": "assistant", "content": turn1.get("content") or "Acknowledged."}
    mm_user_a = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Attached image ({nonce}): what dominant color is shown?"},
            {"type": "image_url", "image_url": {"url": img_a}},
        ],
    }
    turn2_msgs = [*base_messages, asst1, mm_user_a]
    turn2 = chat_request(
        url,
        model,
        {"messages": turn2_msgs, "temperature": 0.0, "max_tokens": cfg.max_tokens},
        cfg.timeout_s,
        stream=True,
    )
    if not turn2.get("ok"):
        failures.append(f"turn2 multimodal extension failed: {turn2.get('error')}")

    followup_ext = _build_filler(nonce, ext_tokens, "mmfu")
    turn3_msgs = [
        *turn2_msgs,
        {"role": "assistant", "content": turn2.get("content") or "Red."},
        {"role": "user", "content": f"Follow-up note:\n{followup_ext}\nConfirm in one short sentence."},
    ]
    turn3 = chat_request(
        url,
        model,
        {"messages": turn3_msgs, "temperature": 0.0, "max_tokens": cfg.max_tokens},
        cfg.timeout_s,
        stream=True,
    )
    if not turn3.get("ok"):
        failures.append(f"turn3 post-image follow-up failed: {turn3.get('error')}")

    mm_user_b = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Attached image ({nonce}): what dominant color is shown?"},
            {"type": "image_url", "image_url": {"url": img_b}},
        ],
    }
    turn4_msgs = [*base_messages, asst1, mm_user_b]
    turn4 = chat_request(
        url,
        model,
        {"messages": turn4_msgs, "temperature": 0.0, "max_tokens": cfg.max_tokens},
        cfg.timeout_s,
        stream=True,
    )
    if not turn4.get("ok"):
        failures.append(f"turn4 different-image invalidation probe failed: {turn4.get('error')}")

    ratios: dict[str, float | None] = {"turn2_image_vs_turn1_ttft": None, "turn3_followup_vs_turn1_ttft": None}
    if turn1.get("ok") and turn2.get("ok") and turn3.get("ok"):
        t1_ttft = float(turn1.get("ttft_s") or 0.0)
        t2_ttft = float(turn2.get("ttft_s") or 0.0)
        t3_ttft = float(turn3.get("ttft_s") or 0.0)
        if t1_ttft > 0:
            ratios["turn2_image_vs_turn1_ttft"] = round(t2_ttft / t1_ttft, 4)
            ratios["turn3_followup_vs_turn1_ttft"] = round(t3_ttft / t1_ttft, 4)
        if t1_ttft >= cfg.min_cold_ttft_for_ratio_s:
            if t2_ttft > cfg.warm_ttft_ratio_max * t1_ttft:
                failures.append(f"turn2 image TTFT ({t2_ttft:.4f}s) > {cfg.warm_ttft_ratio_max:.2f}x cold turn1 TTFT")
            if t3_ttft > cfg.warm_ttft_ratio_max * t1_ttft:
                failures.append(
                    f"turn3 post-image TTFT ({t3_ttft:.4f}s) > {cfg.warm_ttft_ratio_max:.2f}x cold turn1 TTFT"
                )
        else:
            warnings.append(
                f"cold turn1 TTFT ({t1_ttft:.4f}s) below {cfg.min_cold_ttft_for_ratio_s:.3f}s; "
                "relying on cached_tokens for multimodal prefix verification"
            )
        t1_pt, t2_pt = int(turn1.get("prompt_tokens") or 0), int(turn2.get("prompt_tokens") or 0)
        t2_cached, t3_cached = turn2.get("cached_tokens"), turn3.get("cached_tokens")
        if t2_cached is not None and t1_pt > 0 and t2_cached < max(1, int(t1_pt * cfg.min_cached_ratio)):
            failures.append(f"turn2 image cached_tokens={t2_cached} < expected prefix reuse")
        if t3_cached is not None and t2_pt > 0 and t3_cached < max(1, int(t2_pt * cfg.min_retention_ratio)):
            failures.append(f"turn3 post-image cached_tokens={t3_cached} < expected retention")
        if (
            turn4.get("ok")
            and turn4.get("cached_tokens") is not None
            and t2_pt > 0
            and int(turn4["cached_tokens"]) >= t2_pt
        ):
            failures.append("turn4 different-image reused stale image KV across distinct images")

    return {
        "check": "multimodal_prefix_cache",
        "passed": not failures,
        "duration_s": round(time.perf_counter() - t0, 3),
        "prefix_tokens_target": prefix_tokens,
        "turns": {
            "turn1_text": _turn_view(turn1),
            "turn2_image": _turn_view(turn2),
            "turn3_followup": _turn_view(turn3),
            "turn4_diff_image": _turn_view(turn4),
        },
        "ratios": ratios,
        "failures": failures,
        "warnings": warnings,
    }
