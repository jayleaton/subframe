"""Multi-turn prompt prefix cache reuse, interleaved side-request retention, and multimodal image cache gate."""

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
from .gates import GateResult

METRIC_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")
PREFIX_METRIC_KEYS = ("prefix_cache", "prompt_cache", "cached_tokens")
VISION_REFUSAL_STATUSES = (400, 404, 415, 422, 501)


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
    require_vision: bool = False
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
    vocab = ("oak", "bay", "elm", "sun", "dew", "fog", "map", "key", "ore", "ash", "arc", "jet")
    target_words = max(24, int(approx_tokens * 0.75))
    words = [f"{tag}_{nonce}"]
    words.extend(vocab[i % len(vocab)] for i in range(target_words - 1))
    return " ".join(words)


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
        "status": res.get("status"),
        "prompt_tokens": res.get("prompt_tokens"),
        "cached_tokens": res.get("cached_tokens"),
        "ttft_s": res.get("ttft_s"),
        "wall_s": res.get("wall_s"),
    }


def _probe_vision_capability(url: str) -> bool | None:
    status, body = http_get(url, "/v1/models", timeout=10.0)
    if status != 200:
        return None
    try:
        doc = json.loads(body)
    except ValueError:
        return None
    data = doc.get("data") if isinstance(doc, dict) else None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        caps = data[0].get("capabilities")
        if isinstance(caps, dict) and isinstance(caps.get("vision"), bool):
            return caps["vision"]
    return None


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
    """Verify OpenAI image_url requests succeed (or fail closed on text-only cores) without breaking KV prefix cache."""
    cfg = cfg or PrefixCacheConfig()
    t0 = time.perf_counter()
    failures: list[str] = []
    warnings: list[str] = []

    prefix_tokens = min(cfg.prefix_tokens, 256) if cfg.mock else cfg.prefix_tokens
    ext_tokens = min(cfg.extension_tokens, 24) if cfg.mock else cfg.extension_tokens
    post_img_tokens = 32 if cfg.mock else 192
    nonce = secrets.token_hex(8)
    img_a = _make_solid_png_data_url((220, 30, 30), width=56, height=56)
    img_b = _make_solid_png_data_url((30, 80, 220), width=56, height=56)
    advertised_vision = _probe_vision_capability(url)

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
            "check": "image_prefix_cache",
            "mode": "failed",
            "vision_supported": advertised_vision,
            "passed": False,
            "duration_s": round(time.perf_counter() - t0, 3),
            "turns": {"turn1_text": _turn_view(turn1)},
            "ratios": {},
            "failures": failures,
            "warnings": warnings,
        }

    asst1 = {"role": "assistant", "content": turn1.get("content") or "Acknowledged."}
    text_baseline_ext = _build_filler(nonce, ext_tokens, "txtbase")
    turn2_text_msgs = [
        *base_messages,
        asst1,
        {"role": "user", "content": f"Coding note:\n{text_baseline_ext}\nConfirm in one short sentence."},
    ]
    turn2_text = chat_request(
        url,
        model,
        {"messages": turn2_text_msgs, "temperature": 0.0, "max_tokens": cfg.max_tokens},
        cfg.timeout_s,
        stream=True,
    )
    if not turn2_text.get("ok"):
        failures.append(f"turn2 warm text baseline failed: {turn2_text.get('error')}")

    pre_img_text = f"Attached image ({nonce}): inspect the image carefully."
    post_img_suffix = _build_filler(nonce, post_img_tokens, "postim")
    post_img_text = f"Post-image rubric ({nonce}):\n{post_img_suffix}\nState the dominant color."
    post_img_words = len(post_img_text.split())
    mm_user_a = {
        "role": "user",
        "content": [
            {"type": "text", "text": pre_img_text},
            {"type": "image_url", "image_url": {"url": img_a}},
            {"type": "text", "text": post_img_text},
        ],
    }
    turn3_msgs = [*base_messages, asst1, mm_user_a]
    turn3_img = chat_request(
        url,
        model,
        {"messages": turn3_msgs, "temperature": 0.0, "max_tokens": cfg.max_tokens},
        cfg.timeout_s,
        stream=True,
    )

    t1_ttft = float(turn1.get("ttft_s") or 0.0)
    t1_pt = int(turn1.get("prompt_tokens") or 0)
    t2_cached = turn2_text.get("cached_tokens")
    if turn2_text.get("ok") and t2_cached is not None and t1_pt > 0:
        min_base = max(1, int(t1_pt * cfg.min_cached_ratio))
        if t2_cached < min_base:
            failures.append(f"turn2 text baseline cached_tokens={t2_cached} < {min_base}")

    turns: dict[str, dict] = {
        "turn1_text": _turn_view(turn1),
        "turn2_text_baseline": _turn_view(turn2_text),
        "turn3_image": _turn_view(turn3_img),
    }
    ratios: dict[str, float | None] = {
        "turn3_image_vs_turn1_ttft": None,
        "turn4_followup_vs_turn1_ttft": None,
        "turn6_post_image_text_vs_turn1_ttft": None,
    }

    if turn3_img.get("ok"):
        mode = "vision"
        vision_supported: bool | None = True
        followup_ext = _build_filler(nonce, ext_tokens, "mmfu")
        turn4_msgs = [
            *turn3_msgs,
            {"role": "assistant", "content": turn3_img.get("content") or "Red."},
            {"role": "user", "content": f"Follow-up note:\n{followup_ext}\nConfirm in one short sentence."},
        ]
        turn4 = chat_request(
            url,
            model,
            {"messages": turn4_msgs, "temperature": 0.0, "max_tokens": cfg.max_tokens},
            cfg.timeout_s,
            stream=True,
        )
        turns["turn4_followup"] = _turn_view(turn4)
        if not turn4.get("ok"):
            failures.append(f"turn4 post-image follow-up failed: {turn4.get('error')}")

        mm_user_b = {
            "role": "user",
            "content": [
                {"type": "text", "text": pre_img_text},
                {"type": "image_url", "image_url": {"url": img_b}},
                {"type": "text", "text": post_img_text},
            ],
        }
        turn5 = chat_request(
            url,
            model,
            {"messages": [*base_messages, asst1, mm_user_b], "temperature": 0.0, "max_tokens": cfg.max_tokens},
            cfg.timeout_s,
            stream=True,
        )
        turns["turn5_diff_image"] = _turn_view(turn5)
        if not turn5.get("ok"):
            failures.append(f"turn5 different-image invalidation probe failed: {turn5.get('error')}")

        t3_ttft = float(turn3_img.get("ttft_s") or 0.0)
        t4_ttft = float(turn4.get("ttft_s") or 0.0) if turn4.get("ok") else 0.0
        if t1_ttft > 0:
            ratios["turn3_image_vs_turn1_ttft"] = round(t3_ttft / t1_ttft, 4)
            if turn4.get("ok"):
                ratios["turn4_followup_vs_turn1_ttft"] = round(t4_ttft / t1_ttft, 4)
        if t1_ttft >= cfg.min_cold_ttft_for_ratio_s:
            if t3_ttft > cfg.warm_ttft_ratio_max * t1_ttft:
                failures.append(f"turn3 image TTFT ({t3_ttft:.4f}s) > {cfg.warm_ttft_ratio_max:.2f}x cold turn1 TTFT")
            if turn4.get("ok") and t4_ttft > cfg.warm_ttft_ratio_max * t1_ttft:
                failures.append(
                    f"turn4 post-image TTFT ({t4_ttft:.4f}s) > {cfg.warm_ttft_ratio_max:.2f}x cold turn1 TTFT"
                )
        else:
            warnings.append(
                f"cold turn1 TTFT ({t1_ttft:.4f}s) below {cfg.min_cold_ttft_for_ratio_s:.3f}s; "
                "relying on cached_tokens for multimodal prefix verification"
            )
        t3_pt = int(turn3_img.get("prompt_tokens") or 0)
        t3_cached, t4_cached = turn3_img.get("cached_tokens"), turn4.get("cached_tokens")
        if t1_ttft < cfg.min_cold_ttft_for_ratio_s:
            if t3_cached is None:
                failures.append(
                    "cold turn1 TTFT below ratio floor and turn3 cached_tokens missing: image prefix reuse unverified"
                )
            if turn4.get("ok") and t4_cached is None:
                failures.append(
                    "cold turn1 TTFT below ratio floor and turn4 cached_tokens missing: "
                    "post-image cache retention unverified"
                )
        if t3_cached is not None and t1_pt > 0 and t3_cached < max(1, int(t1_pt * cfg.min_cached_ratio)):
            failures.append(f"turn3 image cached_tokens={t3_cached} < expected prefix reuse")
        if (
            turn4.get("ok")
            and t4_cached is not None
            and t3_pt > 0
            and t4_cached < max(1, int(t3_pt * cfg.min_retention_ratio))
        ):
            failures.append(f"turn4 post-image cached_tokens={t4_cached} < expected retention")
        t5_pt = int(turn5.get("prompt_tokens") or t3_pt)
        t5_cached = turn5.get("cached_tokens")
        min_post_img_uncached = max(12, post_img_words // 2)
        if turn5.get("ok") and t5_cached is not None and t5_pt > 0:
            t5_uncached = t5_pt - int(t5_cached)
            if t5_uncached < min_post_img_uncached:
                failures.append(
                    "turn5 different-image reused stale image KV across distinct images "
                    f"(cached={t5_cached}/{t5_pt}, uncached={t5_uncached} < {min_post_img_uncached})"
                )
    elif turn3_img.get("status") in VISION_REFUSAL_STATUSES:
        mode = "text_only_fail_closed"
        vision_supported = False
        if cfg.require_vision:
            failures.append(
                f"server rejected multimodal image_url with HTTP {turn3_img.get('status')} while require_vision=True"
            )
        if not str(turn3_img.get("error") or "").strip():
            failures.append(f"text-only image_url refusal HTTP {turn3_img.get('status')} returned empty error message")
    else:
        mode = "failed"
        vision_supported = advertised_vision
        failures.append(
            f"turn3 multimodal image_url failed unexpectedly (status={turn3_img.get('status')}): "
            f"{turn3_img.get('error')}"
        )

    post_text_ext = _build_filler(nonce, ext_tokens, "postmm")
    turn6_msgs = [
        *turn2_text_msgs,
        {"role": "assistant", "content": turn2_text.get("content") or "Confirmed."},
        {"role": "user", "content": f"Post-image text turn:\n{post_text_ext}\nConfirm in one short sentence."},
    ]
    turn6_text = chat_request(
        url,
        model,
        {"messages": turn6_msgs, "temperature": 0.0, "max_tokens": cfg.max_tokens},
        cfg.timeout_s,
        stream=True,
    )
    turns["turn6_post_image_text"] = _turn_view(turn6_text)
    if not turn6_text.get("ok"):
        failures.append(f"turn6 post-image shared-prefix text turn failed: {turn6_text.get('error')}")
    else:
        t6_ttft = float(turn6_text.get("ttft_s") or 0.0)
        if t1_ttft > 0:
            ratios["turn6_post_image_text_vs_turn1_ttft"] = round(t6_ttft / t1_ttft, 4)
        if t1_ttft >= cfg.min_cold_ttft_for_ratio_s and t6_ttft > cfg.warm_ttft_ratio_max * t1_ttft:
            failures.append(
                f"turn6 post-image text TTFT ({t6_ttft:.4f}s) > {cfg.warm_ttft_ratio_max:.2f}x cold turn1 TTFT: "
                "image request broke text prefix cache"
            )
        t6_cached = turn6_text.get("cached_tokens")
        if t6_cached is None and t1_ttft < cfg.min_cold_ttft_for_ratio_s:
            failures.append(
                "cold turn1 TTFT below ratio floor and turn6 cached_tokens missing: "
                "post-image text prefix preservation unverified"
            )
        elif t6_cached is not None and t2_cached is not None and t2_cached > 0:
            min_kept = max(1, int(t2_cached * cfg.min_retention_ratio))
            if t6_cached < min_kept:
                failures.append(
                    f"image request broke text prefix cache: turn6 cached_tokens={t6_cached} "
                    f"< {min_kept} (pre-image baseline had {t2_cached})"
                )
        elif t6_cached is not None and t1_pt > 0:
            min_expected = max(1, int(t1_pt * cfg.min_cached_ratio))
            if t6_cached < min_expected:
                failures.append(f"turn6 post-image text cached_tokens={t6_cached} < {min_expected}")

    return {
        "check": "image_prefix_cache",
        "mode": mode,
        "vision_supported": vision_supported,
        "advertised_vision": advertised_vision,
        "passed": not failures,
        "duration_s": round(time.perf_counter() - t0, 3),
        "prefix_tokens_target": prefix_tokens,
        "turns": turns,
        "ratios": ratios,
        "failures": failures,
        "warnings": warnings,
    }


def image_prefix_cache_gate(
    url: str,
    model: str | None = None,
    mock: bool = False,
    require_vision: bool = False,
) -> GateResult:
    """Run image-input + KV prefix-cache verification as a served gate returning GateResult."""
    doc = run_multimodal_prefix_cache_check(
        url,
        model or "mock",
        PrefixCacheConfig(mock=mock, require_vision=require_vision),
    )
    passed = bool(doc.get("passed"))
    mode = doc.get("mode", "unknown")
    t3 = (doc.get("turns") or {}).get("turn3_image") or {}
    t6 = (doc.get("turns") or {}).get("turn6_post_image_text") or {}
    if passed:
        line = (
            f"mode={mode}, img_cached={t3.get('cached_tokens')}, "
            f"post_text_cached={t6.get('cached_tokens')} ({doc.get('duration_s', 0):.2f}s)"
        )
    else:
        line = f"mode={mode}: " + "; ".join(doc.get("failures") or ["failed"])[:220]
    return GateResult(
        "image_prefix_cache",
        passed,
        line,
        metrics={
            "mode": mode,
            "vision_supported": doc.get("vision_supported"),
            "img_cached_tokens": t3.get("cached_tokens"),
            "post_text_cached_tokens": t6.get("cached_tokens"),
        },
    )
