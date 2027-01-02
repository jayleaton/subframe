"""Release-candidate KL matrix, independent-reference provenance, and precision-matrix validation."""

from __future__ import annotations

import math
import re

from . import GateResult

DEFAULT_MAX_MEAN_KL = 0.05
DEFAULT_MAX_P99_KL = 0.25
DEFAULT_MAX_PEAK_KL = 0.50
DEFAULT_MIN_TOP1 = 0.96
DEFAULT_MIN_GREEDY_MATCH = 0.96
DEFAULT_RC_MIN_TOKENS = 256
DEFAULT_RC_MIN_TOP_K = 32
DEFAULT_MAX_MISSING_SUPPORT_RATE = 0.05
DEFAULT_RC_REGIMES = ("decode", "prefill", "batched_decode")

VERDICT_LOSSLESS = "LOSSLESS"
VERDICT_PRECISION_MATCHED = "PRECISION_MATCHED"
VERDICT_LOSSY_FAIL = "LOSSY_FAIL"
VERDICT_DIAGNOSTIC_PASS = "DIAGNOSTIC_PASS"

_SELF_KINDS = frozenset({"SELF_CONSISTENCY_ONLY", "SELF", "MOCK", "MOCK_SELF", "REPEATABILITY_ONLY"})
_INVALID_ENGINES = frozenset({"", "mock", "self", "none", "unknown", "default", "n/a"})
_VALID_ROW_VERDICTS = frozenset({"LOSSLESS", "PRECISION_MATCHED", "LOSSY"})
_MULTI_ROW_REGIMES = frozenset({"prefill", "batched_decode", "verify", "verify16", "verify_mtp", "decode16", "m_ge_8"})

# Higher rank = higher effective numerical precision (used to detect undisclosed drops).
# Use alphanumeric boundaries so underscore-delimited names (e.g. FP8_E4M3, NVFP4_W4A4, Q4_K_M) match cleanly.
_PRECISION_RANKS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"(?<![A-Za-z0-9])(?:fp64|float64)(?![A-Za-z0-9])", re.IGNORECASE), 64),
    (re.compile(r"(?<![A-Za-z0-9])(?:fp32|float32)(?![A-Za-z0-9])", re.IGNORECASE), 32),
    (re.compile(r"(?<![A-Za-z0-9])(?:tf32)(?![A-Za-z0-9])", re.IGNORECASE), 24),
    (re.compile(r"(?<![A-Za-z0-9])(?:bf16|bfloat16|fp16|float16|w16a16)(?![A-Za-z0-9])", re.IGNORECASE), 16),
    (re.compile(r"(?<![A-Za-z0-9])(?:fp8_w8a16|int8_w8a16|w8a16)(?![A-Za-z0-9])", re.IGNORECASE), 12),
    (re.compile(r"(?<![A-Za-z0-9])(?:mxfp8|fp8|e4m3|e5m2|w8a8|int8|q8)(?![A-Za-z0-9])", re.IGNORECASE), 8),
    (re.compile(r"(?<![A-Za-z0-9])(?:q6)(?![A-Za-z0-9])", re.IGNORECASE), 7),
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?:nvfp4_w4a16|mxfp4_w4a16|fp4_w4a16|int4_w4a16|q4_w4a16|w4a16)(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        6,
    ),
    (re.compile(r"(?<![A-Za-z0-9])(?:nvfp4_w4a8|fp4_w4a8|int4_w4a8|w4a8|q5)(?![A-Za-z0-9])", re.IGNORECASE), 5),
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?:nvfp4_w4a4|mxfp4_w4a4|fp4_w4a4|w4a4|nvfp4|mxfp4|fp4|e2m1|int4|q4)(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        4,
    ),
    (re.compile(r"(?<![A-Za-z0-9])(?:q3|int3)(?![A-Za-z0-9])", re.IGNORECASE), 3),
    (re.compile(r"(?<![A-Za-z0-9])(?:w2a16|int2|fp2|q2)(?![A-Za-z0-9])", re.IGNORECASE), 2),
)


def finite_nonneg(value) -> float | None:
    """Return float(value) if value is a finite non-negative int/float (excluding bool), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) and f >= 0.0 else None


def finite_unit(value) -> float | None:
    """Return float(value) if value is a finite number in [0.0, 1.0] (excluding bool), else None."""
    f = finite_nonneg(value)
    return f if f is not None and f <= 1.0 else None


def exact_int(value) -> int | None:
    """Return value if it is an exact non-negative int (excluding bool), else None."""
    return value if type(value) is int and value >= 0 else None


def precision_rank(label: str) -> int | None:
    """Map a precision format string to its lowest effective ordinal rank for drop detection."""
    text = label.strip()
    if not text:
        return None
    remaining = text
    ranks: list[int] = []
    for pattern, rank in _PRECISION_RANKS:
        if pattern.search(remaining):
            ranks.append(rank)
            remaining = pattern.sub(" ", remaining)
    return min(ranks) if ranks else None


def _norm_precision(label: str) -> str:
    return re.sub(r"[\s_-]+", "", label.strip().lower())


def _extract_side(doc: dict, side: str) -> dict:
    raw = doc.get(side)
    out = dict(raw) if isinstance(raw, dict) else {}
    prefix = "ref_" if side == "reference" else "cand_"
    local_aliases = {
        "engine": ("engine", "backend", "engine_name"),
        "build_digest": ("build_digest", "binary_sha256", "binary_digest"),
        "weights_digest": ("weights_digest", "weights_sha256", "weight_digest"),
        "tokenizer_digest": ("tokenizer_digest", "tokenizer_sha256"),
        "template_digest": ("template_digest", "template_sha256"),
        "model_revision": ("model_revision", "checkpoint_revision"),
        "endpoint_id": ("endpoint_id", "backend_instance_id", "service_id"),
    }
    top_aliases = {
        "engine": (f"{prefix}engine", f"{prefix}backend"),
        "build_digest": (f"{prefix}build_digest", f"{prefix}binary_sha256", f"{prefix}binary_digest"),
        "weights_digest": (f"{prefix}weights_digest", f"{prefix}weights_sha256", f"{prefix}weight_digest"),
        "tokenizer_digest": (f"{prefix}tokenizer_digest", f"{prefix}tokenizer_sha256"),
        "template_digest": (f"{prefix}template_digest", f"{prefix}template_sha256"),
        "model_revision": (f"{prefix}model_revision", f"{prefix}checkpoint_revision"),
        "endpoint_id": (f"{prefix}endpoint_id", f"{prefix}backend_instance_id", f"{prefix}service_id"),
    }
    for canonical, keys in local_aliases.items():
        if out.get(canonical):
            continue
        for key in keys:
            val = out.get(key)
            if isinstance(val, str) and val.strip():
                out[canonical] = val.strip()
                break
        if out.get(canonical):
            continue
        for key in top_aliases[canonical]:
            val = doc.get(key)
            if isinstance(val, str) and val.strip():
                out[canonical] = val.strip()
                break
    if side == "candidate" and not out.get("engine") and isinstance(doc.get("backend"), str) and doc["backend"].strip():
        out["engine"] = doc["backend"].strip()
    return out


def validate_provenance(doc: dict, *, required: bool) -> tuple[list[str], bool]:
    """Validate independent reference provenance; returns (problems, has_independent_provenance)."""
    problems: list[str] = []
    kind = str(doc.get("comparison_kind") or "").strip().upper()
    if doc.get("self_consistency_only") is True or kind in _SELF_KINDS:
        problems.append("comparison is SELF_CONSISTENCY_ONLY (independent numerical reference required)")
    if doc.get("circular_reference") is True:
        problems.append("circular reference baseline is not permitted")

    ref_raw = doc.get("reference")
    has_ref = isinstance(ref_raw, dict) or any(
        isinstance(doc.get(k), str) and doc[k].strip() for k in ("ref_engine", "ref_backend", "ref_build_digest")
    )
    if not has_ref:
        if required:
            problems.append("missing independent reference identity (reference engine and build_digest required)")
        return problems, False

    cand = _extract_side(doc, "candidate")
    ref = _extract_side(doc, "reference")
    if ref.get("independent") is False:
        problems.append("reference marked independent=false")
    if ref.get("circular") is True:
        problems.append("reference marked circular=true")

    c_eng = str(cand.get("engine") or "").strip()
    r_eng = str(ref.get("engine") or "").strip()
    c_build = str(cand.get("build_digest") or "").strip()
    r_build = str(ref.get("build_digest") or "").strip()

    if c_eng.lower() in _INVALID_ENGINES:
        problems.append(f"invalid candidate engine identity {c_eng!r}")
    if r_eng.lower() in _INVALID_ENGINES:
        problems.append(f"invalid reference engine identity {r_eng!r}")
    if not c_build or not r_build:
        problems.append("missing candidate or reference build_digest")
    elif c_build == r_build:
        problems.append("candidate and reference share identical build_digest (self/copied binary)")

    if c_eng and r_eng and c_eng.lower() == r_eng.lower():
        problems.append(f"candidate and reference engine are identical ({c_eng!r})")

    c_aliases = {str(a).strip().lower() for a in cand.get("aliases") or () if str(a).strip()}
    r_aliases = {str(a).strip().lower() for a in ref.get("aliases") or () if str(a).strip()}
    if (c_eng and c_eng.lower() in r_aliases) or (r_eng and r_eng.lower() in c_aliases) or (c_aliases & r_aliases):
        problems.append("candidate and reference share an alias (non-independent reference)")

    if ref.get("derived_from") and ref.get("derived_from") in (c_eng, c_build):
        problems.append("reference is derived from candidate (circular baseline)")
    if ref.get("baseline_of") and ref.get("baseline_of") in (c_eng, c_build) and not r_build:
        problems.append("circular baseline without distinct reference build")

    c_ep, r_ep = cand.get("endpoint_id"), ref.get("endpoint_id")
    if c_ep and r_ep and c_ep == r_ep:
        problems.append(f"candidate and reference share endpoint_id {c_ep!r} (same backend behind URLs)")

    if required:
        if not cand.get("weights_digest") or not ref.get("weights_digest"):
            problems.append("missing candidate or reference weights_digest")
        if not cand.get("tokenizer_digest") or not ref.get("tokenizer_digest"):
            problems.append("missing candidate or reference tokenizer_digest")

    for shared_key in ("tokenizer_digest", "template_digest", "model_revision"):
        c_val, r_val = cand.get(shared_key), ref.get(shared_key)
        if c_val and r_val and c_val != r_val:
            problems.append(f"{shared_key} mismatch between candidate and reference")

    return problems, (not problems)


def _check_precision_pair(label: str, axis: str | None, ref_p: str, cand_p: str) -> str | None:
    ref_rank, cand_rank = precision_rank(ref_p), precision_rank(cand_p)
    scope = f" {axis}" if axis else ""
    if ref_rank is not None and cand_rank is not None:
        if cand_rank < ref_rank:
            return f"precision_matrix[{label}] undisclosed{scope} precision drop ({ref_p} -> {cand_p})"
        return None
    if _norm_precision(cand_p) != _norm_precision(ref_p):
        return f"precision_matrix[{label}] unverified{scope} precision change ({ref_p} -> {cand_p})"
    return None


def validate_precision_matrix(
    doc: dict,
    *,
    required: bool,
    required_regimes: tuple[str, ...],
) -> tuple[list[str], bool, bool]:
    """Validate precision_matrix rows; returns (problems, present_and_valid, all_lossless)."""
    raw = doc.get("precision_matrix")
    if raw is None:
        if required:
            return ["missing precision_matrix audit rows"], False, False
        return [], False, False
    if not isinstance(raw, list) or not raw:
        return ["precision_matrix must be a non-empty list of row objects"], False, False

    problems: list[str] = []
    covered_regimes: set[str] = set()
    has_wildcard = False
    all_lossless = True

    for idx, row in enumerate(raw):
        if not isinstance(row, dict):
            problems.append(f"precision_matrix[{idx}] must be an object")
            all_lossless = False
            continue
        op = str(row.get("op") or row.get("layer") or "").strip()
        ref_p = str(row.get("reference_precision") or row.get("reference") or "").strip()
        cand_p = str(row.get("candidate_precision") or row.get("candidate") or "").strip()
        verdict = str(row.get("verdict") or "").strip().upper()
        regime = str(row.get("regime") or "*").strip()
        if regime in ("*", "all"):
            has_wildcard = True
        else:
            covered_regimes.add(regime)

        label = op or f"row[{idx}]"
        if not op:
            problems.append(f"precision_matrix[{idx}] missing op/layer name")
        if not ref_p or not cand_p:
            problems.append(f"precision_matrix[{label}] missing reference_precision or candidate_precision")
            all_lossless = False
            continue
        if verdict not in _VALID_ROW_VERDICTS:
            problems.append(f"precision_matrix[{label}] invalid verdict {verdict!r}")
            all_lossless = False
        if verdict == "LOSSY" or row.get("lossy_shortcut") is True or row.get("precision_drop") is True:
            problems.append(f"precision_matrix[{label}] reports LOSSY precision/approximation ({ref_p} -> {cand_p})")
            all_lossless = False
            continue

        if err := _check_precision_pair(label, None, ref_p, cand_p):
            problems.append(err)
            all_lossless = False
        for axis in ("weights", "activations", "kv", "accumulation"):
            r_ax = str(row.get(f"reference_{axis}") or "").strip()
            c_ax = str(row.get(f"candidate_{axis}") or "").strip()
            if r_ax and c_ax and (err := _check_precision_pair(label, axis, r_ax, c_ax)):
                problems.append(err)
                all_lossless = False
        if verdict == "LOSSLESS" and _norm_precision(cand_p) != _norm_precision(ref_p):
            problems.append(f"precision_matrix[{label}] claims LOSSLESS despite format change ({ref_p} -> {cand_p})")
            all_lossless = False
        if verdict != "LOSSLESS":
            all_lossless = False

    if required and not has_wildcard:
        missing = [r for r in required_regimes if r not in covered_regimes]
        if missing:
            problems.append(f"precision_matrix missing coverage for regimes: {', '.join(missing)}")

    return problems, (not problems), (all_lossless and not problems)


def _check_greedy(cell: dict, label: str, *, required: bool, min_match: float) -> tuple[list[str], int | None]:
    problems: list[str] = []
    pg = cell.get("paired_greedy") if isinstance(cell.get("paired_greedy"), dict) else {}
    g_tokens = exact_int(pg.get("tokens", cell.get("greedy_tokens")))
    g_div = exact_int(pg.get("divergences", cell.get("greedy_divergences")))
    raw_rate = pg.get("match_rate", cell.get("greedy_match_rate"))
    g_rate = finite_unit(raw_rate) if raw_rate is not None else None

    if raw_rate is not None and g_rate is None:
        problems.append(f"{label}: greedy_match_rate must be finite in [0, 1]")
    if g_tokens is not None and g_div is not None:
        if g_tokens == 0:
            problems.append(f"{label}: paired greedy tokens must be >= 1")
        elif g_div > g_tokens:
            problems.append(f"{label}: greedy_divergences {g_div} > greedy_tokens {g_tokens}")
        else:
            derived = (g_tokens - g_div) / g_tokens
            if g_rate is not None and abs(derived - g_rate) > 1e-4:
                problems.append(f"{label}: greedy_match_rate {g_rate:.4f} disagrees with {g_div}/{g_tokens}")
            g_rate = derived
    elif g_div is not None and g_tokens is None:
        problems.append(f"{label}: greedy_divergences provided without greedy_tokens")

    if g_rate is None:
        if required:
            problems.append(f"{label}: missing paired greedy parity metrics")
        return problems, g_div

    if g_rate < min_match:
        problems.append(f"{label}: greedy_match_rate {g_rate:.4f} < {min_match:.4f}")
    return problems, g_div


def _effective_budget(cell: dict, key: str, caller_limit: float, label: str, problems: list[str]) -> float:
    raw = cell.get(key)
    if raw is None:
        return caller_limit
    parsed = finite_nonneg(raw)
    if parsed is None:
        problems.append(f"{label}: {key} must be finite and non-negative")
        return caller_limit
    return min(caller_limit, parsed)


def validate_regime_cell(
    name: str,
    cell: dict,
    *,
    release_candidate: bool,
    max_mean_kl: float,
    max_p99_kl: float,
    max_peak_kl: float,
    min_tokens: int,
    min_top1: float,
    min_greedy_match: float,
    min_top_k: int,
    max_missing_support_rate: float,
) -> tuple[list[str], dict, bool]:
    """Validate one KL regime cell; returns (problems, summary_metrics, exact_lossless)."""
    if not isinstance(cell, dict):
        return [f"{name}: regime entry must be a JSON object"], {}, False

    problems: list[str] = []
    mean_kl = finite_nonneg(cell.get("mean_kl"))
    peak_kl = finite_nonneg(cell.get("peak_kl"))
    if mean_kl is None or peak_kl is None:
        return [f"{name}: missing finite non-negative mean_kl or peak_kl"], {}, False

    raw_p99 = cell.get("p99_kl")
    p99_kl = finite_nonneg(raw_p99) if raw_p99 is not None else None
    if raw_p99 is not None and p99_kl is None:
        problems.append(f"{name}: p99_kl must be finite and non-negative")
    elif release_candidate and p99_kl is None:
        problems.append(f"{name}: missing p99_kl")

    raw_p95 = cell.get("p95_kl")
    if raw_p95 is not None and finite_nonneg(raw_p95) is None:
        problems.append(f"{name}: p95_kl must be finite and non-negative")

    tokens = cell.get("tokens_compared")
    tok_int = exact_int(tokens)
    if min_tokens > 0:
        if tok_int is None or tok_int < min_tokens:
            problems.append(f"{name}: tokens_compared={tokens} < {min_tokens}")
    elif tokens is not None and tok_int is None:
        problems.append(f"{name}: tokens_compared={tokens} must be a non-negative integer")

    if "scored_positions" in cell:
        scored = exact_int(cell.get("scored_positions"))
        if scored is None or (tok_int is not None and scored != tok_int):
            problems.append(f"{name}: scored_positions={cell.get('scored_positions')} mismatches tokens_compared")

    eff_mean = _effective_budget(cell, "max_mean_kl", max_mean_kl, name, problems)
    eff_peak = _effective_budget(cell, "max_peak_kl", max_peak_kl, name, problems)
    eff_p99 = _effective_budget(cell, "max_p99_kl", max_p99_kl, name, problems)

    if mean_kl > eff_mean:
        problems.append(f"{name}: mean_kl {mean_kl:.5f} > {eff_mean:.5f}")
    if p99_kl is not None and p99_kl > eff_p99:
        problems.append(f"{name}: p99_kl {p99_kl:.5f} > {eff_p99:.5f}")
    if peak_kl > eff_peak:
        problems.append(f"{name}: peak_kl {peak_kl:.5f} > {eff_peak:.5f}")
    if mean_kl > peak_kl + 1e-9:
        problems.append(f"{name}: mean_kl {mean_kl:.5f} > peak_kl {peak_kl:.5f}")
    if p99_kl is not None and p99_kl > peak_kl + 1e-9:
        problems.append(f"{name}: p99_kl {p99_kl:.5f} > peak_kl {peak_kl:.5f}")

    # Top-1 agreement validation (always validate if present, required in RC mode).
    raw_top1_rate = cell.get("top1_match_rate")
    raw_top1_matches = cell.get("top1_matches")
    top1_rate = finite_unit(raw_top1_rate) if raw_top1_rate is not None else None
    if raw_top1_rate is not None and top1_rate is None:
        problems.append(f"{name}: top1_match_rate must be finite in [0, 1]")
    if raw_top1_matches is not None:
        m_int = exact_int(raw_top1_matches)
        if m_int is None or (tok_int is not None and m_int > tok_int):
            problems.append(f"{name}: invalid top1_matches={raw_top1_matches}")
        elif tok_int and tok_int > 0:
            derived = m_int / tok_int
            if top1_rate is not None and abs(derived - top1_rate) > 1e-4:
                problems.append(f"{name}: top1_match_rate {top1_rate:.4f} disagrees with {m_int}/{tok_int}")
            top1_rate = derived
    if top1_rate is None:
        if release_candidate:
            problems.append(f"{name}: missing top1_match_rate")
    elif top1_rate < min_top1:
        problems.append(f"{name}: top1_match_rate {top1_rate:.4f} < {min_top1:.4f}")

    # Top-K support accounting (validated whenever present, required in RC mode).
    top_k = exact_int(cell.get("top_k")) if "top_k" in cell else None
    ref_entries = exact_int(cell.get("ref_support_entries")) if "ref_support_entries" in cell else None
    miss_count = exact_int(cell.get("missing_support_count")) if "missing_support_count" in cell else None
    if "top_k" in cell and (top_k is None or top_k < 1):
        problems.append(f"{name}: top_k must be a positive integer")
    if release_candidate and (top_k is None or top_k < min_top_k):
        problems.append(f"{name}: top_k={cell.get('top_k')} < {min_top_k}")
    if "ref_support_entries" in cell and (ref_entries is None or (tok_int and ref_entries < tok_int)):
        problems.append(f"{name}: invalid ref_support_entries={cell.get('ref_support_entries')}")
    if release_candidate and ref_entries is None:
        problems.append(f"{name}: missing ref_support_entries")
    if "missing_support_count" in cell and miss_count is None:
        problems.append(f"{name}: missing_support_count must be a non-negative integer")
    if release_candidate and miss_count is None:
        problems.append(f"{name}: missing missing_support_count")
    if miss_count is not None and ref_entries is not None and ref_entries > 0:
        if miss_count > ref_entries:
            problems.append(f"{name}: missing_support_count {miss_count} > ref_support_entries {ref_entries}")
        elif miss_count / ref_entries > max_missing_support_rate:
            problems.append(
                f"{name}: missing_support rate {miss_count / ref_entries:.4f} > {max_missing_support_rate:.4f}"
            )
    if "missing_support_rows" in cell:
        miss_rows = exact_int(cell.get("missing_support_rows"))
        if miss_rows is None or (tok_int is not None and miss_rows > tok_int):
            problems.append(f"{name}: invalid missing_support_rows={cell.get('missing_support_rows')}")

    # Multi-row dispatch truthfulness guard (reject M=1 masquerading as prefill/batched).
    observed_m = cell.get("observed_m", cell.get("row_count"))
    if observed_m is not None:
        obs_int = exact_int(observed_m)
        if obs_int is None or obs_int < 1:
            problems.append(f"{name}: observed_m must be a positive integer")
        elif name.lower() in _MULTI_ROW_REGIMES and obs_int < 2:
            problems.append(f"{name}: observed_m={obs_int} < 2 (single-row replay cannot prove {name})")

    g_problems, g_div = _check_greedy(cell, name, required=release_candidate, min_match=min_greedy_match)
    problems.extend(g_problems)

    exact_lossless = (
        not problems
        and cell.get("bit_identical_logits") is True
        and mean_kl == 0.0
        and peak_kl == 0.0
        and (p99_kl == 0.0)
        and top1_rate == 1.0
        and (miss_count == 0)
        and (g_div == 0)
    )
    summary = {
        "mean_kl": round(mean_kl, 6),
        "peak_kl": round(peak_kl, 6),
        **({"p99_kl": round(p99_kl, 6)} if p99_kl is not None else {}),
        **({"tokens_compared": tok_int} if tok_int is not None else {}),
        **({"top1_match_rate": round(top1_rate, 6)} if top1_rate is not None else {}),
        **({"top_k": top_k} if top_k is not None else {}),
    }
    return problems, summary, exact_lossless


def normalize_regimes(doc: dict) -> tuple[dict[str, dict] | None, list[str]]:
    """Extract regimes dict from either mapping or list form; returns (mapping_or_none, errors)."""
    raw = doc.get("regimes")
    if raw is None:
        return None, []
    if isinstance(raw, dict):
        if not raw:
            return None, ["regimes mapping must not be empty"]
        return {str(k): v for k, v in raw.items()}, []
    if isinstance(raw, list):
        if not raw:
            return None, ["regimes list must not be empty"]
        out: dict[str, dict] = {}
        errors: list[str] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                errors.append(f"regimes[{idx}] must be an object")
                continue
            key = str(item.get("regime") or item.get("name") or item.get("mode") or "").strip()
            if not key:
                errors.append(f"regimes[{idx}] missing regime/name/mode key")
                continue
            if key in out:
                errors.append(f"duplicate regime {key!r}")
                continue
            out[key] = item
        return (out if out else None), errors
    return None, ["regimes must be a JSON object or list"]


def check_duplicate_traces(regimes: dict[str, dict]) -> list[str]:
    """Reject distinct regimes claiming the exact same trace_digest / trace_id."""
    seen: dict[str, str] = {}
    problems: list[str] = []
    for name, cell in regimes.items():
        if not isinstance(cell, dict):
            continue
        tid = str(cell.get("trace_digest") or cell.get("trace_id") or "").strip()
        if not tid:
            continue
        if tid in seen:
            problems.append(f"regimes {seen[tid]!r} and {name!r} share identical trace_digest {tid!r}")
        else:
            seen[tid] = name
    return problems


def rc_missing_gate_result() -> GateResult:
    """Fail-closed GateResult when --release-candidate is set without --kl-cmd or --kl-receipt."""
    return GateResult(
        "kl_eval",
        False,
        "release-candidate mode requires --kl-cmd or --kl-receipt (independent-ref multi-regime KL + precision matrix)",
        metrics={"verdict": VERDICT_LOSSY_FAIL, "release_candidate": True},
    )
