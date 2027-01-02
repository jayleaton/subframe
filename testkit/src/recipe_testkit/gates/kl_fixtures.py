"""Clean positive controls and planted-fault fixtures for release-candidate KL verification and selftest."""

from __future__ import annotations

import copy

from .kl_release import VERDICT_LOSSLESS, VERDICT_PRECISION_MATCHED


def clean_independent_control_doc(*, lossless: bool = False) -> dict:
    """Build a complete, valid independent-reference multi-regime RC KL + precision matrix control."""
    verdict = VERDICT_LOSSLESS if lossless else VERDICT_PRECISION_MATCHED
    kl_mean = 0.0 if lossless else 0.0012
    kl_p99 = 0.0 if lossless else 0.0085
    kl_peak = 0.0 if lossless else 0.014
    top1_matches = 256 if lossless else 255
    g_div = 0 if lossless else 1

    def _cell(mode: str, obs_m: int, trace: str) -> dict:
        return {
            "mode": mode,
            "observed_m": obs_m,
            "trace_digest": trace,
            "tokens_compared": 256,
            "top_k": 64,
            "ref_support_entries": 256 * 64,
            "missing_support_count": 0,
            "missing_support_rows": 0,
            "mean_kl": kl_mean,
            "p99_kl": kl_p99,
            "peak_kl": kl_peak,
            "top1_matches": top1_matches,
            "top1_match_rate": top1_matches / 256,
            "paired_greedy": {"tokens": 256, "divergences": g_div, "match_rate": (256 - g_div) / 256},
            "bit_identical_logits": lossless,
        }

    regimes = {
        "decode": _cell("decode", 1, "sha256:trace_decode_m1"),
        "prefill": _cell("prefill", 256, "sha256:trace_prefill_m256"),
        "batched_decode": _cell("batched_decode", 8, "sha256:trace_batched_m8"),
    }
    return {
        "backend": "candidate-core",
        "comparison_kind": "INDEPENDENT_REFERENCE",
        "estimator": "topk_truncated_kl_approx",
        "fallback_policy": "cand_min_log_prob_minus_2",
        "mean_kl": kl_mean,
        "p99_kl": kl_p99,
        "peak_kl": kl_peak,
        "tokens_compared": 256 * len(regimes),
        "top_k": 64,
        "top1_match_rate": top1_matches / 256,
        "candidate": {
            "engine": "candidate-core",
            "build_digest": "sha256:" + "a" * 64,
            "weights_digest": "sha256:" + "c" * 64,
            "tokenizer_digest": "sha256:" + "d" * 64,
            "endpoint_id": "cand-ep-01",
        },
        "reference": {
            "engine": "independent-ref-core",
            "build_digest": "sha256:" + "b" * 64,
            "weights_digest": "sha256:" + "c" * 64,
            "tokenizer_digest": "sha256:" + "d" * 64,
            "endpoint_id": "ref-ep-01",
            "independent": True,
        },
        "regimes": regimes,
        "precision_matrix": [
            {
                "op": "embeddings_and_projections",
                "regime": "*",
                "reference_precision": "BF16",
                "candidate_precision": "BF16",
                "verdict": verdict,
            },
            {
                "op": "moe_and_attention",
                "regime": "prefill",
                "reference_precision": "W4A16",
                "candidate_precision": "W4A16",
                "verdict": verdict,
            },
        ],
    }


def planted_rc_kl_faults() -> list[tuple[str, dict]]:
    """Return named planted-fault KL documents that must all FAIL RED in release-candidate mode."""
    base = clean_independent_control_doc(lossless=False)

    # True 0/0 self-consistency KL replay (256/256 top-1, zero KL, but same engine/build).
    self_kl = clean_independent_control_doc(lossless=True)
    self_kl["comparison_kind"] = "SELF_CONSISTENCY_ONLY"
    self_kl["reference"]["engine"] = self_kl["candidate"]["engine"]
    self_kl["reference"]["build_digest"] = self_kl["candidate"]["build_digest"]

    one_tok = {"mean_kl": 0.0, "peak_kl": 0.0, "tokens_compared": 1, "top1_matches": 0, "top1_match_rate": 0.0}

    missing_cell = copy.deepcopy(base)
    del missing_cell["regimes"]["prefill"]

    nan_metric = copy.deepcopy(base)
    nan_metric["regimes"]["prefill"]["mean_kl"] = float("nan")

    minority_m8 = copy.deepcopy(base)
    minority_m8["regimes"]["batched_decode"]["mean_kl"] = 1.423667
    minority_m8["regimes"]["batched_decode"]["p99_kl"] = 6.12
    minority_m8["regimes"]["batched_decode"]["peak_kl"] = 8.886328
    minority_m8["regimes"]["batched_decode"]["top1_matches"] = 140
    minority_m8["regimes"]["batched_decode"]["top1_match_rate"] = 140 / 256

    precision_drop = copy.deepcopy(base)
    precision_drop["precision_matrix"].append(
        {
            "op": "router_experts_m_ge_8",
            "regime": "batched_decode",
            "reference_precision": "W4A16",
            "candidate_precision": "W4A4",
            "verdict": VERDICT_PRECISION_MATCHED,
        }
    )

    circular_ref = copy.deepcopy(base)
    circular_ref["reference"]["derived_from"] = circular_ref["candidate"]["build_digest"]

    same_ep = copy.deepcopy(base)
    same_ep["reference"]["endpoint_id"] = same_ep["candidate"]["endpoint_id"]

    return [
        ("self_kl_zero", self_kl),
        ("one_token_zero_top1", one_tok),
        ("missing_regime_cell", missing_cell),
        ("nan_metric", nan_metric),
        ("failing_minority_m8", minority_m8),
        ("undisclosed_precision_drop", precision_drop),
        ("circular_reference", circular_ref),
        ("same_backend_endpoint", same_ep),
    ]
