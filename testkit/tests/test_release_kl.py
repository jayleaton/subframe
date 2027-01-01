"""Tests for fail-closed release-candidate gating, multi-regime KL + precision matrix, and RC selftest controls."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from recipe_testkit import cli, receipt, results
from recipe_testkit.gates import kl_eval


def _rc_head() -> dict:
    return {
        "kit": "subframe-0.1.0",
        "dev": True,
        "recipe": "mock-model",
        "target": "candidate",
        "machine": {"gpu_sku": "mock-gpu", "gpu_count": 1, "card_topology": "single", "tp": 1, "pp": 1},
    }


def test_evaluate_kl_doc_release_candidate_controls_and_verdicts():
    clean = kl_eval.clean_independent_control_doc(lossless=False)
    res = kl_eval.evaluate_kl_doc(clean, release_candidate=True)
    assert res.passed, res.line
    assert res.metrics["verdict"] == kl_eval.VERDICT_PRECISION_MATCHED
    assert set(res.metrics["regimes"]) == {"decode", "prefill", "batched_decode"}

    lossless = kl_eval.clean_independent_control_doc(lossless=True)
    res_exact = kl_eval.evaluate_kl_doc(lossless, release_candidate=True)
    assert res_exact.passed, res_exact.line
    assert res_exact.metrics["verdict"] == kl_eval.VERDICT_LOSSLESS

    # Zero truncated KL alone without bit_identical_logits proof cannot claim LOSSLESS.
    zero_no_exact = copy.deepcopy(lossless)
    for cell in zero_no_exact["regimes"].values():
        cell["bit_identical_logits"] = False
    res_no_exact = kl_eval.evaluate_kl_doc(zero_no_exact, release_candidate=True)
    assert res_no_exact.passed, res_no_exact.line
    assert res_no_exact.metrics["verdict"] == kl_eval.VERDICT_PRECISION_MATCHED


def test_evaluate_kl_doc_rejects_all_planted_rc_faults():
    faults = dict(kl_eval.planted_rc_kl_faults())
    for expected_name in (
        "self_kl_zero",
        "one_token_zero_top1",
        "missing_regime_cell",
        "nan_metric",
        "failing_minority_m8",
        "undisclosed_precision_drop",
        "circular_reference",
        "same_backend_endpoint",
    ):
        assert expected_name in faults
        res = kl_eval.evaluate_kl_doc(copy.deepcopy(faults[expected_name]), release_candidate=True)
        assert not res.passed, f"{expected_name} unexpectedly passed: {res.line}"
        assert res.metrics["verdict"] == kl_eval.VERDICT_LOSSY_FAIL

    # Planted 1-token 0/1 fixture and SELF_CONSISTENCY_ONLY also fail even in non-RC mode.
    for key in ("one_token_zero_top1", "self_kl_zero"):
        non_rc = kl_eval.evaluate_kl_doc(copy.deepcopy(faults[key]), release_candidate=False)
        assert not non_rc.passed, f"{key} should fail non-RC too"
        assert non_rc.metrics["verdict"] == kl_eval.VERDICT_LOSSY_FAIL


def test_evaluate_kl_doc_catches_additional_edge_cheats():
    base = kl_eval.clean_independent_control_doc(lossless=False)

    # Missing reference identity entirely.
    no_ref = copy.deepcopy(base)
    del no_ref["reference"]
    res_no_ref = kl_eval.evaluate_kl_doc(no_ref, release_candidate=True)
    assert not res_no_ref.passed and "missing independent reference" in res_no_ref.line

    # Inf metric.
    inf_doc = copy.deepcopy(base)
    inf_doc["regimes"]["decode"]["p99_kl"] = float("inf")
    res_inf = kl_eval.evaluate_kl_doc(inf_doc, release_candidate=True)
    assert not res_inf.passed and "p99_kl" in res_inf.line

    # Under-counted tokens (< 256) in RC mode.
    short_doc = copy.deepcopy(base)
    short_doc["regimes"]["decode"]["tokens_compared"] = 64
    short_doc["regimes"]["decode"]["top1_matches"] = 64
    short_doc["regimes"]["decode"]["top1_match_rate"] = 1.0
    res_short = kl_eval.evaluate_kl_doc(short_doc, release_candidate=True)
    assert not res_short.passed and "tokens_compared" in res_short.line

    # Duplicate trace digest across distinct regimes (duplicated replay).
    dup_trace = copy.deepcopy(base)
    dup_trace["regimes"]["prefill"]["trace_digest"] = dup_trace["regimes"]["decode"]["trace_digest"]
    res_dup = kl_eval.evaluate_kl_doc(dup_trace, release_candidate=True)
    assert not res_dup.passed and "trace_digest" in res_dup.line

    # Prefill claiming M=1 single-row replay.
    m1_prefill = copy.deepcopy(base)
    m1_prefill["regimes"]["prefill"]["observed_m"] = 1
    res_m1 = kl_eval.evaluate_kl_doc(m1_prefill, release_candidate=True)
    assert not res_m1.passed and "observed_m=1 < 2" in res_m1.line

    # BF16 -> MXFP8 undisclosed activation/weight drop.
    bf16_drop = copy.deepcopy(base)
    bf16_drop["precision_matrix"][0]["candidate_precision"] = "MXFP8"
    res_bf16 = kl_eval.evaluate_kl_doc(bf16_drop, release_candidate=True)
    assert not res_bf16.passed and "undisclosed precision drop" in res_bf16.line

    # Paired greedy divergence over budget.
    bad_greedy = copy.deepcopy(base)
    bad_greedy["regimes"]["prefill"]["paired_greedy"] = {"tokens": 256, "divergences": 40, "match_rate": 216 / 256}
    res_greedy = kl_eval.evaluate_kl_doc(bad_greedy, release_candidate=True)
    assert not res_greedy.passed and "greedy_match_rate" in res_greedy.line

    # Support collapse (excess missing_support_count).
    bad_support = copy.deepcopy(base)
    bad_support["regimes"]["decode"]["missing_support_count"] = 2000
    res_sup = kl_eval.evaluate_kl_doc(bad_support, release_candidate=True)
    assert not res_sup.passed and "missing_support rate" in res_sup.line


def test_gate_release_candidate_cli_fail_closed_and_receipt(tmp_path: Path, capsys):
    # Cannot combine --release-candidate with --quick, --skip kl_eval, or --only without kl_eval.
    assert cli.main(["gate", "--release-candidate", "--mock", "--quick"]) == 2
    assert cli.main(["gate", "--release-candidate", "--mock", "--skip", "kl_eval"]) == 2
    assert cli.main(["gate", "--release-candidate", "--mock", "--only", "canary"]) == 2

    # Missing --kl-cmd and --kl-receipt must FAIL RED (never silently skipped).
    rec_missing = tmp_path / "rc-missing.json"
    code_missing = cli.main(
        [
            "gate",
            "--release-candidate",
            "--url",
            "http://127.0.0.1:1",
            "--only",
            "kl_eval",
            "--receipt",
            str(rec_missing),
            "--head",
            json.dumps(_rc_head()),
        ]
    )
    assert code_missing == 1
    doc_missing = receipt.verify(rec_missing)
    assert doc_missing["release_candidate"] is True
    assert doc_missing["passed"] is False
    assert doc_missing["kl_verdict"] == kl_eval.VERDICT_LOSSY_FAIL
    assert doc_missing["results"][0]["skipped"] is False
    rendered_fail = results.render([("rc-missing.json", doc_missing)])
    assert "| FAIL (dev) |" in rendered_fail and "kl=LOSSY_FAIL" in rendered_fail

    # Clean RC KL receipt passes focused --only kl_eval.
    clean_kl = tmp_path / "clean-kl.json"
    clean_kl.write_text(json.dumps(kl_eval.clean_independent_control_doc(lossless=False)))
    rec_ok = tmp_path / "rc-ok.json"
    code_ok = cli.main(
        [
            "gate",
            "--release-candidate",
            "--url",
            "http://127.0.0.1:1",
            "--only",
            "kl_eval",
            "--kl-receipt",
            str(clean_kl),
            "--receipt",
            str(rec_ok),
            "--head",
            json.dumps(_rc_head()),
        ]
    )
    assert code_ok == 0
    doc_ok = receipt.verify(rec_ok)
    assert doc_ok["passed"] is True
    assert doc_ok["kl_verdict"] == kl_eval.VERDICT_PRECISION_MATCHED
    rendered_ok = results.render([("rc-ok.json", doc_ok)])
    assert "| PASS (dev) | 1/1 passed (kl=PRECISION_MATCHED) |" in rendered_ok

    # Full --release-candidate --mock runs all 13 gates with 0 skips and writes valid receipt.
    rec_full = tmp_path / "rc-full.json"
    code_full = cli.main(
        [
            "gate",
            "--release-candidate",
            "--mock",
            "--receipt",
            str(rec_full),
            "--head",
            json.dumps(_rc_head()),
        ]
    )
    assert code_full == 0
    doc_full = receipt.verify(rec_full)
    assert doc_full["passed"] is True
    assert len(doc_full["results"]) == len(cli.ORDER) == 13
    assert all(r["passed"] and not r["skipped"] for r in doc_full["results"])
    assert doc_full["kl_verdict"] == kl_eval.VERDICT_PRECISION_MATCHED

    # Full --release-candidate against a real URL without required fixtures fails on skipped gates.
    args = cli.parser().parse_args(["mock"])
    with cli.stand_in(cli.inputs(args, samples=True)) as server:
        code_partial = cli.main(
            [
                "gate",
                "--release-candidate",
                "--url",
                server.url,
                "--kl-receipt",
                str(clean_kl),
            ]
        )
    captured = capsys.readouterr()
    assert code_partial == 1
    assert "release-candidate gate(s) skipped" in captured.err


def test_run_selftest_verifies_all_rc_kl_controls(capsys):
    code = cli.main(["selftest"])
    out = capsys.readouterr().out
    assert code == 0, out
    for expected in (
        "rc_clean_precision_matched",
        "rc_clean_lossless",
        "rc_fault_self_kl_zero",
        "rc_fault_one_token_zero_top1",
        "rc_fault_missing_regime_cell",
        "rc_fault_nan_metric",
        "rc_fault_failing_minority_m8",
        "rc_fault_undisclosed_precision_drop",
        "rc_missing_kl_input",
    ):
        assert expected in out, f"missing {expected} in selftest output:\n{out}"
