"""Tests for all 13 verification gates, selftest, readiness, coding-acceptance, and KL eval hook."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

from recipe_testkit import cli, coding_acceptance, prefill_utilization_check, readiness, receipt, results
from recipe_testkit.gates import hashes, kl_eval, skipped


def test_selftest_all_thirteen_gates_pass_clean_and_fail_planted():
    args = cli.parser().parse_args(["selftest"])
    clean, planted = cli.selftest(cli.inputs(args, samples=True))
    assert len(clean) == len(cli.ORDER) == 13
    for res in clean:
        assert not res.skipped, f"{res.gate} was skipped"
        assert res.passed, f"{res.gate} failed clean: {res.line}"
        assert not planted[res.gate].passed, f"{res.gate} stayed green under planted fault"


def test_gate_help_documents_head_machine_schema():
    gate_help = cli.parser()._subparsers._group_actions[0].choices["gate"].format_help()
    for key in ("kit", "dev", "recipe", "gpu_sku", "gpu_count", "card_topology"):
        assert key in gate_help, f"gate --help missing {key!r}: {gate_help}"


def test_gate_mock_writes_verified_receipt(tmp_path: Path):
    out = tmp_path / "gate.json"
    head = json.dumps(
        {
            "kit": "subframe-0.1.0",
            "dev": True,
            "recipe": "mock-model",
            "target": "default",
            "machine": {"gpu_sku": "mock-gpu", "gpu_count": 1, "card_topology": "mock", "tp": 1, "pp": 1},
        }
    )
    code = cli.main(["gate", "--mock", "--only", "hashes,canary,kl_eval", "--receipt", str(out), "--head", head])
    assert code == 0
    doc = receipt.verify(out)
    assert len(doc["results"]) == 3
    assert all(r["passed"] for r in doc["results"])


def test_kl_eval_thresholds_and_custom_command(tmp_path: Path):
    script = tmp_path / "emit_kl.py"
    script.write_text(
        "import json, sys\n"
        "out = sys.argv[1]\n"
        "mean_kl = float(sys.argv[2])\n"
        "peak_kl = float(sys.argv[3])\n"
        "open(out, 'w').write(json.dumps({'mean_kl': mean_kl, 'peak_kl': peak_kl, 'tokens_compared': 256}))\n"
    )
    py = shlex.quote(sys.executable)
    ok = kl_eval.kl_eval(f"{py} {shlex.quote(str(script))} {{out}} 0.01 0.08", "http://127.0.0.1:1")
    assert ok.passed
    assert ok.metrics["mean_kl"] == 0.01

    bad = kl_eval.kl_eval(f"{py} {shlex.quote(str(script))} {{out}} 0.12 0.80", "http://127.0.0.1:1")
    assert not bad.passed
    assert "mean_kl" in bad.line and "peak_kl" in bad.line

    bad_exit = kl_eval.kl_eval(f"{py} -c 'import sys; sys.exit(3)'", "http://127.0.0.1:1")
    assert not bad_exit.passed
    assert "exited 3" in bad_exit.line

    missing_tok = kl_eval.evaluate_kl_doc({"mean_kl": 0.0, "peak_kl": 0.0}, min_tokens=16)
    assert not missing_tok.passed
    assert "tokens_compared" in missing_tok.line

    bool_tok = kl_eval.evaluate_kl_doc({"mean_kl": 0.0, "peak_kl": 0.0, "tokens_compared": True}, min_tokens=1)
    assert not bool_tok.passed
    assert "tokens_compared" in bool_tok.line

    zero_min_ok = kl_eval.evaluate_kl_doc({"mean_kl": 0.0, "peak_kl": 0.0}, min_tokens=0)
    assert zero_min_ok.passed


def test_parity_gates_fail_closed_without_cache_or_prompt_evidence():
    from recipe_testkit.client import Reply
    from recipe_testkit.gates import parity

    class _FakeClient:
        def __init__(self, replies: list[Reply]):
            self._replies = list(replies)

        def post(self, *_args, **_kwargs) -> Reply:
            return self._replies.pop(0)

        def json(self, *_args, **_kwargs) -> dict:
            return {}

    r_same_no_cache = Reply(
        status=200, sha="a" * 12, tokens=10, text="same output", cached_tokens=None, prompt_tokens=200
    )
    res_cache = parity.cache_parity(_FakeClient([r_same_no_cache, r_same_no_cache, r_same_no_cache]), tokens=16)
    assert not res_cache.passed
    assert "cached_tokens" in res_cache.line

    r_short = Reply(status=200, sha="a" * 12, tokens=10, text="same output", cached_tokens=200, prompt_tokens=32)
    res_short = parity.long_context_probe(_FakeClient([r_short, r_short]), sizes=[256], tokens=16)
    assert not res_short.passed
    assert "prompt_tokens" in res_short.line

    r_no_cached = Reply(status=200, sha="a" * 12, tokens=10, text="same output", cached_tokens=None, prompt_tokens=240)
    res_no_cached = parity.long_context_probe(_FakeClient([r_no_cached] * 3), sizes=[256], tokens=16)
    assert not res_no_cached.passed
    assert "cached_tokens" in res_no_cached.line


def test_hashes_topology_layering():
    table = hashes.sample_table()
    alt = "0" * 64
    table["expected"]["tp2"] = {"fibonacci-raw": {"greedy": alt, "sampled": [alt, alt]}}
    resolved = hashes.expected(table, profile="default", tp=2, pp=1)
    assert resolved["fibonacci-raw"]["greedy"] == alt
    assert resolved["gpu-chat-no-think"]["greedy"] == table["expected"]["*"]["gpu-chat-no-think"]["greedy"]


def test_readiness_and_coding_acceptance_mock_cli(tmp_path: Path):
    r_out = tmp_path / "readiness.json"
    c_out = tmp_path / "coding.json"
    assert cli.main(["readiness", "--mock", "--out", str(r_out)]) == 0
    assert readiness.load(r_out)["verdict"] == "PASS"
    assert cli.main(["coding-acceptance", "--mock", "--out", str(c_out)]) == 0
    assert coding_acceptance.load(c_out)["verdict"] == "PASS"


def test_cold_prompt_busts_prefix_cache_without_hex_token_inflation():
    depth = 8192
    p1 = prefill_utilization_check._cold_prompt(depth, "a1b2c3d4e5f60708")
    p2 = prefill_utilization_check._cold_prompt(depth, "9988776655443322")

    # Different nonces must diverge from byte/token 0 and throughout the body.
    w1 = p1.split()
    w2 = p2.split()
    assert w1[0] != w2[0]
    assert p1[:16] != p2[:16]
    assert w1[10:40] != w2[10:40]

    # Nonce must appear only once (no per-word hex prefix inflation).
    assert p1.count("a1b2c3d4e5f60708") == 1
    assert p2.count("9988776655443322") == 1

    # Word count and character count must stay tightly bounded near ~0.85-1.1x depth.
    assert int(depth * 0.75) <= len(w1) <= int(depth * 1.05)
    assert len(p1) < depth * 8  # ~5-6 chars/word; old hex-prefixed bloat was >100 KB at 8192.


def test_prefill_utilization_mtp_summary_recognizes_in_model_mtp_counters():
    before_prom = "\n".join(
        [
            "rk:speculative_draft_accepted_total 0",
            "rk:speculative_draft_tokens_total 0",
            "rk:speculative_mtp_capacity_tokens_total 100",
            "rk:speculative_mtp_bonus_emitted_total 10",
            "rk:speculative_mtp_bonus_delivered_total 10",
            "rk:speculative_mtp_steps_total 10",
        ]
    )
    after_prom = "\n".join(
        [
            "rk:speculative_draft_accepted_total 0",
            "rk:speculative_draft_tokens_total 0",
            "rk:speculative_mtp_capacity_tokens_total 460",
            "rk:speculative_mtp_bonus_emitted_total 46",
            "rk:speculative_mtp_bonus_delivered_total 44",
            "rk:speculative_mtp_steps_total 34",
        ]
    )
    before = prefill_utilization_check.parse_mtp_metrics(before_prom)
    after = prefill_utilization_check.parse_mtp_metrics(after_prom)
    summary = prefill_utilization_check._mtp_summary(before, after, resp_acc=0, resp_draft=0)
    assert summary["acceptance_rate"] == 0.1
    assert summary["accepted"] == 36.0
    assert summary["drafted"] == 360.0
    assert summary["mtp_steps"] == 24.0
    assert summary["bonus_per_step"] == 1.5

    # Zero accepted bonus tokens with non-zero MTP capacity reports 0.0 (not None).
    zero_after = prefill_utilization_check.parse_mtp_metrics(
        "rk:speculative_mtp_capacity_tokens_total 460\n"
        "rk:speculative_mtp_bonus_emitted_total 10\n"
        "rk:speculative_mtp_steps_total 34\n"
    )
    zero_summary = prefill_utilization_check._mtp_summary(before, zero_after, resp_acc=0, resp_draft=0)
    assert zero_summary["acceptance_rate"] == 0.0
    assert zero_summary["bonus_per_step"] == 0.0

    # Delivered counter fallback works when bonus_emitted is absent.
    deliv_summary = prefill_utilization_check._mtp_summary(
        {
            "rk:speculative_mtp_capacity_tokens_total": 0.0,
            "rk:speculative_mtp_bonus_delivered_total": 0.0,
            "rk:speculative_mtp_steps_total": 0.0,
        },
        {
            "rk:speculative_mtp_capacity_tokens_total": 200.0,
            "rk:speculative_mtp_bonus_delivered_total": 50.0,
            "rk:speculative_mtp_steps_total": 25.0,
        },
        resp_acc=0,
        resp_draft=0,
    )
    assert deliv_summary["acceptance_rate"] == 0.25
    assert deliv_summary["bonus_per_step"] == 2.0

    # External drafter counters continue to take precedence when active.
    ext = prefill_utilization_check._mtp_summary(
        {"rk:speculative_draft_accepted_total": 5.0, "rk:speculative_draft_tokens_total": 10.0},
        {"rk:speculative_draft_accepted_total": 15.0, "rk:speculative_draft_tokens_total": 30.0},
        resp_acc=0,
        resp_draft=0,
    )
    assert ext["acceptance_rate"] == 0.5
    assert ext["accepted"] == 10.0
    assert ext["drafted"] == 20.0
    assert ext["bonus_per_step"] is None


def _sample_gate_head() -> dict:
    return {
        "kit": "subframe-0.1.0",
        "dev": True,
        "recipe": "mock-model",
        "target": "default",
        "machine": {"gpu_sku": "mock-gpu", "gpu_count": 1, "card_topology": "mock", "tp": 1, "pp": 1},
    }


def test_skipped_gate_result_is_not_passed():
    res = skipped("hashes", "needs --hashes")
    assert res.skipped is True
    assert res.passed is False
    assert str(res).startswith("SKIP hashes: needs --hashes")


def test_gate_fails_closed_when_zero_gates_run_or_only_gate_skipped(tmp_path: Path, capsys):
    rec = tmp_path / "skipped-only.json"
    code = cli.main(
        [
            "gate",
            "--url",
            "http://127.0.0.1:1",
            "--only",
            "hashes",
            "--receipt",
            str(rec),
            "--head",
            json.dumps(_sample_gate_head()),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "0 gates executed" in captured.err
    assert "requested gate(s) skipped: hashes (needs --hashes)" in captured.err

    doc = receipt.verify(rec)
    assert doc["passed"] is False
    rendered = results.render([("skipped-only.json", doc)])
    assert "| FAIL (dev) | 0/0 ran (1 skipped) |" in rendered
    assert "PASS" not in rendered


def test_gate_fails_closed_on_empty_selection(capsys):
    code = cli.main(["gate", "--mock", "--only", "hashes", "--skip", "hashes"])
    captured = capsys.readouterr()
    assert code == 2
    assert "no gates selected" in captured.err


def test_gate_fails_when_requested_only_gate_skipped_alongside_passing_gate(tmp_path: Path, capsys):
    rec = tmp_path / "partial-only.json"
    args = cli.parser().parse_args(["mock"])
    with cli.stand_in(cli.inputs(args, samples=True)) as server:
        code = cli.main(
            [
                "gate",
                "--url",
                server.url,
                "--only",
                "hashes,canary",
                "--receipt",
                str(rec),
                "--head",
                json.dumps(_sample_gate_head()),
            ]
        )
    captured = capsys.readouterr()
    assert code == 1
    assert "requested gate(s) skipped: hashes (needs --hashes)" in captured.err
    rendered = results.render([("partial-only.json", receipt.verify(rec))])
    assert "| FAIL (dev) | 1/1 passed (skipped required: hashes) |" in rendered


def test_gate_optional_skips_report_partial_coverage(tmp_path: Path, capsys):
    rec = tmp_path / "optional-skip.json"
    args = cli.parser().parse_args(["mock"])
    with cli.stand_in(cli.inputs(args, samples=True)) as server:
        code = cli.main(
            [
                "gate",
                "--url",
                server.url,
                "--skip",
                "cache_parity,readiness,image_prefix_cache,cold_warm,coding_acceptance",
                "--receipt",
                str(rec),
                "--head",
                json.dumps(_sample_gate_head()),
            ]
        )
    captured = capsys.readouterr()
    assert code == 0
    assert "(partial coverage)" in captured.out
    rendered = results.render([("optional-skip.json", receipt.verify(rec))])
    assert "| PASS (partial) (dev) | 1/1 passed (7 skipped) |" in rendered


def test_results_renderer_never_passes_empty_or_legacy_skipped_gate_receipt():
    base = {**_sample_gate_head(), "kind": "gate", "dev": False}
    legacy_skipped = {
        **base,
        "results": [{"gate": "hashes", "passed": True, "skipped": True, "line": "needs --hashes"}],
    }
    empty_rows = {**base, "results": []}
    rendered_legacy = results.render([("legacy.json", legacy_skipped)])
    rendered_empty = results.render([("empty.json", empty_rows)])
    assert "| FAIL | 0/0 ran (1 skipped) |" in rendered_legacy
    assert "PASS" not in rendered_legacy
    assert "| FAIL | 0/0 ran (no gates executed) |" in rendered_empty
    assert "PASS" not in rendered_empty


def test_gate_clean_hashes_table_passes_and_shifted_seed_fails(tmp_path: Path):
    table_path = tmp_path / "hashes.json"
    table = hashes.sample_table()
    table_path.write_text(json.dumps(table))
    args = cli.parser().parse_args(["mock"])
    with cli.stand_in(cli.inputs(args, samples=True)) as server:
        assert cli.main(["gate", "--url", server.url, "--hashes", str(table_path), "--only", "hashes"]) == 0
    with cli.stand_in(cli.inputs(args, samples=True), fault="hashes") as bad_server:
        assert cli.main(["gate", "--url", bad_server.url, "--hashes", str(table_path), "--only", "hashes"]) == 1


def test_thinking_room_and_cold_warm_budget_flags_propagate():
    from recipe_testkit import cold_warm_check
    from recipe_testkit.gates import quality

    body = quality.greedy([{"role": "user", "content": "hi"}], 32, thinking_room=1024)
    assert body["max_tokens"] == 1056
    assert body["chat_template_kwargs"] == {"enable_thinking": False}

    args = cli.parser().parse_args(["gate", "--mock", "--thinking-room", "1024", "--cold-warm-max-tokens", "96"])
    given = cli.inputs(args, samples=True)
    assert given.thinking_room == 1024
    assert given.cold_warm_max_tokens == 96

    cw_args = cli.parser().parse_args(
        ["cold-warm", "--mock", "--max-tokens", "48", "--thinking-room", "256", "--enable-thinking"]
    )
    assert cw_args.max_tokens == 48
    assert cw_args.thinking_room == 256
    assert cw_args.enable_thinking is True

    cfg = cold_warm_check.ColdWarmConfig(max_tokens=48, thinking_room=256, enable_thinking=True, mock=True)
    assert cfg.max_tokens == 48
    assert cfg.thinking_room == 256
    assert cfg.enable_thinking is True
