"""Tests for all 11 verification gates, selftest, readiness, coding-acceptance, and KL eval hook."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

from recipe_testkit import cli, coding_acceptance, readiness, receipt
from recipe_testkit.gates import hashes, kl_eval


def test_selftest_all_eleven_gates_pass_clean_and_fail_planted():
    args = cli.parser().parse_args(["selftest"])
    clean, planted = cli.selftest(cli.inputs(args, samples=True))
    assert len(clean) == len(cli.ORDER) == 11
    for res in clean:
        assert not res.skipped, f"{res.gate} was skipped"
        assert res.passed, f"{res.gate} failed clean: {res.line}"
        assert not planted[res.gate].passed, f"{res.gate} stayed green under planted fault"


def test_gate_mock_writes_verified_receipt(tmp_path: Path):
    out = tmp_path / "gate.json"
    head = json.dumps(
        {
            "kit": "recipe-kit-0.1.0",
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
