"""Tests for BetterBench default benchmark/compare, OpenCode concurrency, image+KV cache gate, and cold-warm."""

from __future__ import annotations

import json
from pathlib import Path

from recipe_testkit import (
    betterbench,
    cli,
    cold_warm_check,
    opencode_concurrency,
    prefix_cache_check,
    receipt,
    results,
)
from recipe_testkit.mock.server import Mock


def test_bench_defaults_to_betterbench_and_rejects_unapproved_custom_benchmarks(tmp_path: Path, capsys):
    rec = tmp_path / "bb.json"
    code = cli.main(["bench", "--mock", "--mock-tps", "210", "--target", "cand", "--receipt", str(rec)])
    assert code == 0
    doc = receipt.verify(rec)
    assert doc["kind"] == "betterbench"
    assert doc["target"] == "cand"
    assert doc["summary"]["single_stream"]["decode_tps"] > 200.0

    # Non-BetterBench benchmarks must be rejected unless explicitly approved.
    bad = cli.main(["bench", "--benchmark", "adhoc-speed", "--mock"])
    assert bad == 2
    err = capsys.readouterr().err
    assert "BetterBench is the required default unbiased benchmark" in err

    # Approved custom benchmark points explicitly to its dedicated harness.
    approved = cli.main(["bench", "--benchmark", "abba", "--allow-custom-benchmark", "--mock"])
    assert approved == 2
    err2 = capsys.readouterr().err
    assert "recipe_testkit abba" in err2


def test_betterbench_compare_files_receipts_and_mock_verdicts(tmp_path: Path):
    base_raw = tmp_path / "base.json"
    cand_raw = tmp_path / "cand.json"
    base_raw.write_text(json.dumps(betterbench.mock_results("demo", tps=180.0)))
    cand_raw.write_text(json.dumps(betterbench.mock_results("demo", tps=220.0)))

    cmp_rec = tmp_path / "compare.json"
    cmp_out = tmp_path / "compare-report.json"
    code = cli.main(
        [
            "bench",
            "--compare",
            str(base_raw),
            str(cand_raw),
            "--base-name",
            "v1",
            "--cand-name",
            "v2",
            "--out",
            str(cmp_out),
            "--receipt",
            str(cmp_rec),
        ]
    )
    assert code == 0
    report = json.loads(cmp_out.read_text())
    assert report["verdict"] == "better"
    assert report["single_stream"]["decode_delta"] > 0.2
    verified = receipt.verify(cmp_rec)
    assert verified["kind"] == "betterbench-compare"
    assert verified["verdict"] == "better"
    rendered = results.render([("compare.json", verified)])
    assert "### BetterBench comparisons" in rendered

    # Compare-mock works end-to-end and flags regressions cleanly.
    worse_out = tmp_path / "worse.json"
    code_worse = cli.main(
        [
            "betterbench",
            "--compare-mock",
            "--mock-base-tps",
            "250",
            "--mock-cand-tps",
            "200",
            "--out",
            str(worse_out),
        ]
    )
    assert code_worse == 0
    assert json.loads(worse_out.read_text())["verdict"] == "worse"

    # Comparing two verified betterbench receipts works identically to raw schema-2 JSON.
    r1, r2 = tmp_path / "r1.json", tmp_path / "r2.json"
    assert cli.main(["bench", "--mock", "--mock-tps", "190", "--receipt", str(r1)]) == 0
    assert cli.main(["bench", "--mock", "--mock-tps", "191", "--receipt", str(r2)]) == 0
    flat_out = tmp_path / "flat.json"
    assert cli.main(["bench", "--compare", str(r1), str(r2), "--out", str(flat_out)]) == 0
    assert json.loads(flat_out.read_text())["verdict"] == "no difference"


def test_image_prefix_cache_vision_and_text_only_and_faults():
    # 1. Vision-capable server: image turn reuses text prefix, post-image retains cache, diff image invalidates.
    with Mock(
        name="vlm", delay=0.002, chunk_delay=0.0002, cache_words=4000, prefill_tps=4000.0, supports_vision=True
    ) as m:
        doc = prefix_cache_check.run_multimodal_prefix_cache_check(
            m.url, "vlm", prefix_cache_check.PrefixCacheConfig(mock=True)
        )
        assert doc["passed"], f"vision clean failed: {doc['failures']}"
        assert doc["mode"] == "vision"
        assert doc["turns"]["turn3_image"]["cached_tokens"] > 0
        assert doc["turns"]["turn6_post_image_text"]["cached_tokens"] > 0

    # 2. Vision-capable server with planted fault (image request wipes prefix cache): must FAIL.
    with Mock(
        name="vlm",
        fault="image_prefix_cache",
        delay=0.002,
        chunk_delay=0.0002,
        cache_words=4000,
        prefill_tps=4000.0,
        supports_vision=True,
    ) as bad_m:
        gate_res = prefix_cache_check.image_prefix_cache_gate(bad_m.url, "vlm", mock=True)
        assert not gate_res.passed

    # 3. Text-only server: image_url fails closed (400) with intact text cache -> PASS adaptive, FAIL require_vision.
    with Mock(
        name="txt", delay=0.002, chunk_delay=0.0002, cache_words=4000, prefill_tps=4000.0, supports_vision=False
    ) as tm:
        adaptive = prefix_cache_check.run_multimodal_prefix_cache_check(
            tm.url, "txt", prefix_cache_check.PrefixCacheConfig(mock=True, require_vision=False)
        )
        assert adaptive["passed"], f"text-only adaptive failed: {adaptive['failures']}"
        assert adaptive["mode"] == "text_only_fail_closed"
        assert adaptive["turns"]["turn3_image"]["status"] == 400
        assert adaptive["turns"]["turn6_post_image_text"]["cached_tokens"] > 0

        strict = prefix_cache_check.run_multimodal_prefix_cache_check(
            tm.url, "txt", prefix_cache_check.PrefixCacheConfig(mock=True, require_vision=True)
        )
        assert not strict["passed"]
        assert any("require_vision=True" in f for f in strict["failures"])

    # 4. Text-only server where rejected image_url corrupts/evicts existing text prefix cache -> must FAIL!
    with Mock(
        name="txt",
        fault="image_prefix_cache",
        delay=0.002,
        chunk_delay=0.0002,
        cache_words=4000,
        prefill_tps=4000.0,
        supports_vision=False,
    ) as bad_tm:
        evicted = prefix_cache_check.run_multimodal_prefix_cache_check(
            bad_tm.url, "txt", prefix_cache_check.PrefixCacheConfig(mock=True, require_vision=False)
        )
        assert not evicted["passed"]
        assert any("broke text prefix cache" in f for f in evicted["failures"])


def test_opencode_concurrency_mock_tetris_website_and_contamination_detection(tmp_path: Path, monkeypatch):
    out_json = tmp_path / "opencode-conc.json"
    keep_dir = tmp_path / "workspaces"
    code = cli.main(
        [
            "opencode-concurrency",
            "--mock",
            "--concurrency",
            "2",
            "--tasks",
            "tetris,website",
            "--keep-workspaces",
            str(keep_dir),
            "--out",
            str(out_json),
        ]
    )
    assert code == 0
    doc = json.loads(out_json.read_text())
    assert doc["verdict"] == "PASS"
    assert len(doc["sessions"]) == 2
    assert all(s["passed"] and s["tool_events"] >= 1 for s in doc["sessions"])
    assert doc["image_prefix_cache"]["passed"] is True
    assert (keep_dir / "tetris_1" / "index.html").is_file()
    assert (keep_dir / "website_2" / "index.html").is_file()

    # Cross-session contamination must be caught and failed.
    ws = tmp_path / "contaminated"
    ws.mkdir()
    (ws / "index.html").write_text(
        "<!doctype html><html><body><canvas></canvas><script>"
        "let score=0;document.addEventListener('keydown',()=>{});"
        "function loop(){requestAnimationFrame(loop);} // TETRIS-deadbeef-S1 WEBSITE-deadbeef-S2"
        "</script>" + (" " * 300) + "</body></html>"
    )
    ok, errs = opencode_concurrency._verify_tetris(ws, "TETRIS-deadbeef-S1", ["WEBSITE-deadbeef-S2"])
    assert not ok
    assert any("cross-session contamination" in e for e in errs)

    # Missing opencode binary skips cleanly unless --require-opencode is set.
    monkeypatch.setattr(opencode_concurrency.shutil, "which", lambda _name: None)
    with Mock(name="mock", delay=0.002, chunk_delay=0.0002, cache_words=4000, prefill_tps=4000.0) as m:
        skipped_doc = opencode_concurrency.run_opencode_concurrency(
            m.url,
            "mock",
            opencode_concurrency.OpenCodeConcurrencyConfig(
                with_image_cache_check=False,
                require_opencode=False,
            ),
        )
        assert skipped_doc["status"] == "skipped"
        assert skipped_doc["verdict"] == "PASS"

        required_doc = opencode_concurrency.run_opencode_concurrency(
            m.url,
            "mock",
            opencode_concurrency.OpenCodeConcurrencyConfig(
                with_image_cache_check=False,
                require_opencode=True,
            ),
        )
        assert required_doc["status"] == "failed"
        assert required_doc["verdict"] == "FAIL"


def test_cold_warm_mock_managed_boot_receipt_and_planted_fault(tmp_path: Path):
    out_json = tmp_path / "cold-warm.json"
    rec = tmp_path / "cold-warm-receipt.json"
    code = cli.main(["cold-warm", "--mock", "--out", str(out_json), "--receipt", str(rec)])
    assert code == 0
    doc = json.loads(out_json.read_text())
    assert doc["verdict"] == "PASS"
    assert isinstance(doc["boot_s"], float) and doc["boot_s"] > 0
    assert doc["cold"]["cached_tokens"] == 0
    assert doc["warm"]["cached_tokens"] > 0
    assert doc["warm"]["ttft_s"] < doc["cold"]["ttft_s"]
    assert doc["speedup"]["ttft_speedup_x"] > 1.0
    assert doc["warm"]["decode_tps"] > 0

    verified = receipt.verify(rec)
    assert verified["kind"] == "cold-warm"
    rendered = results.render([("cold-warm-receipt.json", verified)])
    assert "### Cold-start vs warm-start" in rendered

    # Planted fault must fail closed.
    bad_code = cli.main(["cold-warm", "--mock", "--fault", "cold_warm"])
    assert bad_code == 1
    with Mock(name="mock", fault="cold_warm", delay=0.002, chunk_delay=0.0002, prefill_tps=4000.0) as bad_m:
        gate_res = cold_warm_check.gate(bad_m.url, "mock", mock=True)
        assert not gate_res.passed
