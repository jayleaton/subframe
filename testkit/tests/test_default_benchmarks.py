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


def test_betterbench_compare_verdict_with_concurrency_prefill_and_ttft_gains():
    base = {
        "single_stream": {"decode_tps": 84.55, "ttft_p50_ms": 199.6, "ok": 160, "total": 160},
        "concurrency": [
            {"level": 2, "requests": 48, "ok": 48, "aggregate_tps": 123.5},
            {"level": 8, "requests": 48, "ok": 48, "aggregate_tps": 360.6},
        ],
        "prefill": [
            {"target_depth": 2000, "pp_tps_med": 2834.8},
            {"target_depth": 32000, "pp_tps_med": 2996.6},
        ],
    }
    # 1. Flat single-stream decode (+0.8%) with concurrency/prefill >= bar, TTFT -50.6%, 0 regressions -> better.
    cand_better = {
        "single_stream": {"decode_tps": 85.25, "ttft_p50_ms": 98.6, "ok": 160, "total": 160},
        "concurrency": [
            {"level": 2, "requests": 48, "ok": 48, "aggregate_tps": 127.6},
            {"level": 8, "requests": 48, "ok": 48, "aggregate_tps": 371.5},
        ],
        "prefill": [
            {"target_depth": 2000, "pp_tps_med": 3342.5},
            {"target_depth": 32000, "pp_tps_med": 3151.8},
        ],
    }
    rep = betterbench.compare(base, cand_better, bar=0.03)
    assert rep["verdict"] == "better"
    assert rep["regressions"] == []
    assert "concurrency.c2.aggregate_tps" in rep["gains"]
    assert "prefill.2000.pp_tps" in rep["gains"]
    assert "single_stream.ttft_p50_ms" in rep["gains"]

    # 2. Single-stream-only with flat decode (+0.5%) and large TTFT improvement (-40%) -> better.
    ss_base = {"single_stream": {"decode_tps": 100.0, "ttft_p50_ms": 200.0, "ok": 10, "total": 10}}
    ss_ttft_win = {"single_stream": {"decode_tps": 100.5, "ttft_p50_ms": 120.0, "ok": 10, "total": 10}}
    rep_ttft = betterbench.compare(ss_base, ss_ttft_win, bar=0.03)
    assert rep_ttft["verdict"] == "better"
    assert rep_ttft["gains"] == ["single_stream.ttft_p50_ms"]

    # 3. Flat throughput and small TTFT jitter (-4%, below large-TTFT bar) -> no difference.
    ss_noise = {"single_stream": {"decode_tps": 100.5, "ttft_p50_ms": 192.0, "ok": 10, "total": 10}}
    rep_noise = betterbench.compare(ss_base, ss_noise, bar=0.03)
    assert rep_noise["verdict"] == "no difference"
    assert rep_noise["gains"] == []

    # 4. Any regression <= -bar still returns worse even when other metrics gain.
    cand_reg = {
        "single_stream": {"decode_tps": 80.0, "ttft_p50_ms": 98.6, "ok": 160, "total": 160},
        "concurrency": cand_better["concurrency"],
        "prefill": cand_better["prefill"],
    }
    rep_worse = betterbench.compare(base, cand_reg, bar=0.03)
    assert rep_worse["verdict"] == "worse"
    assert "single_stream.decode_tps" in rep_worse["regressions"]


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

    # 5. Vision server that ignores image content and reuses KV across distinct images -> Turn 5 must FAIL!
    with Mock(
        name="vlm-bad-hash",
        delay=0.002,
        chunk_delay=0.0002,
        cache_words=4000,
        prefill_tps=4000.0,
        supports_vision=True,
        ignore_image_content=True,
    ) as ignore_m:
        stale = prefix_cache_check.run_multimodal_prefix_cache_check(
            ignore_m.url, "vlm-bad-hash", prefix_cache_check.PrefixCacheConfig(mock=True)
        )
        assert not stale["passed"]
        assert any("turn5 different-image reused stale image KV" in f for f in stale["failures"])


def test_multimodal_prefix_cache_fails_closed_without_cache_evidence(monkeypatch):
    def fake_vision_no_cached(_url, _model, _payload, _timeout, stream=True):
        return {
            "ok": True,
            "status": 200,
            "content": "ok",
            "prompt_tokens": 200,
            "cached_tokens": None,
            "ttft_s": 0.001,
            "wall_s": 0.002,
        }

    monkeypatch.setattr(prefix_cache_check, "_probe_vision_capability", lambda _url: True)
    monkeypatch.setattr(prefix_cache_check, "chat_request", fake_vision_no_cached)
    doc = prefix_cache_check.run_multimodal_prefix_cache_check(
        "http://127.0.0.1:9", "vlm", prefix_cache_check.PrefixCacheConfig(mock=True)
    )
    assert not doc["passed"]
    assert any("cached_tokens missing" in f for f in doc["failures"])

    calls = {"n": 0}

    def fake_text_only_no_cached(_url, _model, payload, _timeout, stream=True):
        calls["n"] += 1
        has_img = any(
            isinstance(m.get("content"), list)
            and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
            for m in payload.get("messages", ())
        )
        if has_img:
            return {"ok": False, "status": 400, "error": "image_url unsupported"}
        return {
            "ok": True,
            "status": 200,
            "content": "ok",
            "prompt_tokens": 200,
            "cached_tokens": None,
            "ttft_s": 0.001,
            "wall_s": 0.002,
        }

    monkeypatch.setattr(prefix_cache_check, "_probe_vision_capability", lambda _url: False)
    monkeypatch.setattr(prefix_cache_check, "chat_request", fake_text_only_no_cached)
    txt_doc = prefix_cache_check.run_multimodal_prefix_cache_check(
        "http://127.0.0.1:9", "txt", prefix_cache_check.PrefixCacheConfig(mock=True)
    )
    assert not txt_doc["passed"]
    assert txt_doc["mode"] == "text_only_fail_closed"
    assert any("turn6 cached_tokens missing" in f for f in txt_doc["failures"])


def test_filler_sizing_emits_nonce_once_without_token_inflation():
    nonce = "deadbeefcafebabe"
    filler = prefix_cache_check._build_filler(nonce, 6144, "mmctx")
    assert filler.count(nonce) == 1
    assert len(filler.split()) == int(6144 * 0.75)
    # Byte length stays well below typical 49152 byte-tokenizer context ceilings.
    assert len(filler.encode("utf-8")) < 22_000


def test_full_gate_mock_suite_passes_all_13_gates():
    assert cli.main(["gate", "--mock"]) == 0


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
    run1_dir = Path(doc["workspaces_dir"])
    assert run1_dir.parent == keep_dir
    assert (run1_dir / "tetris_1" / "index.html").is_file()
    assert (run1_dir / "website_2" / "index.html").is_file()

    # Repeated --keep-workspaces run must use a fresh subdir and never mix stale sibling artifacts.
    out_json2 = tmp_path / "opencode-conc-2.json"
    code2 = cli.main(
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
            str(out_json2),
        ]
    )
    assert code2 == 0
    doc2 = json.loads(out_json2.read_text())
    assert doc2["workspaces_dir"] != doc["workspaces_dir"]
    assert (Path(doc2["workspaces_dir"]) / "tetris_1" / "index.html").is_file()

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
