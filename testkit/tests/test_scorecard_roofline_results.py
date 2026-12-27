"""Tests for roofline-probe, roofline evaluation, scorecard, results renderer, seesa, and betterbench."""

from __future__ import annotations

import json
from pathlib import Path

from recipe_testkit import betterbench, cli, hardware, receipt, results, roofline, seesa


def test_roofline_probe_mock_rejects_write_and_evaluate_bench(tmp_path: Path, monkeypatch):
    from recipe_testkit import roofline_probe

    hw_file = tmp_path / "demo.toml"
    original = '[chip]\narch = 120\ngpu = "Demo GPU"\nranks = 1\n[comm]\ntransport = "none"\n'
    hw_file.write_text(original)
    mock_rec = tmp_path / "roofline-mock.json"
    assert cli.main(["roofline-probe", "--mock", "--receipt", str(mock_rec), "--write", str(hw_file)]) == 2
    assert hw_file.read_text() == original

    repo_hw = tmp_path / "repo" / "hardware"
    repo_hw.mkdir(parents=True)
    repo_hw_file = repo_hw / "demo.toml"
    repo_hw_file.write_text(original)
    outside_rec = tmp_path / "outside" / "roofline-demo.json"
    assert cli.main(["roofline-probe", "--receipt", str(outside_rec), "--write", str(repo_hw_file)]) == 2
    assert repo_hw_file.read_text() == original
    assert not outside_rec.exists()

    ceilings = {"dram_gbps": 1800.0, "bf16_tflops": 1000.0, "fp8_tflops": 1500.0, "fp4_tflops": 2000.0}
    monkeypatch.setattr(
        roofline_probe, "probe_gpu", lambda backend="auto", device=0: (dict(ceilings), {"backend": "cuda", "device": 0})
    )
    inside_rec = tmp_path / "repo" / "receipts" / "roofline-demo.json"
    assert cli.main(["roofline-probe", "--receipt", str(inside_rec), "--write", str(repo_hw_file)]) == 0
    assert hardware.load("demo", repo_hw).roofline["receipt"] == "receipts/roofline-demo.json"

    assert cli.main(["roofline-probe", "--mock", "--receipt", str(mock_rec)]) == 0
    doc = receipt.verify(mock_rec)
    assert doc["kind"] == "roofline"
    assert doc["mock"] is True

    measured_rec = tmp_path / "roofline-measured.json"
    receipt.write(
        measured_rec,
        "roofline",
        {
            "kit": "recipe-kit-0.1.0",
            "dev": False,
            "recipe": "hardware-profile",
            "machine": {"gpu_sku": "Demo GPU", "gpu_count": 1, "card_topology": "single", "tp": 1, "pp": 1},
        },
        {"mock": False, "ceilings": ceilings, "probe": {"backend": "cuda", "samples": 3}},
    )
    roofline_probe.write_hardware_roofline(hw_file, ceilings, measured_rec.name, receipt_path=measured_rec)

    hw = hardware.load("demo", tmp_path)
    model_roof = roofline.ModelRoofline(
        prefill_fp4_gflops_per_tok=100.0,
        decode_active_bytes_gb=18.0,
        families={
            "dense": roofline.FamilySpec("Dense projections", flops_per_tok_gflop=8.0, precision="fp4"),
            "attention": roofline.FamilySpec("Attention", bytes_per_tok_mb=2.0, bound="dram"),
        },
    )
    nsys = tmp_path / "nsys.json"
    nsys.write_text(json.dumps({"prompt_tokens": 8192, "families": {"dense": 65.5, "attention": 18.2}}))
    bench_body = {
        "arms": {"a": {"ranks": 1}, "b": {"ranks": 1}},
        "verdict": {
            "a": "a",
            "b": "b",
            "verdict": "better",
            "means": {
                "a": {"decode.code.x1": 50.0, "cold.8192": 10000.0},
                "b": {"decode.code.x1": 75.0, "cold.8192": 15000.0},
            },
        },
    }
    evaluated = roofline.evaluate_bench(bench_body, hw, model_roof, nsys_path=nsys)
    assert evaluated is not None
    assert evaluated["targets"]["b"]["decode_x1_pct_of_roof"] == 75.0
    assert evaluated["targets"]["b"]["prefill_pct_of_roof"] == 75.0
    assert len(evaluated["families"]) == 2


def test_scorecard_and_results_write_check_and_roofline_column(tmp_path: Path):
    receipts_dir = tmp_path / "receipts"
    receipts_dir.mkdir()
    head = {
        "kit": "recipe-kit-0.1.0",
        "dev": True,
        "recipe": "demo",
        "machine": {
            "gpu_sku": "mock-gpu",
            "gpu_count": 1,
            "power_cap_w": 300,
            "card_topology": "single",
            "tp": 1,
            "pp": 1,
        },
    }
    bench_path = receipts_dir / "bench.json"
    receipt.write(
        bench_path,
        "bench",
        head,
        {
            "arms": {"a": {"ranks": 1}, "b": {"ranks": 1}},
            "order": ["a", "b"],
            "cells": ["decode.code.x1", "cold.8192"],
            "samples": [],
            "verdict": {
                "a": "a",
                "b": "b",
                "verdict": "better",
                "means": {
                    "a": {"decode.code.x1": 50.0, "cold.8192": 10000.0},
                    "b": {"decode.code.x1": 75.0, "cold.8192": 15000.0},
                },
            },
            "roofline": {
                "targets": {
                    "a": {"prefill_pct_of_roof": 50.0, "decode_x1_pct_of_roof": 50.0},
                    "b": {"prefill_pct_of_roof": 75.0, "decode_x1_pct_of_roof": 75.0},
                }
            },
        },
    )
    card_path = receipts_dir / "scorecard.json"
    assert cli.main(["scorecard", "b", "--mock", "--bench", str(bench_path), "--receipt", str(card_path)]) == 0
    assert receipt.verify(card_path)["kind"] == "scorecard"

    readme = tmp_path / "README.md"
    readme.write_text(f"# Demo\n\n{results.START}\n{results.END}\n")
    assert cli.main(["results", str(receipts_dir), "--write", str(readme)]) == 0
    assert cli.main(["results", str(receipts_dir), "--check", str(readme)]) == 0
    assert "% of roof" in readme.read_text()

    bad_readme = tmp_path / "BAD.md"
    bad_readme.write_text("## Results\n\n| Target | tok/s |\n|---|---:|\n| a | 50 |\n")
    err = results.check_readme_roofline(bad_readme)
    assert err is not None and "% of roof" in err


def test_seesa_and_betterbench_summarizers(tmp_path: Path):
    csv_path = tmp_path / "seesa.csv"
    csv_path.write_text(
        "task,repeat,task_score,category,check,check_score\n"
        "t1,1,1.0,knowledge,no-fabrication,1.0\n"
        "gs2-agent-tool-plan,1,1.0,tool,ops-valid,1.0\n"
    )
    split = seesa.split(seesa.load(csv_path))
    assert split["strict_pass"] == 1.0
    assert split["hallucination_checks_pass"] == 1.0
    assert split["tool_tasks_strict"] == 1.0

    bb_path = tmp_path / "bb.json"
    bb_path.write_text(json.dumps(betterbench.mock_results("demo-model", tps=180.0)))
    summary = betterbench.summarize(betterbench.load(bb_path))
    assert summary["single_stream"]["ok"] == summary["single_stream"]["total"]
    assert len(summary["concurrency"]) == 4
    assert len(summary["prefill"]) == 4
    assert "single_stream" in betterbench.text(summary)
