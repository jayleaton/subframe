"""Tests for ABBA benchmark harness, verdict replay, and soak runner (clean + planted faults)."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest
from recipe_testkit import bench, cli, receipt, soak


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_bench_order_and_decide_verdicts():
    assert bench.order("a", "b", 2, "ctrl") == ["ctrl", "a", "b", "b", "a", "ctrl"]
    assert bench.order("a", "b", 1, None) == ["a", "b"]
    with pytest.raises(bench.BenchError):
        bench.order("a", "b", 3, None)

    def make(arm: str, code: float, chat: float, sha: str = "a" * 64, unequal: int = 0) -> bench.Sample:
        return bench.Sample(
            arm=arm,
            metrics={"decode.code.x1": code, "decode.chat.x1": chat},
            hashes={"decode.code.x1": sha, "decode.chat.x1": sha},
            unequal=unequal,
        )

    better = bench.decide(
        [make("ctrl", 100, 100), make("a", 100, 100), make("b", 115, 112), make("ctrl", 101, 100)],
        "a",
        "b",
        0.03,
        "ctrl",
    )
    assert better["verdict"] == "better"

    voided = bench.decide(
        [make("ctrl", 100, 100), make("a", 100, 100), make("b", 115, 112), make("ctrl", 110, 100)],
        "a",
        "b",
        0.03,
        "ctrl",
    )
    assert voided["verdict"] == "void"

    worse = bench.decide([make("a", 100, 100), make("b", 110, 90)], "a", "b", 0.03)
    assert worse["verdict"] == "worse"

    diff = bench.decide([make("a", 100, 100, "a" * 64), make("b", 120, 120, "b" * 64)], "a", "b", 0.03)
    assert diff["verdict"] == "tokens differ"


def test_abba_mock_cli_and_decide_replay(tmp_path: Path):
    port = _free_port()
    cells_dir = tmp_path / "cells"
    rec = tmp_path / "bench.json"
    code = cli.main(
        [
            "abba",
            "--mock",
            "--port",
            str(port),
            "--rounds",
            "1",
            "--tokens",
            "16",
            "--cells",
            "decode.code.x1,decode.chat.x1",
            "--mock-a-tps",
            "300",
            "--mock-b-tps",
            "1200",
            "--out",
            str(cells_dir),
            "--receipt",
            str(rec),
        ]
    )
    assert code == 0
    doc = receipt.verify(rec)
    assert doc["kind"] == "bench"
    assert doc["verdict"]["verdict"] == "better"
    assert (
        cli.main(
            [
                "decide",
                str(cells_dir),
                "arm-a",
                "arm-b",
                "--control",
                "control",
                "--cells",
                "decode.code.x1,decode.chat.x1",
            ]
        )
        == 0
    )


def test_soak_mock_clean_and_planted_faults(tmp_path: Path):
    base = ["soak", "--mock", "--minutes", "0.02", "--workers", "2", "--probe-min", "0.01", "--floor-gib", "10"]
    assert cli.main([*base, "--out", str(tmp_path / "clean")]) == 0
    for fault in ("error", "drift", "memory", "cache_parity"):
        code = cli.main([*base, "--fault", fault, "--out", str(tmp_path / fault)])
        assert code == 1, f"soak --fault {fault} unexpectedly passed"


def test_soak_from_soak_sh_replay(tmp_path: Path):
    (tmp_path / "probes.tsv").write_text(
        "0\trc=0,0\tfibonacci-raw=120.5:aaaaaaaaaaaa\tgpu-chat-no-think=115.0:bbbbbbbbbbbb\tsmi=0,1000,62,250\n"
        "60\trc=0,0\tfibonacci-raw=121.0:aaaaaaaaaaaa\tgpu-chat-no-think=114.8:bbbbbbbbbbbb\tsmi=0,1000,64,250\n"
    )
    (tmp_path / "soak.tsv").write_text("1\t30\trc=0\n2\t60\trc=0\n")
    rec = soak.from_soak_sh(tmp_path)
    verdict = soak.verdict(rec, soak.Floors(hard_c=85))
    assert verdict["verdict"] == "STABLE"
    assert verdict["hashes"]["decode.code.x1"] == ["aaaaaaaaaaaa"]


def test_soak_replay_fails_closed_on_missing_or_empty_dir(tmp_path: Path):
    assert cli.main(["soak", "--replay", str(tmp_path / "nonexistent")]) != 0
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["soak", "--replay", str(empty)]) != 0
    empty_verdict = soak.verdict({"probes": [], "requests": 0, "errors": 0}, soak.Floors())
    assert empty_verdict["verdict"] == "UNSTABLE"
    assert any("no probes" in w for w in empty_verdict["problems"])


def test_soak_stream_requires_done_and_handles_http_200_error():
    import http.server
    import json
    import random
    import threading
    import time

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            if body.get("stream"):
                payload = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                payload = json.dumps({"error": {"message": "engine poisoned"}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        runner = soak.Soak(f"http://127.0.0.1:{srv.server_address[1]}", "demo", soak.Options(cancel_p=0.0))
        runner.t0 = time.time()
        trunc = runner.one("code", random.Random(1))
        assert trunc["error"] is not None
        assert "missing [DONE]" in trunc["error"]

        err200 = runner.one("nonstream", random.Random(1))
        assert err200["error"] is not None
        assert "engine poisoned" in err200["error"]
    finally:
        srv.shutdown()
        srv.server_close()
