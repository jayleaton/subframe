"""Tests for receipt schema/hygiene validation and publish-check privacy/secret/trailer scrubbing."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from recipe_testkit import cli, receipt, scrub


def _valid_head() -> dict:
    return {
        "kit": "recipe-kit-0.1.0",
        "dev": True,
        "recipe": "demo-model",
        "machine": {"gpu_sku": "mock-gpu", "gpu_count": 1, "card_topology": "mock", "tp": 1, "pp": 1},
    }


def _init_repo(root: Path) -> dict[str, str]:
    subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True, capture_output=True)
    return {
        "GIT_AUTHOR_NAME": "Jay Leaton",
        "GIT_AUTHOR_EMAIL": "58495321+jayleaton@users.noreply.github.com",
        "GIT_COMMITTER_NAME": "Jay Leaton",
        "GIT_COMMITTER_EMAIL": "58495321+jayleaton@users.noreply.github.com",
    }


def test_receipt_write_verify_and_redact(tmp_path: Path):
    out = tmp_path / "gate.json"
    receipt.write(out, "gate", _valid_head(), {"mock": True, "results": [{"gate": "canary", "passed": True}]})
    doc = receipt.verify(out)
    assert doc["kind"] == "gate"
    assert cli.main(["receipt", str(out)]) == 0

    fake_ip = ".".join(("10", "0", "0", "42"))
    fake_path = "/" + "home/" + "alice/workspace"
    assert "<redacted>" in receipt.redact(f"host {fake_ip} at {fake_path}")
    assert receipt.scrubbed({"a": fake_ip, "b": "clean"}) == {"a": "<redacted>", "b": "clean"}


def test_receipt_rejects_private_identifiers(tmp_path: Path):
    fake_ip = ".".join(("192", "168", "1", "9"))
    with pytest.raises(receipt.ReceiptError, match="IP address"):
        receipt.write(tmp_path / "bad.json", "gate", _valid_head(), {"results": [{"note": fake_ip}]})


def test_scrub_catches_paths_ips_secrets_and_ai_trailers(tmp_path: Path):
    _init_repo(tmp_path)
    good = tmp_path / "clean.txt"
    good.write_text("Generic benchmark note: 127.0.0.1 loopback only.\n")
    assert scrub.check(tmp_path).findings == {}

    bad_ip = ".".join(("192", "168", "44", "12"))
    bad_path = "/" + "Users/" + "bob/src"
    bad_trailer = "Co-" + "Authored-By: Example Bot"
    bad_token = "ghp_" + "A" * 36
    (tmp_path / "leak.txt").write_text(f"{bad_ip}\n{bad_path}\n{bad_trailer}\n{bad_token}\n")
    report = scrub.check(tmp_path)
    rendered = report.render()
    assert "private IPv4 192.168/16" in rendered
    assert "home directories" in rendered
    assert "AI attribution trailers" in rendered
    assert "tokens" in rendered
    assert cli.main(["publish-check", str(tmp_path)]) == 1


def test_scrub_history_catches_trailer_in_commit_message(tmp_path: Path):
    env = _init_repo(tmp_path)
    (tmp_path / "README.md").write_text("# Demo\n")
    subprocess.run(["git", "add", "README.md"], cwd=tmp_path, check=True, capture_output=True)
    bad_msg = "Initial commit\n\n" + "Co-" + "Authored-By: Bot <bot@example.com>"
    subprocess.run(
        ["git", "commit", "--no-verify", "-m", bad_msg],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        env=env,
    )
    report = scrub.check(tmp_path, history=True)
    assert "AI attribution trailers" in report.render()
    assert cli.main(["publish-check", str(tmp_path), "--history"]) == 1


def test_scrub_tightened_rules_and_negative_controls(tmp_path: Path):
    _init_repo(tmp_path)
    safe = tmp_path / "safe.txt"
    safe.write_text(
        "Loopback 127.0.0.1, /home/user/demo, threading.local(), .check-public.local\n"
        '{"bos_token": "<|begin_of_sentence|>", "eos_token": "<|end_of_sentence|>"}\n'
        "self.auth_token = token.filter(|t| !t.is_empty());\n"
        "self.auth_token = config.auth_token.filter(|t| !t.is_empty());\n"
        "Public contact: 1234+dev@users.noreply.github.com and demo@example.com\n"
    )
    assert scrub.check(tmp_path).findings == {}

    leak = tmp_path / "tightened.txt"
    leak.write_text(
        "\n".join(
            [
                "/" + "home/" + "alice",
                "/" + "Users/" + "bob",
                "devbox." + "local",
                "nas." + "lan",
                "svc." + "internal",
                "fd12:" + "3456::1",
                "fe80:" + ":1",
                "pass" + "word=" + "SuperSecretValue1234",
                "api_" + "key: " + "MyPrivateKeyValue99",
                "alice@" + "corp-private.io",
                "Signed-" + "off-by: " + "Cla" + "ude <bot@example.com>",
            ]
        )
        + "\n"
    )
    utf16_path = tmp_path / "utf16.txt"
    utf16_path.write_bytes(("host " + "192." + "168.9.9\n").encode("utf-16"))
    bad_name = tmp_path / ("mybox." + "local.txt")
    bad_name.write_text("benign content\n")

    report = scrub.check(tmp_path)
    rendered = report.render()
    for expected in (
        "home directories",
        "machine host names",
        "Tailscale or private IPv6",
        "credential assignments",
        "e-mail addresses",
        "AI attribution trailers",
        "private IPv4 192.168/16",
    ):
        assert expected in rendered, f"missing {expected!r} in:\n{rendered}"
    assert "path " + bad_name.name in rendered

    for dotted_host in (
        "sub.devbox." + "local",
        "host.corp." + "internal",
        "rack1.lab." + "lan",
    ):
        probe_dir = tmp_path / f"probe_{dotted_host.split('.')[0]}"
        probe_dir.mkdir()
        _init_repo(probe_dir)
        (probe_dir / "host.txt").write_text(f"endpoint = {dotted_host}\n")
        host_report = scrub.check(probe_dir)
        assert "machine host names" in host_report.render(), f"missed {dotted_host}"
