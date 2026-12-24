"""Tests for hardware/*.toml profile loading, validation, and measured roofline writing."""

from __future__ import annotations

from pathlib import Path

import pytest
from recipe_testkit import hardware, roofline_probe

REPO_ROOT = Path(__file__).resolve().parents[2]
HARDWARE_DIR = REPO_ROOT / "hardware"


def test_all_shipped_hardware_profiles_load_cleanly():
    files = sorted(HARDWARE_DIR.glob("*.toml"))
    assert len(files) >= 10
    for path in files:
        hw = hardware.load(path.stem, HARDWARE_DIR)
        assert hw.name == path.stem
        assert hw.ranks >= 1
        assert hw.transport in hardware.TRANSPORTS
        assert not hw.roofline, f"{path.name} must not ship unmeasured [roofline] numbers"


def test_comm_env_adds_multi_card_env_only_when_ranks_gt_one():
    hw = hardware.load("rtx6000", HARDWARE_DIR)
    single = hw.comm_env(ranks=1)
    multi = hw.comm_env(ranks=2)
    assert "NCCL_P2P_LEVEL" not in single
    assert multi.get("NCCL_P2P_LEVEL") == "SYS"


def test_rejects_unmeasured_roofline_source(tmp_path: Path):
    bad = tmp_path / "bad.toml"
    bad.write_text(
        '[chip]\narch = 120\ngpu = "Demo GPU"\nranks = 1\n'
        '[comm]\ntransport = "none"\n'
        '[roofline]\nsource = "datasheet"\nreceipt = "none"\nbf16_tflops = 500.0\n'
    )
    with pytest.raises(hardware.HardwareError, match="measured"):
        hardware.load("bad", tmp_path)


def test_rejects_misordered_thermal_ladder(tmp_path: Path):
    bad = tmp_path / "hot.toml"
    bad.write_text(
        '[chip]\narch = 120\ngpu = "Demo GPU"\nranks = 1\n'
        '[comm]\ntransport = "none"\n'
        "[thermal]\nresume_c = 85\npause_c = 80\nhard_c = 90\n"
    )
    with pytest.raises(hardware.HardwareError, match="rise in order"):
        hardware.load("hot", tmp_path)


def test_write_hardware_roofline_updates_and_validates(tmp_path: Path):
    hw_file = tmp_path / "demo.toml"
    hw_file.write_text('[chip]\narch = 120\ngpu = "Demo GPU"\nranks = 1\n[comm]\ntransport = "none"\n')
    ceilings, _ = roofline_probe.probe_mock()
    roofline_probe.write_hardware_roofline(hw_file, ceilings, "receipts/roofline-demo.json")
    loaded = hardware.load("demo", tmp_path)
    assert loaded.roofline["source"] == "measured"
    assert loaded.roofline["receipt"] == "receipts/roofline-demo.json"
    assert loaded.roofline["dram_gbps"] == ceilings["dram_gbps"]
    assert loaded.roofline["fp4_tflops"] == ceilings["fp4_tflops"]
