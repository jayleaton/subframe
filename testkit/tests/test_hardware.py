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


def _write_measured_roofline_receipt(path: Path, ceilings: dict[str, float], *, mock: bool = False) -> Path:
    from recipe_testkit import receipt

    head = {
        "kit": "recipe-kit-0.1.0",
        "dev": False,
        "recipe": "hardware-profile",
        "machine": {"gpu_sku": "Demo GPU", "gpu_count": 1, "card_topology": "single", "tp": 1, "pp": 1},
    }
    receipt.write(
        path,
        "roofline",
        head,
        {
            "mock": mock,
            "ceilings": ceilings,
            "probe": {"backend": "mock" if mock else "cuda", "samples": 3},
        },
    )
    return path


def test_write_hardware_roofline_updates_and_validates(tmp_path: Path):
    hw_file = tmp_path / "demo.toml"
    hw_file.write_text('[chip]\narch = 120\ngpu = "Demo GPU"\nranks = 1\n[comm]\ntransport = "none"\n')
    ceilings = {"dram_gbps": 1450.0, "bf16_tflops": 720.0, "fp8_tflops": 1440.0, "fp4_tflops": 2880.0}
    rec = _write_measured_roofline_receipt(tmp_path / "receipts" / "roofline-demo.json", ceilings, mock=False)
    roofline_probe.write_hardware_roofline(hw_file, ceilings, "receipts/roofline-demo.json", receipt_path=rec)
    loaded = hardware.load("demo", tmp_path)
    assert loaded.roofline["source"] == "measured"
    assert loaded.roofline["receipt"] == "receipts/roofline-demo.json"
    assert loaded.roofline["dram_gbps"] == ceilings["dram_gbps"]
    assert loaded.roofline["fp4_tflops"] == ceilings["fp4_tflops"]


def test_roofline_receipt_validation_rejects_missing_mock_and_mismatch(tmp_path: Path):
    hw_file = tmp_path / "demo.toml"
    hw_file.write_text('[chip]\narch = 120\ngpu = "Demo GPU"\nranks = 1\n[comm]\ntransport = "none"\n')
    ceilings = {"dram_gbps": 1450.0, "bf16_tflops": 720.0, "fp8_tflops": 1440.0, "fp4_tflops": 2880.0}

    mock_rec = _write_measured_roofline_receipt(tmp_path / "mock-roof.json", ceilings, mock=True)
    with pytest.raises(ValueError, match="mock"):
        roofline_probe.write_hardware_roofline(hw_file, ceilings, "mock-roof.json", receipt_path=mock_rec)
    with pytest.raises(ValueError, match="measured"):
        roofline_probe.write_hardware_roofline(hw_file, ceilings, "mock-roof.json", source="synthetic")

    hw_missing = tmp_path / "missing.toml"
    hw_missing.write_text(
        '[chip]\narch = 120\ngpu = "Demo GPU"\nranks = 1\n[comm]\ntransport = "none"\n'
        '[roofline]\nsource = "measured"\nreceipt = "receipts/missing.json"\ndram_gbps = 1450.0\n'
    )
    with pytest.raises(hardware.HardwareError, match="not found"):
        hardware.load("missing", tmp_path)

    hw_mock = tmp_path / "from_mock.toml"
    hw_mock.write_text(
        '[chip]\narch = 120\ngpu = "Demo GPU"\nranks = 1\n[comm]\ntransport = "none"\n'
        '[roofline]\nsource = "measured"\nreceipt = "mock-roof.json"\ndram_gbps = 1450.0\n'
    )
    with pytest.raises(hardware.HardwareError, match="mock"):
        hardware.load("from_mock", tmp_path)

    real_rec = _write_measured_roofline_receipt(tmp_path / "real-roof.json", ceilings, mock=False)
    hw_drift = tmp_path / "drift.toml"
    hw_drift.write_text(
        '[chip]\narch = 120\ngpu = "Demo GPU"\nranks = 1\n[comm]\ntransport = "none"\n'
        f'[roofline]\nsource = "measured"\nreceipt = "{real_rec.name}"\ndram_gbps = 9999.0\n'
    )
    with pytest.raises(hardware.HardwareError, match="does not match receipt"):
        hardware.load("drift", tmp_path)


def test_write_hardware_roofline_leaves_profile_unchanged_on_validation_failure(tmp_path: Path):
    repo_hw = tmp_path / "repo" / "hardware"
    repo_hw.mkdir(parents=True)
    hw_file = repo_hw / "demo.toml"
    original = '[chip]\narch = 120\ngpu = "Demo GPU"\nranks = 1\n[comm]\ntransport = "none"\n'
    hw_file.write_text(original)
    ceilings = {"dram_gbps": 1450.0, "bf16_tflops": 720.0, "fp8_tflops": 1440.0, "fp4_tflops": 2880.0}

    outside_rec = _write_measured_roofline_receipt(tmp_path / "outside" / "roofline-demo.json", ceilings, mock=False)
    with pytest.raises(hardware.HardwareError, match="receipt not found"):
        roofline_probe.write_hardware_roofline(hw_file, ceilings, outside_rec.name, receipt_path=outside_rec)
    assert hw_file.read_text() == original

    inside_rec = _write_measured_roofline_receipt(
        tmp_path / "repo" / "receipts" / "roofline-demo.json", ceilings, mock=False
    )
    drifted = {**ceilings, "dram_gbps": 9999.0}
    with pytest.raises(hardware.HardwareError, match="does not match receipt"):
        roofline_probe.write_hardware_roofline(hw_file, drifted, "receipts/roofline-demo.json", receipt_path=inside_rec)
    assert hw_file.read_text() == original

    bad_hw = repo_hw / "broken.toml"
    bad_original = (
        '[chip]\narch = 120\ngpu = "Demo GPU"\nranks = 1\n[comm]\ntransport = "none"\n'
        "[thermal]\nresume_c = 85\npause_c = 80\nhard_c = 90\n"
    )
    bad_hw.write_text(bad_original)
    with pytest.raises(hardware.HardwareError, match="rise in order"):
        roofline_probe.write_hardware_roofline(bad_hw, ceilings, "receipts/roofline-demo.json", receipt_path=inside_rec)
    assert bad_hw.read_text() == bad_original
