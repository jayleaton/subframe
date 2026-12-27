"""Read and validate hardware/NAME.toml profiles."""

from __future__ import annotations

import json
import platform
import re
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HARDWARE_DIR = Path(__file__).resolve().parents[3] / "hardware"
NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
VAR = re.compile(r"[A-Z][A-Z0-9_]*")
GFX_NAME = re.compile(r"\b(gfx[0-9a-f]{3,4})\b")
NODE_TOKENS = ("rdma-netdev", "roce-v2-gid", "rdma-devices")

KEYS = {
    "": {"chip", "comm", "memory", "nvme", "roofline", "thermal", "power", "bench"},
    "chip": {"arch", "gpu", "ranks", "max_ranks", "sku", "memory_gib", "unified"},
    "comm": {"transport", "env", "multi_card_env", "numa"},
    "memory": {"floor_gib", "gate_gib", "drop_caches"},
    "nvme": {"path", "capacity_gib", "min_free_gib", "daily_gib", "ram_cache_gib", "read_gbps"},
    "roofline": {"fp4_tflops", "fp8_tflops", "bf16_tflops", "dram_gbps", "l2_gbps", "source", "receipt"},
    "thermal": {"pause_c", "resume_c", "hard_c", "hard_hold_s"},
    "power": {"limit_w", "clock_max_mhz"},
    "bench": {"note"},
}
ROOFLINE_METRICS = ("fp4_tflops", "fp8_tflops", "bf16_tflops", "dram_gbps", "l2_gbps")
TRANSPORTS = {"pcie-p2p", "nvlink", "roce", "none"}
NUMA_MODES = {"same-node", "any"}


class HardwareError(ValueError):
    pass


@dataclass(frozen=True)
class Hardware:
    """Hardware-only facts loaded from hardware/NAME.toml."""

    name: str
    arch: int | str
    gpu: str
    ranks: int
    transport: str
    env: dict[str, str]
    unified: bool = False
    floor_gib: float | None = None
    drop_caches: bool = False
    thermal: dict[str, float] = field(default_factory=dict)
    power: dict[str, float] = field(default_factory=dict)
    multi_card_env: dict[str, str] = field(default_factory=dict)
    max_ranks: int | None = None
    sku: str | None = None
    memory_gib: float | None = None
    numa: str | None = None
    nvme: dict[str, object] = field(default_factory=dict)
    roofline: dict[str, object] = field(default_factory=dict)

    def comm_env(self, ranks: int = 1) -> dict[str, str]:
        """Transport env for a launch of RANKS ranks: always env, plus multi_card_env when ranks > 1."""
        return {**self.env, **(self.multi_card_env if ranks > 1 else {})}


def load(name: str, directory: Path = HARDWARE_DIR) -> Hardware:
    path = directory / f"{name}.toml"
    if not NAME.fullmatch(name) or not path.is_file():
        raise HardwareError(f"no hardware profile {name} ({path})")
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as err:
        raise HardwareError(f"{path}: {err}") from None
    for table, allowed in KEYS.items():
        section = data if not table else data.get(table, {})
        unknown = sorted(set(section) - allowed) if isinstance(section, dict) else []
        if not isinstance(section, dict) or unknown:
            raise HardwareError(f"{path} [{table or 'top'}]: unknown key {', '.join(unknown)}")
    chip, comm = data.get("chip", {}), data.get("comm", {})
    arch, gpu, ranks = chip.get("arch"), chip.get("gpu"), chip.get("ranks")
    if not isinstance(arch, (int, str)) or not isinstance(gpu, str) or type(ranks) is not int or ranks < 1:
        raise HardwareError(f"{path} [chip]: arch, gpu and ranks (positive int) are required")
    max_ranks = chip.get("max_ranks")
    if max_ranks is not None and (type(max_ranks) is not int or max_ranks < ranks):
        raise HardwareError(f"{path} [chip]: max_ranks must be an integer >= ranks")
    sku = chip.get("sku")
    if sku is not None and (not isinstance(sku, str) or not sku):
        raise HardwareError(f"{path} [chip]: sku must be a non-empty string")
    mem_gib = chip.get("memory_gib")
    if mem_gib is not None and (not isinstance(mem_gib, (int, float)) or isinstance(mem_gib, bool) or mem_gib <= 0):
        raise HardwareError(f"{path} [chip]: memory_gib must be a positive number")
    transport, env = comm.get("transport"), comm.get("env", {})
    multi_env = comm.get("multi_card_env", {})
    numa = comm.get("numa")
    if transport not in TRANSPORTS:
        raise HardwareError(f"{path} [comm]: transport must be one of {', '.join(sorted(TRANSPORTS))}")
    if numa is not None and numa not in NUMA_MODES:
        raise HardwareError(f"{path} [comm]: numa must be one of {', '.join(sorted(NUMA_MODES))}")
    for label, mapping in (("env", env), ("multi_card_env", multi_env)):
        if not isinstance(mapping, dict) or not all(
            VAR.fullmatch(k) and isinstance(v, str) for k, v in mapping.items()
        ):
            raise HardwareError(f"{path} [comm]: {label} maps UPPER_CASE names to strings")
        bad_tok = [f"{k}={v}" for k, v in mapping.items() if v.startswith("@") and v[1:] not in NODE_TOKENS]
        if bad_tok:
            raise HardwareError(f"{path} [comm]: unknown node token(s) {', '.join(bad_tok)}")
    memory, nvme, roofline, thermal, power = (
        data.get("memory", {}),
        data.get("nvme", {}),
        data.get("roofline", {}),
        data.get("thermal", {}),
        data.get("power", {}),
    )
    if nvme:
        if "path" in nvme and (not isinstance(nvme["path"], str) or not nvme["path"]):
            raise HardwareError(f"{path} [nvme]: path must be a non-empty string")
        num_nvme = {k: nvme[k] for k in nvme if k != "path"}
        if bad := [k for k, v in num_nvme.items() if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0]:
            raise HardwareError(f"{path} [nvme]: {', '.join(bad)} must be positive numbers")
    if roofline:
        if roofline.get("source") != "measured":
            raise HardwareError(f'{path} [roofline]: source must be "measured" (run roofline-probe)')
        ref = roofline.get("receipt")
        if not isinstance(ref, str) or not ref:
            raise HardwareError(f"{path} [roofline]: receipt must name the roofline-probe receipt")
        present = {k: roofline[k] for k in ROOFLINE_METRICS if k in roofline}
        if not present:
            raise HardwareError(f"{path} [roofline]: record at least one metric ({', '.join(ROOFLINE_METRICS)})")
        if bad := [k for k, v in present.items() if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0]:
            raise HardwareError(f"{path} [roofline]: {', '.join(bad)} must be positive numbers")
        _validate_roofline_receipt(path, directory, ref, present)
    for table, section in (
        ("memory", {k: memory[k] for k in ("floor_gib",) if k in memory}),
        ("thermal", thermal),
        ("power", power),
    ):
        if bad := [k for k, v in section.items() if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0]:
            raise HardwareError(f"{path} [{table}]: {', '.join(bad)} must be non-negative numbers")
    if not isinstance(memory.get("drop_caches", False), bool) or not isinstance(chip.get("unified", False), bool):
        raise HardwareError(f"{path}: [chip] unified and [memory] drop_caches must be booleans")
    ladder = [thermal[k] for k in ("resume_c", "pause_c", "hard_c") if k in thermal]
    if ladder != sorted(ladder):
        raise HardwareError(f"{path} [thermal]: resume_c, pause_c, and hard_c must rise in order")
    return Hardware(
        name,
        arch,
        gpu,
        ranks,
        transport,
        dict(env),
        chip.get("unified", False),
        memory.get("floor_gib"),
        memory.get("drop_caches", False),
        dict(thermal),
        dict(power),
        dict(multi_env),
        max_ranks,
        sku,
        float(mem_gib) if mem_gib is not None else None,
        numa,
        dict(nvme),
        dict(roofline),
    )


def _validate_roofline_receipt(profile_path: Path, directory: Path, ref: str, present: dict[str, object]) -> None:
    ref_path = Path(ref)
    candidates = [ref_path] if ref_path.is_absolute() else [directory.parent / ref_path, directory / ref_path]
    receipt_path = next((c for c in candidates if c.is_file()), None)
    if receipt_path is None:
        raise HardwareError(f"{profile_path} [roofline]: receipt not found ({ref})")
    try:
        doc = json.loads(receipt_path.read_text())
    except (OSError, ValueError) as err:
        raise HardwareError(f"{profile_path} [roofline]: invalid receipt {ref}: {err}") from None
    probe = doc.get("probe") if isinstance(doc, dict) else None
    if (
        not isinstance(doc, dict)
        or doc.get("kind") != "roofline"
        or doc.get("mock") is not False
        or (isinstance(probe, dict) and probe.get("backend") == "mock")
    ):
        raise HardwareError(f"{profile_path} [roofline]: receipt {ref} must be a non-mock roofline-probe receipt")
    ceilings = doc.get("ceilings")
    if not isinstance(ceilings, dict):
        raise HardwareError(f"{profile_path} [roofline]: receipt {ref} missing ceilings")
    for k, val in present.items():
        got = ceilings.get(k)
        if not isinstance(got, (int, float)) or isinstance(got, bool) or abs(float(val) - float(got)) > 0.15:
            raise HardwareError(f"{profile_path} [roofline]: {k}={val} does not match receipt {ref} ({got})")


def probe_host() -> dict | None:
    """Detect local GPU architecture(s) and count across CUDA, HIP, or Apple Metal."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            arches = [
                int(p[0]) * 10 + int(p[1])
                for line in out.stdout.splitlines()
                if len(p := line.strip().split(".")) == 2 and all(x.isdigit() for x in p)
            ]
            if arches:
                return {"backend": "cuda", "arches": arches, "count": len(arches)}
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        out = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            gfx = [m[1] for m in GFX_NAME.finditer(out.stdout)]
            if gfx:
                return {"backend": "hip", "arches": gfx, "count": len(gfx)}
    except (OSError, subprocess.TimeoutExpired):
        pass
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return {"backend": "metal", "arches": ["apple"], "count": 1}
    return None
