"""Model-core KL divergence gate hook: executes any backend's KL eval command and enforces mean/peak thresholds."""

from __future__ import annotations

import json
import math
import shlex
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from . import GateResult

DEFAULT_MAX_MEAN_KL = 0.05
DEFAULT_MAX_PEAK_KL = 0.50


def mock_kl_command() -> str:
    """Stand-in KL evaluator command querying GET {url}/mock/kl for selftest and --mock runs."""
    return f"{shlex.quote(sys.executable)} -m recipe_testkit _mock-kl --url {{url}} --out {{out}}"


def run_mock_kl_cli(url: str, out: Path) -> int:
    """Fetch stand-in KL JSON from GET {url}/mock/kl and write it to out."""
    with urllib.request.urlopen(url.rstrip("/") + "/mock/kl", timeout=30) as resp:
        doc = json.load(resp)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    return 0


def _finite_nonneg(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) and f >= 0.0 else None


def evaluate_kl_doc(
    doc: dict,
    max_mean_kl: float = DEFAULT_MAX_MEAN_KL,
    max_peak_kl: float = DEFAULT_MAX_PEAK_KL,
    min_tokens: int = 1,
) -> GateResult:
    """Validate a model-core KL JSON report against max mean and max peak KL thresholds."""
    if not isinstance(doc, dict):
        return GateResult("kl_eval", False, "KL evaluator did not return a JSON object")
    mean_kl = _finite_nonneg(doc.get("mean_kl"))
    peak_kl = _finite_nonneg(doc.get("peak_kl"))
    if mean_kl is None or peak_kl is None:
        return GateResult("kl_eval", False, "KL report missing finite non-negative mean_kl or peak_kl")
    tokens = doc.get("tokens_compared")
    problems: list[str] = []
    if min_tokens > 0:
        if type(tokens) is not int or tokens < min_tokens:
            problems.append(f"tokens_compared={tokens} < {min_tokens}")
    elif tokens is not None and (type(tokens) is not int or tokens < 0):
        problems.append(f"tokens_compared={tokens} must be a non-negative integer")
    if mean_kl > max_mean_kl:
        problems.append(f"mean_kl {mean_kl:.5f} > {max_mean_kl:.5f}")
    if peak_kl > max_peak_kl:
        problems.append(f"peak_kl {peak_kl:.5f} > {max_peak_kl:.5f}")
    metrics = {
        "mean_kl": round(mean_kl, 6),
        "peak_kl": round(peak_kl, 6),
        **({"tokens_compared": tokens} if type(tokens) is int else {}),
        **({"top1_match_rate": doc["top1_match_rate"]} if isinstance(doc.get("top1_match_rate"), (int, float)) else {}),
        **({"backend": doc["backend"]} if isinstance(doc.get("backend"), str) else {}),
    }
    base = f"mean_kl={mean_kl:.5f} (<= {max_mean_kl:.5f}), peak_kl={peak_kl:.5f} (<= {max_peak_kl:.5f})"
    if type(tokens) is int:
        base += f", tokens={tokens}"
    line = base + ("; " + "; ".join(problems) if problems else "")
    return GateResult("kl_eval", not problems, line, metrics=metrics)


def kl_eval(
    command: str,
    url: str,
    model: str | None = None,
    max_mean_kl: float = DEFAULT_MAX_MEAN_KL,
    max_peak_kl: float = DEFAULT_MAX_PEAK_KL,
    min_tokens: int = 1,
    timeout_s: float = 1800.0,
) -> GateResult:
    """Execute a model-core KL gate command and judge its JSON output against mean/peak KL ceilings."""
    with tempfile.TemporaryDirectory(prefix="rk-kl-eval-") as tmpdir:
        out_path = Path(tmpdir) / "kl.json"
        argv = [
            part.replace("{url}", url.rstrip("/"))
            .replace("{model}", model or "default")
            .replace("{out}", str(out_path))
            for part in shlex.split(command)
        ]
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired) as err:
            return GateResult("kl_eval", False, f"KL command failed to run: {err}")
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:]
            detail = tail[0][:160] if tail else ""
            return GateResult(
                "kl_eval", False, f"KL command exited {proc.returncode}" + (f": {detail}" if detail else "")
            )
        raw_text = out_path.read_text() if out_path.is_file() else proc.stdout.strip()
        if not raw_text:
            return GateResult("kl_eval", False, "KL command produced neither output JSON file nor stdout JSON")
        try:
            doc = json.loads(raw_text)
        except ValueError:
            last = raw_text.splitlines()[-1]
            try:
                doc = json.loads(last)
            except ValueError as err:
                return GateResult("kl_eval", False, f"KL output is not valid JSON: {err}")
    return evaluate_kl_doc(doc, max_mean_kl=max_mean_kl, max_peak_kl=max_peak_kl, min_tokens=min_tokens)
