"""Model-core KL divergence gate hook: enforces thresholds, independent provenance, and release-candidate matrices."""

from __future__ import annotations

import copy
import json
import shlex
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from . import GateResult
from .kl_fixtures import clean_independent_control_doc, planted_rc_kl_faults
from .kl_release import (
    DEFAULT_MAX_MEAN_KL,
    DEFAULT_MAX_MISSING_SUPPORT_RATE,
    DEFAULT_MAX_P99_KL,
    DEFAULT_MAX_PEAK_KL,
    DEFAULT_MIN_GREEDY_MATCH,
    DEFAULT_MIN_TOP1,
    DEFAULT_RC_MIN_TOKENS,
    DEFAULT_RC_MIN_TOP_K,
    DEFAULT_RC_REGIMES,
    VERDICT_DIAGNOSTIC_PASS,
    VERDICT_LOSSLESS,
    VERDICT_LOSSY_FAIL,
    VERDICT_PRECISION_MATCHED,
    check_duplicate_traces,
    normalize_regimes,
    rc_missing_gate_result,
    validate_precision_matrix,
    validate_provenance,
    validate_regime_cell,
)

__all__ = [
    "DEFAULT_MAX_MEAN_KL",
    "DEFAULT_MAX_MISSING_SUPPORT_RATE",
    "DEFAULT_MAX_P99_KL",
    "DEFAULT_MAX_PEAK_KL",
    "DEFAULT_MIN_GREEDY_MATCH",
    "DEFAULT_MIN_TOP1",
    "DEFAULT_RC_MIN_TOKENS",
    "DEFAULT_RC_MIN_TOP_K",
    "DEFAULT_RC_REGIMES",
    "VERDICT_DIAGNOSTIC_PASS",
    "VERDICT_LOSSLESS",
    "VERDICT_LOSSY_FAIL",
    "VERDICT_PRECISION_MATCHED",
    "clean_independent_control_doc",
    "evaluate_kl_doc",
    "kl_eval",
    "kl_eval_receipt",
    "mock_kl_command",
    "mock_kl_payload",
    "planted_rc_kl_faults",
    "rc_missing_gate_result",
    "run_mock_kl_cli",
    "selftest_release_controls",
]


def mock_kl_command() -> str:
    """Stand-in KL evaluator command querying GET {url}/mock/kl for selftest and --mock runs."""
    return f"{shlex.quote(sys.executable)} -m recipe_testkit _mock-kl --url {{url}} --out {{out}}"


def mock_kl_payload(*, fault: bool = False) -> dict:
    """Return stand-in KL JSON for GET /mock/kl (clean independent control or high-KL fault)."""
    doc = clean_independent_control_doc(lossless=False)
    if fault:
        doc["mean_kl"] = 0.25
        doc["p99_kl"] = 1.15
        doc["peak_kl"] = 1.85
        doc["top1_match_rate"] = 0.62
        for cell in doc["regimes"].values():
            cell["mean_kl"] = 0.25
            cell["p99_kl"] = 1.15
            cell["peak_kl"] = 1.85
            cell["top1_matches"] = 159
            cell["top1_match_rate"] = 159 / 256
    return doc


def run_mock_kl_cli(url: str, out: Path) -> int:
    """Fetch stand-in KL JSON from GET {url}/mock/kl and write it to out."""
    with urllib.request.urlopen(url.rstrip("/") + "/mock/kl", timeout=30) as resp:
        doc = json.load(resp)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    return 0


def evaluate_kl_doc(
    doc: dict,
    max_mean_kl: float = DEFAULT_MAX_MEAN_KL,
    max_peak_kl: float = DEFAULT_MAX_PEAK_KL,
    min_tokens: int = 1,
    *,
    release_candidate: bool = False,
    max_p99_kl: float = DEFAULT_MAX_P99_KL,
    min_top1: float = DEFAULT_MIN_TOP1,
    min_greedy_match: float = DEFAULT_MIN_GREEDY_MATCH,
    min_top_k: int = DEFAULT_RC_MIN_TOP_K,
    max_missing_support_rate: float = DEFAULT_MAX_MISSING_SUPPORT_RATE,
    required_regimes: tuple[str, ...] | None = None,
) -> GateResult:
    """Validate a single- or multi-regime KL report against thresholds, provenance, and precision audit."""
    if not isinstance(doc, dict):
        return GateResult(
            "kl_eval",
            False,
            "KL evaluator did not return a JSON object",
            metrics={"verdict": VERDICT_LOSSY_FAIL},
        )

    eff_min_tokens = max(min_tokens, DEFAULT_RC_MIN_TOKENS) if release_candidate else min_tokens
    doc_req = tuple(str(r) for r in doc.get("required_regimes") or () if str(r).strip())
    base_req = required_regimes if required_regimes is not None else (DEFAULT_RC_REGIMES if release_candidate else ())
    req_regimes = tuple(dict.fromkeys((*base_req, *doc_req)))

    problems: list[str] = []
    prov_problems, has_independent_ref = validate_provenance(doc, required=release_candidate)
    problems.extend(prov_problems)

    prec_problems, has_valid_prec, all_prec_lossless = validate_precision_matrix(
        doc,
        required=release_candidate,
        required_regimes=req_regimes,
    )
    problems.extend(prec_problems)

    regimes, reg_errors = normalize_regimes(doc)
    problems.extend(reg_errors)

    regime_metrics: dict[str, dict] = {}
    all_regimes_lossless = False

    if regimes is not None:
        problems.extend(check_duplicate_traces(regimes))
        missing_cells = [r for r in req_regimes if r not in regimes]
        if missing_cells:
            problems.append(f"missing required regimes: {', '.join(missing_cells)}")
        all_regimes_lossless = bool(regimes)
        for name, cell in regimes.items():
            c_probs, c_summary, c_lossless = validate_regime_cell(
                name,
                cell,
                release_candidate=release_candidate,
                max_mean_kl=max_mean_kl,
                max_p99_kl=max_p99_kl,
                max_peak_kl=max_peak_kl,
                min_tokens=eff_min_tokens,
                min_top1=min_top1,
                min_greedy_match=min_greedy_match,
                min_top_k=min_top_k,
                max_missing_support_rate=max_missing_support_rate,
            )
            problems.extend(c_probs)
            if c_summary:
                regime_metrics[name] = c_summary
            all_regimes_lossless = all_regimes_lossless and c_lossless
    else:
        if release_candidate and req_regimes:
            problems.append(f"missing required multi-regime matrix ({', '.join(req_regimes)})")
        c_probs, c_summary, c_lossless = validate_regime_cell(
            str(doc.get("mode") or "single"),
            doc,
            release_candidate=release_candidate,
            max_mean_kl=max_mean_kl,
            max_p99_kl=max_p99_kl,
            max_peak_kl=max_peak_kl,
            min_tokens=eff_min_tokens,
            min_top1=min_top1,
            min_greedy_match=min_greedy_match,
            min_top_k=min_top_k,
            max_missing_support_rate=max_missing_support_rate,
        )
        problems.extend(c_probs)
        if c_summary:
            regime_metrics[str(doc.get("mode") or "single")] = c_summary
        all_regimes_lossless = c_lossless

    passed = not problems
    if not passed:
        verdict = VERDICT_LOSSY_FAIL
    elif has_independent_ref and has_valid_prec:
        verdict = VERDICT_LOSSLESS if (all_prec_lossless and all_regimes_lossless) else VERDICT_PRECISION_MATCHED
    else:
        verdict = VERDICT_DIAGNOSTIC_PASS

    worst_mean = max((m["mean_kl"] for m in regime_metrics.values()), default=None)
    worst_peak = max((m["peak_kl"] for m in regime_metrics.values()), default=None)
    worst_p99 = max((m["p99_kl"] for m in regime_metrics.values() if "p99_kl" in m), default=None)
    min_obs_top1 = min((m["top1_match_rate"] for m in regime_metrics.values() if "top1_match_rate" in m), default=None)
    total_tokens = sum(m["tokens_compared"] for m in regime_metrics.values() if "tokens_compared" in m)

    metrics: dict = {
        "verdict": verdict,
        "release_candidate": release_candidate,
        **({"mean_kl": round(worst_mean, 6)} if worst_mean is not None else {}),
        **({"p99_kl": round(worst_p99, 6)} if worst_p99 is not None else {}),
        **({"peak_kl": round(worst_peak, 6)} if worst_peak is not None else {}),
        **({"tokens_compared": total_tokens} if total_tokens else {}),
        **({"top1_match_rate": round(min_obs_top1, 6)} if min_obs_top1 is not None else {}),
        **({"regimes": regime_metrics} if regimes is not None and regime_metrics else {}),
        **({"backend": doc["backend"]} if isinstance(doc.get("backend"), str) else {}),
    }

    if worst_mean is not None and worst_peak is not None:
        base = (
            f"verdict={verdict}, mean_kl={worst_mean:.5f} (<= {max_mean_kl:.5f}), "
            f"peak_kl={worst_peak:.5f} (<= {max_peak_kl:.5f})"
        )
        if total_tokens:
            base += f", tokens={total_tokens}"
    else:
        base = f"verdict={verdict}"
    line = base + ("; " + "; ".join(problems) if problems else "")
    return GateResult("kl_eval", passed, line, metrics=metrics)


def kl_eval_receipt(
    path: Path,
    max_mean_kl: float = DEFAULT_MAX_MEAN_KL,
    max_peak_kl: float = DEFAULT_MAX_PEAK_KL,
    min_tokens: int = 1,
    *,
    release_candidate: bool = False,
    max_p99_kl: float = DEFAULT_MAX_P99_KL,
    min_top1: float = DEFAULT_MIN_TOP1,
    required_regimes: tuple[str, ...] | None = None,
) -> GateResult:
    """Load a KL JSON receipt from disk and evaluate it fail-closed."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as err:
        return GateResult(
            "kl_eval",
            False,
            f"failed to load KL receipt {path}: {err}",
            metrics={"verdict": VERDICT_LOSSY_FAIL, "release_candidate": release_candidate},
        )
    return evaluate_kl_doc(
        doc,
        max_mean_kl=max_mean_kl,
        max_peak_kl=max_peak_kl,
        min_tokens=min_tokens,
        release_candidate=release_candidate,
        max_p99_kl=max_p99_kl,
        min_top1=min_top1,
        required_regimes=required_regimes,
    )


def kl_eval(
    command: str,
    url: str,
    model: str | None = None,
    max_mean_kl: float = DEFAULT_MAX_MEAN_KL,
    max_peak_kl: float = DEFAULT_MAX_PEAK_KL,
    min_tokens: int = 1,
    timeout_s: float = 1800.0,
    *,
    release_candidate: bool = False,
    max_p99_kl: float = DEFAULT_MAX_P99_KL,
    min_top1: float = DEFAULT_MIN_TOP1,
    required_regimes: tuple[str, ...] | None = None,
) -> GateResult:
    """Execute a model-core KL gate command and judge its JSON output against thresholds and RC rules."""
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
            return GateResult(
                "kl_eval",
                False,
                f"KL command failed to run: {err}",
                metrics={"verdict": VERDICT_LOSSY_FAIL, "release_candidate": release_candidate},
            )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:]
            detail = tail[0][:160] if tail else ""
            return GateResult(
                "kl_eval",
                False,
                f"KL command exited {proc.returncode}" + (f": {detail}" if detail else ""),
                metrics={"verdict": VERDICT_LOSSY_FAIL, "release_candidate": release_candidate},
            )
        raw_text = out_path.read_text() if out_path.is_file() else proc.stdout.strip()
        if not raw_text:
            return GateResult(
                "kl_eval",
                False,
                "KL command produced neither output JSON file nor stdout JSON",
                metrics={"verdict": VERDICT_LOSSY_FAIL, "release_candidate": release_candidate},
            )
        try:
            doc = json.loads(raw_text)
        except ValueError:
            last = raw_text.splitlines()[-1]
            try:
                doc = json.loads(last)
            except ValueError as err:
                return GateResult(
                    "kl_eval",
                    False,
                    f"KL output is not valid JSON: {err}",
                    metrics={"verdict": VERDICT_LOSSY_FAIL, "release_candidate": release_candidate},
                )
    return evaluate_kl_doc(
        doc,
        max_mean_kl=max_mean_kl,
        max_peak_kl=max_peak_kl,
        min_tokens=min_tokens,
        release_candidate=release_candidate,
        max_p99_kl=max_p99_kl,
        min_top1=min_top1,
        required_regimes=required_regimes,
    )


def selftest_release_controls() -> list[tuple[str, bool, str, GateResult]]:
    """Evaluate positive controls and all planted RC KL faults; returns (name, expect_pass, expect_verdict, result)."""
    checks: list[tuple[str, bool, str, GateResult]] = [
        (
            "rc_clean_precision_matched",
            True,
            VERDICT_PRECISION_MATCHED,
            evaluate_kl_doc(clean_independent_control_doc(lossless=False), release_candidate=True),
        ),
        (
            "rc_clean_lossless",
            True,
            VERDICT_LOSSLESS,
            evaluate_kl_doc(clean_independent_control_doc(lossless=True), release_candidate=True),
        ),
    ]
    for name, doc in planted_rc_kl_faults():
        checks.append(
            (
                f"rc_fault_{name}",
                False,
                VERDICT_LOSSY_FAIL,
                evaluate_kl_doc(copy.deepcopy(doc), release_candidate=True),
            )
        )
    return checks
