"""Optional real `opencode run` E2E coding-agent smoke check (read, write+pytest, grep/edit bugfix)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .coding_acceptance_io import base_url


def _opencode_cmd(binary: str, model: str, prompt: str) -> list[str]:
    return [
        binary,
        "run",
        "--standalone",
        "--auto",
        "--archived",
        "--format",
        "json",
        "--model",
        f"readiness/{model}",
        prompt,
    ]


def _run_pytest(work: Path, target: str) -> bool:
    for argv in ([sys.executable, "-m", "pytest", "-q", target], ["pytest", "-q", target]):
        try:
            proc = subprocess.run(argv, cwd=work, capture_output=True, text=True, timeout=60)
            if proc.returncode == 0:
                return True
        except (OSError, subprocess.TimeoutExpired):
            continue
    return False


def _run_opencode_task(
    name: str,
    binary: str,
    model: str,
    prompt: str,
    work: Path,
    env: dict[str, str],
    timeout_s: float,
    verifier,
) -> dict:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            _opencode_cmd(binary, model, prompt),
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except Exception as err:
        return {"name": name, "passed": False, "duration_s": round(time.perf_counter() - t0, 3), "reason": str(err)}
    tool_events = sum(
        1 for line in proc.stdout.splitlines() if '"type":"tool_use"' in line or '"type": "tool_use"' in line
    )
    verified = False
    reason = ""
    if proc.returncode != 0:
        reason = f"returncode={proc.returncode}"
    elif tool_events < 1:
        reason = "no tool_use events recorded"
    else:
        verified = bool(verifier(proc.stdout))
        if not verified:
            reason = "post-condition verification failed"
    return {
        "name": name,
        "passed": proc.returncode == 0 and tool_events >= 1 and verified,
        "returncode": proc.returncode,
        "tool_events": tool_events,
        "duration_s": round(time.perf_counter() - t0, 3),
        **({"reason": reason} if reason else {}),
    }


def opencode_check(url: str, model: str, timeout_s: float = 180.0) -> dict:
    """Run a 3-task real opencode CLI smoke suite (read, write+pytest, grep/edit bugfix) in a temp dir."""
    t0 = time.perf_counter()
    binary = shutil.which("opencode")
    if not binary:
        return {
            "ran": False,
            "status": "skipped",
            "reason": "opencode CLI not found on PATH",
            "tasks": [],
            "failures": [],
        }
    tasks: list[dict] = []
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cfg_path = work / "opencode.json"
        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "autoupdate": False,
            "model": f"readiness/{model}",
            "small_model": f"readiness/{model}",
            "provider": {
                "readiness": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Readiness Target",
                    "options": {"baseURL": base_url(url) + "/v1", "apiKey": "local", "timeout": int(timeout_s * 1000)},
                    "models": {model: {"name": model, "tool_call": True, "reasoning": True}},
                }
            },
        }
        cfg_path.write_text(json.dumps(cfg, indent=1) + "\n")
        subprocess.run(["git", "-C", str(work), "init", "-q"], check=False)
        env = {**os.environ, "OPENCODE_CONFIG": str(cfg_path)}

        (work / "deploy_manifest.txt").write_text(
            "deployment_codename = ORBITAL-QUARTZ-422\nport_offset = 7331\nregion = test-region-01\n"
        )
        p1 = (
            "Read deploy_manifest.txt using your read tool and report the exact deployment_codename "
            "and port_offset values."
        )
        tasks.append(
            _run_opencode_task(
                "read",
                binary,
                model,
                p1,
                work,
                env,
                timeout_s,
                lambda out: "ORBITAL-QUARTZ-422" in out and "7331" in out,
            )
        )

        p2 = (
            "Create stats_mod.py with mean(xs) and clamp(x, lo, hi) functions, create test_stats_mod.py "
            "with pytest unit tests covering normal and edge cases, and run pytest on test_stats_mod.py."
        )
        tasks.append(
            _run_opencode_task(
                "write_pytest",
                binary,
                model,
                p2,
                work,
                env,
                timeout_s,
                lambda _out: (
                    (work / "stats_mod.py").is_file()
                    and (work / "test_stats_mod.py").is_file()
                    and _run_pytest(work, "test_stats_mod.py")
                ),
            )
        )

        (work / "rate_limiter.py").write_text(
            "class TokenBucket:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = capacity\n"
            "        self.tokens = capacity\n\n"
            "    def consume(self, n: int) -> bool:\n"
            "        if self.tokens > n:\n"
            "            self.tokens -= n\n"
            "            return True\n"
            "        return False\n\n"
            "    def refill(self, n: int) -> None:\n"
            "        self.tokens = min(self.capacity, self.tokens + n)\n"
        )
        (work / "test_rate_limiter.py").write_text(
            "from rate_limiter import TokenBucket\n\n"
            "def test_exact_consume_and_deplete():\n"
            "    tb = TokenBucket(capacity=5)\n"
            "    assert tb.consume(3) is True\n"
            "    assert tb.tokens == 2\n"
            "    assert tb.consume(2) is True\n"
            "    assert tb.tokens == 0\n"
            "    assert tb.consume(1) is False\n"
            "    tb.refill(4)\n"
            "    assert tb.tokens == 4\n"
        )
        p3 = (
            "Run pytest on test_rate_limiter.py, find and fix the bug in rate_limiter.py, "
            "and re-run pytest until test_rate_limiter.py passes."
        )
        tasks.append(
            _run_opencode_task(
                "grep_edit_bugfix",
                binary,
                model,
                p3,
                work,
                env,
                timeout_s,
                lambda _out: _run_pytest(work, "test_rate_limiter.py"),
            )
        )

    for task in tasks:
        if not task["passed"]:
            failures.append(f"opencode task {task['name']!r} failed: {task.get('reason', 'verification failed')}")
    return {
        "ran": True,
        "status": "passed" if not failures else "failed",
        "duration_s": round(time.perf_counter() - t0, 3),
        "tasks": tasks,
        "failures": failures,
    }
