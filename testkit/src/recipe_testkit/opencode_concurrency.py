"""Concurrent OpenCode real-app workload (Tetris, multi-section website) + image/KV prefix-cache check."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .coding_acceptance_io import base_url
from .opencode_check import _opencode_cmd
from .prefix_cache_check import PrefixCacheConfig, run_multimodal_prefix_cache_check

SCHEMA = 1
DEFAULT_TASKS = ("tetris", "website")
AVAILABLE_TASKS = ("tetris", "website", "calculator")


@dataclass(frozen=True)
class OpenCodeConcurrencyConfig:
    concurrency: int = 2
    tasks: tuple[str, ...] = DEFAULT_TASKS
    timeout_s: float = 300.0
    opencode_bin: str | None = None
    require_opencode: bool = False
    with_image_cache_check: bool = True
    require_vision: bool = False
    prefix_tokens: int = 6144
    keep_workspaces: Path | None = None
    mock: bool = False


def _collect_web_text(work: Path) -> tuple[list[Path], str]:
    exts = {".html", ".htm", ".css", ".js", ".mjs"}
    files = sorted(p for p in work.rglob("*") if p.is_file() and p.suffix.lower() in exts and ".git" not in p.parts)
    combined = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in files)
    return files, combined


def _check_js_syntax(work: Path, files: list[Path]) -> str | None:
    node = shutil.which("node")
    if not node:
        return None
    for path in files:
        if path.suffix.lower() in (".js", ".mjs"):
            proc = subprocess.run([node, "--check", str(path)], cwd=work, capture_output=True, text=True, timeout=15)
            if proc.returncode != 0:
                return f"JS syntax error in {path.name}: {(proc.stderr or proc.stdout).strip()[:160]}"
    return None


def _verify_tetris(work: Path, marker: str, other_markers: list[str]) -> tuple[bool, list[str]]:
    files, combined = _collect_web_text(work)
    errors: list[str] = []
    if not files:
        return False, ["no HTML/CSS/JS files generated"]
    if len(combined) < 400:
        errors.append(f"generated Tetris bundle too small ({len(combined)} bytes)")
    lower = combined.lower()
    if "<canvas" not in lower:
        errors.append("missing <canvas> board element")
    if "<script" not in lower and not any(p.suffix.lower() == ".js" for p in files):
        errors.append("missing JavaScript game implementation")
    if not any(k in lower for k in ("arrowleft", "arrowright", "keydown", "addeventlistener")):
        errors.append("missing keyboard input handling")
    if not any(k in lower for k in ("requestanimationframe", "setinterval")):
        errors.append("missing game loop (requestAnimationFrame/setInterval)")
    if not any(k in lower for k in ("score", "lines", "clear")):
        errors.append("missing score/line-clear logic")
    if marker not in combined:
        errors.append(f"missing session marker {marker!r}")
    for leaked in other_markers:
        if leaked in combined:
            errors.append(f"cross-session contamination: found sibling marker {leaked!r}")
    if js_err := _check_js_syntax(work, files):
        errors.append(js_err)
    return not errors, errors


def _verify_website(work: Path, marker: str, other_markers: list[str]) -> tuple[bool, list[str]]:
    files, combined = _collect_web_text(work)
    errors: list[str] = []
    if not files:
        return False, ["no HTML/CSS/JS files generated"]
    if len(combined) < 400:
        errors.append(f"generated website bundle too small ({len(combined)} bytes)")
    lower = combined.lower()
    if "<nav" not in lower:
        errors.append("missing <nav> landmark")
    if len(re.findall(r"<section\b", lower)) < 3:
        errors.append("expected at least 3 <section> blocks")
    if "<footer" not in lower:
        errors.append("missing <footer> landmark")
    if "<style" not in lower and not any(p.suffix.lower() == ".css" for p in files):
        errors.append("missing CSS styling")
    if "<script" not in lower and not any(p.suffix.lower() == ".js" for p in files):
        errors.append("missing interactive JavaScript")
    if marker not in combined:
        errors.append(f"missing session marker {marker!r}")
    for leaked in other_markers:
        if leaked in combined:
            errors.append(f"cross-session contamination: found sibling marker {leaked!r}")
    if js_err := _check_js_syntax(work, files):
        errors.append(js_err)
    return not errors, errors


def _verify_calculator(work: Path, marker: str, other_markers: list[str]) -> tuple[bool, list[str]]:
    files, combined = _collect_web_text(work)
    errors: list[str] = []
    if not files or len(combined) < 300:
        errors.append("generated calculator bundle missing or too small")
    lower = combined.lower()
    if "<button" not in lower:
        errors.append("missing calculator buttons")
    if "<script" not in lower and not any(p.suffix.lower() == ".js" for p in files):
        errors.append("missing JavaScript calculator logic")
    if marker not in combined:
        errors.append(f"missing session marker {marker!r}")
    for leaked in other_markers:
        if leaked in combined:
            errors.append(f"cross-session contamination: found sibling marker {leaked!r}")
    if js_err := _check_js_syntax(work, files):
        errors.append(js_err)
    return not errors, errors


def _task_spec(kind: str, slot: int, marker: str) -> tuple[str, str, object]:
    if kind == "tetris":
        prompt = (
            f"Build a complete playable Tetris game in index.html titled '{marker}'. "
            "Include a 10x20 HTML <canvas> board, all 7 tetromino shapes (I, O, T, S, Z, J, L) with rotation, "
            "collision detection, line clearing, live score display, keyboard controls (ArrowLeft, ArrowRight, "
            "ArrowDown, ArrowUp), and a requestAnimationFrame or setInterval game loop. "
            "Write the files with your write tool and confirm completion."
        )
        return f"tetris_{slot}", prompt, _verify_tetris
    if kind == "website":
        prompt = (
            f"Build a complete responsive multi-section product website in index.html for '{marker}'. "
            "Include semantic <header>, <nav>, <main> with at least 3 <section> blocks (hero, features, FAQ/contact), "
            "<footer>, responsive CSS styling, and interactive JavaScript (such as an FAQ toggle or theme switch). "
            "Write the files with your write tool and confirm completion."
        )
        return f"website_{slot}", prompt, _verify_website
    if kind == "calculator":
        prompt = (
            f"Build an interactive web calculator in index.html titled '{marker}' with <button> controls for "
            "digits and +, -, *, /, =, clear, CSS grid layout, and JavaScript evaluation logic. "
            "Write the files with your write tool and confirm completion."
        )
        return f"calculator_{slot}", prompt, _verify_calculator
    raise ValueError(f"unknown opencode task {kind!r}: choose from {', '.join(AVAILABLE_TASKS)}")


def _write_opencode_config(work: Path, url: str, model: str, timeout_s: float) -> Path:
    cfg_path = work / "opencode.json"
    cfg = {
        "$schema": "https://opencode.ai/config.json",
        "autoupdate": False,
        "model": f"readiness/{model}",
        "small_model": f"readiness/{model}",
        "provider": {
            "readiness": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "SubFrame Target",
                "options": {"baseURL": base_url(url) + "/v1", "apiKey": "local", "timeout": int(timeout_s * 1000)},
                "models": {model: {"name": model, "tool_call": True, "reasoning": True}},
            }
        },
    }
    cfg_path.write_text(json.dumps(cfg, indent=1) + "\n")
    return cfg_path


def _run_session(
    binary: str,
    url: str,
    model: str,
    name: str,
    kind: str,
    marker: str,
    other_markers: list[str],
    prompt: str,
    verifier,
    work: Path,
    timeout_s: float,
) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    cfg_path = _write_opencode_config(work, url, model, timeout_s)
    subprocess.run(["git", "-C", str(work), "init", "-q"], check=False)
    env = {**os.environ, "OPENCODE_CONFIG": str(cfg_path)}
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
        return {
            "name": name,
            "kind": kind,
            "marker": marker,
            "passed": False,
            "duration_s": round(time.perf_counter() - t0, 3),
            "errors": [str(err)],
        }
    tool_events = sum(
        1 for line in proc.stdout.splitlines() if '"type":"tool_use"' in line or '"type": "tool_use"' in line
    )
    errors: list[str] = []
    if proc.returncode != 0:
        err_tail = (proc.stderr or "").strip().splitlines()
        hint = f" ({err_tail[-1][:140]})" if err_tail else ""
        errors.append(f"opencode exited {proc.returncode}{hint}")
    if tool_events < 1:
        errors.append("no tool_use events recorded")
    verified, verify_errors = verifier(work, marker, other_markers)
    errors.extend(verify_errors)
    files, _ = _collect_web_text(work)
    return {
        "name": name,
        "kind": kind,
        "marker": marker,
        "passed": proc.returncode == 0 and tool_events >= 1 and verified,
        "returncode": proc.returncode,
        "tool_events": tool_events,
        "artifacts": [str(p.relative_to(work)) for p in files],
        "duration_s": round(time.perf_counter() - t0, 3),
        "errors": errors,
    }


def run_opencode_concurrency(url: str, model: str, cfg: OpenCodeConcurrencyConfig | None = None) -> dict:
    """Launch parallel OpenCode app-building sessions and verify artifacts, isolation, and image/KV cache safety."""
    cfg = cfg or OpenCodeConcurrencyConfig()
    if cfg.concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if not cfg.tasks:
        raise ValueError("tasks must be non-empty")
    for task_kind in cfg.tasks:
        if task_kind not in AVAILABLE_TASKS:
            raise ValueError(f"unknown opencode task {task_kind!r}: choose from {', '.join(AVAILABLE_TASKS)}")

    t0 = time.perf_counter()
    binary = cfg.opencode_bin or shutil.which("opencode")
    failures: list[str] = []

    image_cache_doc: dict | None = None
    if cfg.with_image_cache_check:
        pc_cfg = PrefixCacheConfig(
            prefix_tokens=cfg.prefix_tokens,
            require_vision=cfg.require_vision,
            mock=cfg.mock,
        )
        image_cache_doc = run_multimodal_prefix_cache_check(url, model, pc_cfg)
        if not image_cache_doc.get("passed"):
            failures.extend(f"image_prefix_cache: {f}" for f in image_cache_doc.get("failures") or ["failed"])

    if not binary:
        status = "failed" if (cfg.require_opencode or failures) else "skipped"
        if cfg.require_opencode:
            failures.append("opencode CLI not found on PATH (--require-opencode)")
        return {
            "schema": SCHEMA,
            "verdict": "PASS" if status == "skipped" and not failures else "FAIL",
            "status": status,
            "ran_opencode": False,
            "reason": "opencode CLI not found on PATH",
            "concurrency": cfg.concurrency,
            "sessions": [],
            "image_prefix_cache": image_cache_doc,
            "duration_s": round(time.perf_counter() - t0, 3),
            "failures": failures,
        }

    nonce = secrets.token_hex(4)
    specs = []
    markers = []
    for idx in range(cfg.concurrency):
        kind = cfg.tasks[idx % len(cfg.tasks)]
        marker = f"{kind.upper()}-{nonce}-S{idx + 1}"
        markers.append(marker)
        name, prompt, verifier = _task_spec(kind, idx + 1, marker)
        specs.append((name, kind, marker, prompt, verifier))

    workspaces_dir: str | None = None
    with tempfile.TemporaryDirectory(prefix="rk-opencode-conc-") as tmp:
        if cfg.keep_workspaces is not None:
            root = cfg.keep_workspaces / f"run-{nonce}"
            workspaces_dir = str(root)
        else:
            root = Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            futs = [
                pool.submit(
                    _run_session,
                    binary,
                    url,
                    model,
                    name,
                    kind,
                    marker,
                    [m for m in markers if m != marker],
                    prompt,
                    verifier,
                    root / name,
                    cfg.timeout_s,
                )
                for name, kind, marker, prompt, verifier in specs
            ]
            sessions = [f.result() for f in futs]

    for sess in sessions:
        if not sess.get("passed"):
            detail = "; ".join(sess.get("errors") or ["failed"])
            failures.append(f"session {sess['name']!r} failed: {detail}")

    return {
        "schema": SCHEMA,
        "verdict": "PASS" if not failures else "FAIL",
        "status": "passed" if not failures else "failed",
        "ran_opencode": True,
        "concurrency": cfg.concurrency,
        "workspaces_dir": workspaces_dir,
        "sessions": sessions,
        "image_prefix_cache": image_cache_doc,
        "duration_s": round(time.perf_counter() - t0, 3),
        "failures": failures,
    }


def text(doc: dict) -> str:
    """Concise multi-line human summary of an OpenCode concurrency report."""
    lines = [
        f"opencode-concurrency: {doc.get('verdict')} (status={doc.get('status')}, "
        f"concurrency={doc.get('concurrency')}, duration={doc.get('duration_s', 0):.2f}s)"
    ]
    for sess in doc.get("sessions") or ():
        tag = "PASS" if sess.get("passed") else "FAIL"
        arts = ", ".join(sess.get("artifacts") or ()) or "none"
        lines.append(
            f"  {tag}  {sess['name']:14s}  tools={sess.get('tool_events', 0)} "
            f"files=[{arts}] ({sess.get('duration_s', 0):.2f}s)"
        )
    if img := doc.get("image_prefix_cache"):
        tag = "PASS" if img.get("passed") else "FAIL"
        lines.append(f"  {tag}  image_cache     mode={img.get('mode')} ({img.get('duration_s', 0):.2f}s)")
    for fail in doc.get("failures") or ():
        lines.append(f"  FAIL: {fail}")
    return "\n".join(lines)


def write_mock_opencode_shim(path: Path, leak_marker: str = "") -> Path:
    """Write a deterministic stand-in opencode executable for --mock runs and unit tests."""
    template = """#!__PYTHON__
import json, os, re, sys, urllib.request
from pathlib import Path

cfg = json.loads(Path(os.environ["OPENCODE_CONFIG"]).read_text())
base = cfg["provider"]["readiness"]["options"]["baseURL"].rstrip("/")
model = next(iter(cfg["provider"]["readiness"]["models"]))
prompt = sys.argv[-1]
m = re.search(r"'([A-Z]+-[0-9a-f]+-S\\d+)'", prompt)
marker = m.group(1) if m else "MOCK-SESSION"
payload = {
    "model": model,
    "messages": [{"role": "user", "content": prompt[:120]}],
    "max_tokens": 16,
    "temperature": 0.0,
}
req = urllib.request.Request(
    base + "/chat/completions",
    json.dumps(payload).encode(),
    {"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=30) as resp:
    resp.read()

leak = __LEAK__
if "Tetris" in prompt:
    html = (
        "<!doctype html><html><head><title>__M__</title></head><body>"
        "<h1>__M__</h1><div id='score'>Score: 0 Lines: 0</div>"
        "<canvas id='board' width='200' height='400'></canvas>"
        "<script>const SHAPES={I:[[1,1,1,1]],O:[[1,1],[1,1]],T:[[0,1,0],[1,1,1]],"
        "S:[[0,1,1],[1,1,0]],Z:[[1,1,0],[0,1,1]],J:[[1,0,0],[1,1,1]],L:[[0,0,1],[1,1,1]]};"
        "let score=0,lines=0;document.addEventListener('keydown',e=>{"
        "if(['ArrowLeft','ArrowRight','ArrowDown','ArrowUp'].includes(e.key))score+=0;});"
        "function loop(){requestAnimationFrame(loop);}loop();/* __L__ */</script></body></html>\\n"
    )
elif "calculator" in prompt:
    html = (
        "<!doctype html><html><head><title>__M__</title><style>.grid{display:grid}</style></head><body>"
        "<h1>__M__</h1><div class='grid'><button>1</button><button>+</button><button>=</button></div>"
        "<script>const calc=(a,b)=>a+b;/* __L__ */</script></body></html>\\n"
    )
else:
    html = (
        "<!doctype html><html><head><title>__M__</title>"
        "<style>body{display:grid}@media(max-width:768px){main{display:block}}</style></head>"
        "<body><header><nav><a href='#hero'>__M__</a></nav></header><main>"
        "<section id='hero'><h1>__M__</h1></section>"
        "<section id='features'><p>Fast local inference.</p></section>"
        "<section id='faq'><button id='toggle'>FAQ</button></section></main>"
        "<footer><p>__M__ footer</p></footer>"
        "<script>document.getElementById('toggle').addEventListener('click',()=>{});"
        "/* __L__ */</script></body></html>\\n"
    )
html = html.replace("__M__", marker).replace("__L__", leak)
Path("index.html").write_text(html)
print(json.dumps({"type": "tool_use", "name": "write", "path": "index.html"}))
print(json.dumps({"type": "text", "text": "Created index.html for " + marker}))
"""
    script = template.replace("__PYTHON__", sys.executable).replace("__LEAK__", repr(leak_marker))
    path.write_text(script)
    path.chmod(0o755)
    return path


def add_parser(commands) -> None:
    sub = commands.add_parser(
        "opencode-concurrency",
        help="Run parallel OpenCode real-app builds (Tetris, website) + multimodal image/KV cache-hit verification.",
    )
    sub.set_defaults(run=run_cli)
    sub.add_argument("--url", help="Running OpenAI-compatible server base URL")
    sub.add_argument("--model", default="mock", help="Served model name (default: mock)")
    sub.add_argument("--concurrency", type=int, default=2, help="Parallel OpenCode sessions (default: 2)")
    sub.add_argument(
        "--tasks",
        default=",".join(DEFAULT_TASKS),
        help=f"Comma-separated task templates: {', '.join(AVAILABLE_TASKS)} (default: tetris,website)",
    )
    sub.add_argument("--timeout", type=float, default=300.0, help="Per-session timeout in seconds (default: 300)")
    sub.add_argument("--opencode-bin", help="Explicit opencode executable path (default: search PATH)")
    sub.add_argument("--require-opencode", action="store_true", help="Fail if opencode CLI is missing")
    sub.add_argument("--skip-image-cache-check", action="store_true", help="Skip multimodal image/KV cache check")
    sub.add_argument("--require-vision", action="store_true", help="Fail if server rejects multimodal image_url")
    sub.add_argument("--prefix-tokens", type=int, default=6144, help="Shared prefix tokens for image cache check")
    sub.add_argument("--keep-workspaces", type=Path, help="Persist generated app workspaces under this directory")
    sub.add_argument("--mock", action="store_true", help="Run against local stand-in server with mock opencode shim")
    sub.add_argument("--out", type=Path, help="Write JSON report here")


def run_cli(args) -> int:
    from .mock.server import Mock

    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    if args.mock:
        with (
            tempfile.TemporaryDirectory(prefix="rk-oc-shim-") as shim_dir,
            Mock(
                name=args.model, delay=0.002, together_s=0.02, chunk_delay=0.0002, cache_words=4000, prefill_tps=4000.0
            ) as m,
        ):
            shim = write_mock_opencode_shim(Path(shim_dir) / "mock-opencode")
            cfg = OpenCodeConcurrencyConfig(
                concurrency=args.concurrency,
                tasks=tasks,
                timeout_s=args.timeout,
                opencode_bin=args.opencode_bin or str(shim),
                require_opencode=True,
                with_image_cache_check=not args.skip_image_cache_check,
                require_vision=args.require_vision,
                prefix_tokens=args.prefix_tokens,
                keep_workspaces=args.keep_workspaces,
                mock=True,
            )
            doc = run_opencode_concurrency(m.url, args.model, cfg)
    else:
        if not args.url:
            raise ValueError("pass --url URL or --mock")
        cfg = OpenCodeConcurrencyConfig(
            concurrency=args.concurrency,
            tasks=tasks,
            timeout_s=args.timeout,
            opencode_bin=args.opencode_bin,
            require_opencode=args.require_opencode,
            with_image_cache_check=not args.skip_image_cache_check,
            require_vision=args.require_vision,
            prefix_tokens=args.prefix_tokens,
            keep_workspaces=args.keep_workspaces,
            mock=False,
        )
        doc = run_opencode_concurrency(args.url, args.model, cfg)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(text(doc))
    return 0 if doc["verdict"] == "PASS" else 1
