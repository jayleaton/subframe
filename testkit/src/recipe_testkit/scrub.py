"""Scan a repository tree (and optionally git history) for private infrastructure, secrets, and AI trailers."""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

LOCAL_LIST = ".check-public.local"
ALLOW_LIST = ".check-public.allow"
WIDTH = 220

# Each pattern is written so its own source text does not match it, allowing zero-exclusion self-scans.
PATTERNS = (
    ("private IPv4 192.168/16", r"\b192\.168\.\d{1,3}\.\d{1,3}\b"),
    ("private IPv4 10/8", r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
    ("private IPv4 172.16/12", r"\b172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"),
    ("CGNAT / Tailscale IPv4", r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"),
    (
        "Tailscale or private IPv6",
        r"\bfd7[a]:115c:|\b(?:f[cd][0-9a-f]{2}|fe[89ab][0-9a-f]):(?::[0-9a-f]{0,4}|[0-9a-f]{1,4}:[0-9a-f:]+)|\.ts\.net\b",
    ),
    (
        "home directories",
        r"/hom[e]/(?!(?:user|you|ubuntu|<[a-z]+>)(?:/|$|[^\w.-]))[a-z0-9_.-]+(?:/|\b)"
        r"|/User[s]/(?!(?:user|you|ubuntu|<[a-z]+>)(?:/|$|[^\w.-]))[A-Za-z0-9_.-]+(?:/|\b)"
        r"|(^|[^\w.-])~/[a-z]",
    ),
    (
        "machine host names",
        r"\bdg[x]-?\d{1,2}\b|\bnod[e]-?\d{2}\b|\bgpu-?host-?\d{1,2}\b"
        r"|(?<![.\w-])[a-z0-9][a-z0-9-]*(?:\.[a-z0-9][a-z0-9-]*)*\.(?:loca[l]|la[n]|interna[l])(?![(\w-])",
    ),
    ("MAC address", r"\b([0-9a-f]{2}:){5}[0-9a-f]{2}\b"),
    ("GPU or MIG UUID", r"\b(GP[U]|MI[G])-[0-9a-f]{8}-[0-9a-f]{4}"),
    ("SSH or private key", r"ssh-(ed25519|rsa|dss) AAA[A]|BEGI[N] [A-Z ]*PRIVATE KEY"),
    (
        "tokens",
        r"\bh[f]_[A-Za-z0-9]{30,}|\bg[h][pousr]_[A-Za-z0-9]{30,}|githu[b]_pat_\w{20,}|\bs[k]-[\w-]{20,}"
        r"|\bAKI[A][0-9A-Z]{16}\b|xo[x][abprs]-[A-Za-z0-9-]{10,}|tske[y]-[a-z]+-[A-Za-z0-9-]{10,}",
    ),
    (
        "credential assignments",
        r"""\b(?:api[_-]?key|(?<!(?:bos|eos|pad|unk|sep|cls)_)(?<!mask_)token|secret|password|passwd)["']?\s*[:=]\s*"""
        r"""["'](?!<\|[^|"'<>]+\|>)[^"'\s]{12,}["']"""
        r"""|\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|bearer[_-]?token|secret|password|passwd)"""
        r"""\s*[:=]\s*(?![<"'{(\[])[A-Za-z0-9_/+.:@-]{12,}(?![A-Za-z0-9_/+.:@(-])""",
    ),
    (
        "AI attribution trailers",
        r"^\s*co-author[e]d-by:|^\s*(ai-)?(assist[e]d|generat[e]d)-by:"
        r"|^\s*signed-of[f]-by:.*(?:claud[e]|chatgp[t]|cod[e]x|copilo[t]|gemin[i])"
        r"|generat[e]d (with|by) .*(claud[e]|chatgp[t]|cod[e]x|copilo[t]|gemin[i]|an? ai\b)",
    ),
)
EMAIL = re.compile(r"[a-z0-9][a-z0-9._%+-]*@[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}", re.IGNORECASE)
PUBLIC_EMAIL = re.compile(
    r"([0-9]+\+)?[A-Za-z0-9-]+@users\.noreply\.github\.com|noreply@github\.com"
    r"|.*@(([a-z0-9-]+\.)*example\.(com|org|net)|invalid)",
    re.IGNORECASE,
)
UNPUBLISHABLE = re.compile(
    r"\.(log|out|pem|key|p12|pfx|safetensors|gguf|bin|dmp|hprof|heap|prof|nsys-rep|ncu-rep)$"
    r"|(^|/)\.env$|(^|/)id_(rsa|ecdsa|ed25519)"
)
POSIX_CLASSES = {
    "[:space:]": r"\s",
    "[:alnum:]": "a-zA-Z0-9",
    "[:alpha:]": "a-zA-Z",
    "[:digit:]": "0-9",
    "[:upper:]": "A-Z",
    "[:lower:]": "a-z",
    "[:xdigit:]": "0-9A-Fa-f",
}


@dataclass(frozen=True)
class Rule:
    """A named regex pattern and path globs it skips."""

    name: str
    regex: re.Pattern[str]
    skip: tuple[str, ...] = ()

    def applies(self, path: str) -> bool:
        return not any(fnmatch.fnmatch(path, glob) for glob in self.skip)


@dataclass
class Report:
    """Findings grouped by rule name in discovery order."""

    findings: dict[str, list[str]]
    scanned: int = 0
    commits: int | None = None

    def add(self, name: str, line: str) -> None:
        self.findings.setdefault(name, []).append(line[:WIDTH])

    def render(self) -> str:
        return "".join(f"== {name}\n" + "".join(f"{line}\n" for line in lines) for name, lines in self.findings.items())


def ere(pattern: str) -> str:
    """Convert POSIX character classes in list files to Python regex classes."""
    for posix, python in POSIX_CLASSES.items():
        pattern = pattern.replace(posix, python)
    return pattern


def rules(root: Path, extra: str = "") -> list[Rule]:
    """Built-in rules plus optional .check-public.local and CHECK_PUBLIC_EXTRA patterns."""
    found = [Rule(name, re.compile(regex, re.IGNORECASE)) for name, regex in PATTERNS]
    for line in _list_lines(root / LOCAL_LIST):
        regex, _, skip = line.partition("\t")
        found.append(Rule(f"local list ({LOCAL_LIST})", re.compile(ere(regex), re.IGNORECASE), tuple(skip.split())))
    if extra:
        found.append(Rule("CHECK_PUBLIC_EXTRA", re.compile(ere(extra), re.IGNORECASE)))
    return found


def allowed(root: Path) -> re.Pattern[str] | None:
    """Compiled allowlist regex from .check-public.allow, if present."""
    lines = [f"(?:{ere(line)})" for line in _list_lines(root / ALLOW_LIST)]
    return re.compile("|".join(lines)) if lines else None


def scan_text(report: Report, label: str, path: str, text: str, active: list[Rule], allow: re.Pattern[str] | None):
    for number, line in enumerate(text.splitlines(), start=1):
        where = f"{label}{path}:{number}:{line}"
        if allow and allow.search(where):
            continue
        for rule in active:
            if rule.applies(path) and rule.regex.search(line):
                report.add(rule.name, where)
        for email in EMAIL.finditer(line):
            if not PUBLIC_EMAIL.fullmatch(email[0]) and not (
                allow and allow.search(f"{label}{path}:{number}:{email[0]}")
            ):
                report.add("e-mail addresses", f"{label}{path}:{number}:{email[0]}")


def _decode_text(data: bytes) -> str | None:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", "replace")
    if b"\0" in data[:8192]:
        return None
    return data.decode("utf-8", "replace")


def scan_tree(root: Path, active: list[Rule], allow: re.Pattern[str] | None) -> Report:
    """Scan every tracked and untracked (not ignored) file except the two list files."""
    report = Report({})
    for path in _git(root, "ls-files", "-z", "-co", "--exclude-standard").split("\0"):
        if not path or path in (LOCAL_LIST, ALLOW_LIST) or not (root / path).is_file():
            continue
        report.scanned += 1
        if UNPUBLISHABLE.search(path):
            report.add("files that should not be published", path)
        scan_text(report, "path ", path, path, active, allow)
        text = _decode_text((root / path).read_bytes())
        if text is not None:
            scan_text(report, "", path, text, active, allow)
    return report


def scan_history(root: Path, report: Report, active: list[Rule], allow, revs: str | None, authors: set[str]) -> None:
    """Scan commit identities, messages, historical filenames, and reachable text blobs across history."""
    selection = [revs] if revs else ["--all"]
    rev_list = _git(root, "rev-list", *selection).split()
    report.commits = len(rev_list)
    if not rev_list:
        return
    for record in _git(root, "log", "--format=%h %ae %ce", *selection).splitlines():
        sha, author, committer = record.split(" ", 2)
        bad = [email for email in (author, committer) if not PUBLIC_EMAIL.fullmatch(email) and email not in authors]
        if bad:
            report.add("history: commit identities that are not public", f"{sha} {' '.join(bad)}")
    for message in _git(root, "log", "--format=%h%x00%B%x01", *selection).split("\x01"):
        sha, _, body = message.strip("\n").partition("\0")
        if sha:
            scan_text(report, f"history message {sha}", "", body, active, allow)
    for path in _history_paths(root, selection):
        if path in (LOCAL_LIST, ALLOW_LIST):
            continue
        if UNPUBLISHABLE.search(path) and not (allow and allow.search(f"history path {path}")):
            report.add("history: files that should not be published", path)
        scan_text(report, "history path ", path, path, active, allow)
    for path, text in _blobs(root, selection):
        if path not in (LOCAL_LIST, ALLOW_LIST):
            scan_text(report, "history ", path, text, active, allow)


def _history_paths(root: Path, selection: list[str]) -> list[str]:
    """Return every unique file path touched or reachable across commits in selection."""
    seen: dict[str, None] = {}
    raw = _git(root, "log", "-m", "--format=%x00", "--name-only", "-z", *selection)
    for entry in raw.split("\0"):
        path = entry.strip("\n")
        if path:
            seen.setdefault(path, None)
    for line in _git(root, "rev-list", "--objects", *selection).splitlines():
        _, _, path = line.partition(" ")
        if path:
            seen.setdefault(path, None)
    return list(seen)


def check(root: Path, history: bool = False, revs: str | None = None) -> Report:
    active = rules(root, os.environ.get("CHECK_PUBLIC_EXTRA", ""))
    allow = allowed(root)
    report = scan_tree(root, active, allow)
    if history:
        authors = set(os.environ.get("ALLOWED_AUTHORS", "").split())
        scan_history(root, report, active, allow, revs, authors)
    return report


def _blobs(root: Path, selection: list[str]) -> Iterator[tuple[str, str]]:
    """Yield each distinct text blob reachable from selection."""
    paths: dict[str, str] = {}
    for line in _git(root, "rev-list", "--objects", *selection).splitlines():
        sha, _, path = line.partition(" ")
        if path and sha not in paths:
            paths[sha] = path
    if not paths:
        return
    batch = subprocess.run(
        ["git", "-C", str(root), "cat-file", "--batch"],
        input="".join(f"{sha}\n" for sha in paths).encode(),
        capture_output=True,
        check=True,
    ).stdout
    offset = 0
    for sha in paths:
        header_end = batch.index(b"\n", offset)
        _, kind, size = batch[offset:header_end].decode().split()
        body = batch[header_end + 1 : header_end + 1 + int(size)]
        offset = header_end + 2 + int(size)
        if kind == "blob":
            text = _decode_text(body)
            if text is not None:
                yield paths[sha], text


def _list_lines(path: Path) -> Iterable[str]:
    if not path.exists():
        return []
    return [line for line in path.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {result.stderr.strip()} (not a git checkout?)")
    return result.stdout


def add_parser(commands) -> None:
    sub = commands.add_parser(
        "publish-check",
        help="Scan a git repo tree (and optionally --history) for private IPs, paths, secrets, and AI trailers.",
    )
    sub.set_defaults(run=run_cli)
    sub.add_argument("path", type=Path, nargs="?", default=Path("."), help="git checkout root to scan (default: .)")
    sub.add_argument("--history", action="store_true", help="also scan git commit messages, identities, and blobs")
    sub.add_argument("--revs", help="with --history: revision range (e.g. origin/main..HEAD)")


def run_cli(args: argparse.Namespace) -> int:
    report = check(args.path.resolve(), history=args.history, revs=args.revs)
    if report.findings:
        sys.stderr.write(report.render())
        total = sum(len(v) for v in report.findings.values())
        print(f"publish-check: FAIL ({total} finding(s) across {report.scanned} files)", file=sys.stderr)
        return 1
    extra = f" and {report.commits} commit(s)" if report.commits is not None else ""
    print(f"publish-check: PASS ({report.scanned} files{extra} clean)")
    return 0
