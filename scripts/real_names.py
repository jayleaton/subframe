"""Fail when model names or private-hygiene leaks appear in shared repository files or paths.

Public open-weights model architecture names are permitted strictly under `examples/`.
Generic private infrastructure patterns (RFC1918/CGNAT IPs, local home paths) and any
optional local deny-list entries (`SUBFRAME_DENYLIST_FILE` or `~/.config/subframe/denylist.txt`)
are enforced repo-wide.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_DENYLIST_PATH = Path.home() / ".config" / "subframe" / "denylist.txt"

# Bracketed characters ensure this scanner does not match its own source text.
PUBLIC_MODEL_NAMES = re.compile(
    r"q[w]en|g[l]m|de[e]pseek|mi[n]imax|se[n]senova",
    re.IGNORECASE,
)
GENERIC_HYGIENE: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private IPv4 192.168/16", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("private IPv4 10/8", re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")),
    ("private IPv4 172.16/12", re.compile(r"\b172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b")),
    ("CGNAT / Tailscale IPv4", re.compile(r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("Tailscale domain", re.compile(r"\.t[s]\.net\b", re.IGNORECASE)),
    (
        "local user path",
        re.compile(
            r"/hom[e]/(?!(user|you|ubuntu|<[a-z]+>)/)[a-z0-9_.-]+/|/User[s]/[A-Za-z0-9_.-]+/",
        ),
    ),
)
FIX = (
    "real-names: shared SubFrame code must stay model-, engine-, and machine-agnostic "
    "(public open-weights model names are allowed only under examples/; private IPs, local "
    "user paths, and external deny-list entries are banned repo-wide)."
)


def is_example_path(path: str) -> bool:
    return path.startswith("examples/")


def load_denylist(path: Path | None = None, *, strict: bool = False) -> list[re.Pattern[str]]:
    """Load optional repo-wide regex patterns (one per line, `#` comments ignored)."""
    if path is None:
        env_path = os.environ.get("SUBFRAME_DENYLIST_FILE", "").strip()
        if env_path:
            path = Path(env_path).expanduser()
            strict = True
        else:
            path = DEFAULT_DENYLIST_PATH
    if not path.exists():
        if strict:
            raise FileNotFoundError(f"SUBFRAME_DENYLIST_FILE not found: {path}")
        return []
    patterns: list[re.Pattern[str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        patterns.append(re.compile(line, re.IGNORECASE))
    return patterns


def check_text(
    path: str,
    text: str,
    denylist: list[re.Pattern[str]] | None = None,
) -> list[str]:
    """Return violations for a single path and its UTF-8 text contents."""
    found: list[str] = []
    example = is_example_path(path)
    extra = denylist or []

    if not example and (match := PUBLIC_MODEL_NAMES.search(path)):
        found.append(f"{path}: path names {match[0]}")
    for label, pattern in GENERIC_HYGIENE:
        if match := pattern.search(path):
            found.append(f"{path}: path matches {label} ({match[0]})")
    for pattern in extra:
        if match := pattern.search(path):
            found.append(f"{path}: path matches denylist ({match[0]})")

    for number, line in enumerate(text.splitlines(), 1):
        if not example and (match := PUBLIC_MODEL_NAMES.search(line)):
            found.append(f"{path}:{number}: {match[0]}")
        for label, pattern in GENERIC_HYGIENE:
            if match := pattern.search(line):
                found.append(f"{path}:{number}: {label} ({match[0]})")
        for pattern in extra:
            if match := pattern.search(line):
                found.append(f"{path}:{number}: denylist ({match[0]})")
    return found


def selftest() -> int:
    """Verify relaxation under examples/, generic hygiene checks, and external deny-list support."""
    q = "q" + "wen"
    priv_ip = ".".join(("192", "168", "10", "42"))
    local_home = "/" + "home/" + "alice/project"
    with tempfile.TemporaryDirectory(prefix="sf-denylist-") as tmp:
        deny_file = Path(tmp) / "denylist.txt"
        deny_file.write_text("# local private entries\nacme_codename\ncorp-host-\\d+\n", encoding="utf-8")
        denylist = load_denylist(deny_file, strict=True)
        missing_default = load_denylist(Path(tmp) / "absent.txt", strict=False)
        if missing_default:
            print("selftest mismatch: absent optional denylist returned patterns")
            return 1

        cases = [
            (f"examples/{q}35b-cuda/README.md", f"Reference {q} core", False),
            (f"crates/rk-cli/{q}.rs", "ok", True),
            ("crates/rk-cli/src/main.rs", f"using {q} model", True),
            ("docs/notes.md", f"host {priv_ip}", True),
            ("docs/notes.md", f"path {local_home}", True),
            ("docs/notes.md", "loopback 127.0.0.1 and /home/user/demo", False),
            (f"examples/{q}35b-cuda/src/core.c", "from acme_codename", True),
            (f"examples/{q}35b-cuda/README.md", "host corp-host-01", True),
        ]
        for path, content, expect_fail in cases:
            hits = check_text(path, content, denylist)
            failed = bool(hits)
            if failed != expect_fail:
                print(f"selftest mismatch for {path!r}: expect_fail={expect_fail}, hits={hits}")
                return 1
    return 0


def main() -> int:
    args = sys.argv[1:]
    if args == ["--selftest"]:
        return selftest()

    try:
        denylist = load_denylist()
    except FileNotFoundError as err:
        print(f"real-names: {err}", file=sys.stderr)
        return 1

    files = subprocess.run(
        ["git", "ls-files", "-z", "-co", "--exclude-standard", *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    found: list[str] = []
    for name in filter(None, files.split("\0")):
        path = Path(name)
        if not path.is_file():
            found.extend(check_text(name, "", denylist))
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            found.extend(check_text(name, "", denylist))
            continue
        found.extend(check_text(name, data.decode("utf-8", "replace"), denylist))
    for line in found:
        print(line)
    if found:
        print(FIX)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
