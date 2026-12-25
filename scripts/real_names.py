"""Fail when a real model, recipe, or machine name appears in shared repository files or paths.

Public open-weights model architecture names are permitted strictly under `examples/`;
private/internal engine, recipe, and machine identifiers remain banned repo-wide.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# Bracketed characters ensure this scanner does not match its own source text.
ALWAYS_BANNED = re.compile(
    r"fl[a]sh.?next|in[k]ling|\bd[s]v4\d*|\bm[m]3\d*\b|"
    r"m[i]a-recipe|l[o]op9b|tens[o]rfold|bl[o]od[_-]?spark|ubtgp[u]\d+",
    re.IGNORECASE,
)
PRIVATE_ENGINE_WORD = re.compile(r"(?<![a-z0-9])bl[o]od(?![a-z0-9])", re.IGNORECASE)
PUBLIC_MODEL_NAMES = re.compile(
    r"q[w]en|g[l]m|de[e]pseek|mi[n]imax|se[n]senova",
    re.IGNORECASE,
)
DATASET_EXEMPT_ENGINE_WORD = frozenset({"testkit/src/recipe_testkit/sets/mmlu200.jsonl"})
FIX = (
    "real-names: shared recipe-kit code must stay model-, engine-, and machine-agnostic "
    "(public open-weights model names are allowed only under examples/; private engine/host "
    "names are banned repo-wide)."
)


def is_example_path(path: str) -> bool:
    return path.startswith("examples/")


def check_text(path: str, text: str) -> list[str]:
    """Return violations for a single path and its UTF-8 text contents."""
    found: list[str] = []
    example = is_example_path(path)
    check_engine_word = path not in DATASET_EXEMPT_ENGINE_WORD

    if match := ALWAYS_BANNED.search(path):
        found.append(f"{path}: path names {match[0]}")
    if check_engine_word and (match := PRIVATE_ENGINE_WORD.search(path)):
        found.append(f"{path}: path names {match[0]}")
    if not example and (match := PUBLIC_MODEL_NAMES.search(path)):
        found.append(f"{path}: path names {match[0]}")

    for number, line in enumerate(text.splitlines(), 1):
        if match := ALWAYS_BANNED.search(line):
            found.append(f"{path}:{number}: {match[0]}")
        if check_engine_word and (match := PRIVATE_ENGINE_WORD.search(line)):
            found.append(f"{path}:{number}: {match[0]}")
        if not example and (match := PUBLIC_MODEL_NAMES.search(line)):
            found.append(f"{path}:{number}: {match[0]}")
    return found


def selftest() -> int:
    """Verify relaxation under examples/ and strict enforcement everywhere else."""
    q = "q" + "wen"
    b = "b" + "lood"
    bs = b + "-spark"
    host = "ubtgp" + "u01"
    cases = [
        (f"examples/{q}35b-cuda/README.md", f"Reference {q} core", False),
        (f"crates/rk-cli/{q}.rs", "ok", True),
        ("crates/rk-cli/src/main.rs", f"using {q} model", True),
        (f"examples/{q}35b-cuda/src/core.c", f"from {bs}", True),
        (f"examples/{q}35b-cuda/src/core.c", f"from {b}_spark", True),
        (f"examples/{q}35b-cuda/README.md", f"uses {b} runtime", True),
        (f"examples/{q}35b-cuda/src/core.c", f"prefix_{b}_suffix", True),
        (f"examples/{q}35b-cuda/README.md", f"host {host}", True),
    ]
    for path, content, expect_fail in cases:
        hits = check_text(path, content)
        failed = bool(hits)
        if failed != expect_fail:
            print(f"selftest mismatch for {path!r}: expect_fail={expect_fail}, hits={hits}")
            return 1
    return 0


def main() -> int:
    args = sys.argv[1:]
    if args == ["--selftest"]:
        return selftest()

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
            found.extend(check_text(name, ""))
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            found.extend(check_text(name, ""))
            continue
        found.extend(check_text(name, data.decode("utf-8", "replace")))
    for line in found:
        print(line)
    if found:
        print(FIX)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
