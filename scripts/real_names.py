"""Fail when a real model, recipe, or machine name appears in shared repository files or paths."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# Bracketed characters ensure this scanner does not match its own source text.
NAMES = re.compile(
    r"q[w]en|fl[a]sh.?next|g[l]m|de[e]pseek|mi[n]imax|in[k]ling|se[n]senova|\bd[s]v4\d*|\bm[m]3\d*\b|"
    r"m[i]a-recipe|l[o]op9b|tens[o]rfold|bl[o]od-spark|ubtgp[u]\d+",
    re.IGNORECASE,
)
FIX = (
    "real-names: shared recipe-kit code must stay model-, engine-, and machine-agnostic. "
    "Replace each matched name with a generic placeholder (e.g. org/example-model, mock)."
)


def main() -> int:
    files = subprocess.run(
        ["git", "ls-files", "-z", "-co", "--exclude-standard", *sys.argv[1:]],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    found = []
    for name in filter(None, files.split("\0")):
        path = Path(name)
        if match := NAMES.search(name):
            found.append(f"{name}: path names {match[0]}")
        if not path.is_file() or b"\0" in (data := path.read_bytes())[:8192]:
            continue
        for number, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            if match := NAMES.search(line):
                found.append(f"{name}:{number}: {match[0]}")
    for line in found:
        print(line)
    if found:
        print(FIX)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
