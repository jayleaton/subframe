"""Fail when any tracked or untracked (not ignored) text file exceeds the line limit."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# Auto-generated dependency lockfiles are exempt from the source line-count limit.
SKIP_NAMES = frozenset({"Cargo.lock"})


def main() -> int:
    limit = int(sys.argv[1])
    files = subprocess.run(
        ["git", "ls-files", "-z", "-co", "--exclude-standard", *sys.argv[2:]],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    too_long = []
    for name in filter(None, files.split("\0")):
        path = Path(name)
        if path.name in SKIP_NAMES:
            continue
        if not path.is_file() or b"\0" in (data := path.read_bytes())[:8192]:
            continue
        if (count := data.count(b"\n")) > limit:
            too_long.append(f"{name}: {count} lines (limit {limit})")
    for line in too_long:
        print(line)
    return 1 if too_long else 0


if __name__ == "__main__":
    sys.exit(main())
