> **Rules.** Before merge, run what this change needs on its exact head (the full suite is `make check`), then push and run `make ci-local RAN="<what you ran>"` to post `local-ci` and fill "Local verification" with that statement and the head SHA. Never edit that section by hand. The `Local verification` check refuses the PR while it is missing, names another head, or differs from what `local-ci` attested. A new push or rebase needs a new attestation. A reported failure (`FAILED=`) is final for that head: fix it in a new commit.

## Problem

<!-- One or two sentences. -->

## Fix

<!-- How you fixed it. UI changes: before/after images. -->

## Local verification

<!-- local-verification:start -->

Not attested yet: run what the change needs, then `make ci-local RAN="<what you ran>"` on the pushed head.

<!-- local-verification:end -->
