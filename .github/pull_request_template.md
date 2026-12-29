> **Rules.** Before merge, run what this change needs on its exact head (the full suite is `make check`), then push and run `make ci-local RAN="<what you ran>"` to post `local-ci` and fill "Local verification" with that statement and the head SHA. Never edit that section by hand. The `Local verification` check refuses the PR while it is missing, names another head, or differs from what `local-ci` attested. A new push or rebase needs a new attestation. A reported failure (`FAILED=`) is final for that head: fix it in a new commit.

## Summary

<!-- One or two sentences describing what changed and why. -->

## Target branch

- [ ] Normal feature, bugfix, or docs PR targets `dev` (topic branch cut from `dev`)
- [ ] Release promotion targets `main` from `dev` only (requires `@jayleaton` approval via `.github/CODEOWNERS`)

## Type of change

- [ ] Bug fix
- [ ] Feature / enhancement
- [ ] Documentation / web
- [ ] Refactor / chore
- [ ] Release promotion (`dev` -> `main`)

## Verification

- [ ] Ran `make check` (or the relevant subset) on the exact pushed head
- [ ] Ran `make ci-local RAN="<what you ran>"` after the final push or rebase (maintainer, after importing fork commits onto a branch of this repository and opening or updating a PR from that branch)
- [ ] Added or updated tests for behavior changes (if applicable)
- [ ] Checked public-identifier hygiene (`publish-check`) (if applicable)

External / fork PRs: run `make check` locally and paste your command and result summary here. Leave this fork PR's `Local verification` section untouched: `make ci-local` cannot attest fork heads. A maintainer imports your commits onto a branch of this repository (preserving your authorship), opens or updates a PR from that branch, runs the required checks on that imported head, and fills that PR's `Local verification` section with `make ci-local`.

## Local verification

<!-- local-verification:start -->

Not attested yet: run what the change needs, then `make ci-local RAN="<what you ran>"` on the pushed head.

<!-- local-verification:end -->
