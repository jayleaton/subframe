#!/usr/bin/env bash
# Local CI entrypoint run before commits and pull requests.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Unset hook-injected git env vars so subprocess git calls in tests use their own working directory.
# shellcheck disable=SC2046
unset $(git rev-parse --local-env-vars)
exec make check
