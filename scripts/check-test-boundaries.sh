#!/usr/bin/env bash
# Fails if any Go *_test.go lives outside the allowed test boundaries.
set -euo pipefail
cd "$(dirname "$0")/.."

boundaries=(
  apps/web/internal/services
  apps/web/internal/api
  deploy/cmd/railway-setup
  scripts/cilocal/verify
)

offenders=()
while IFS= read -r file; do
  [ -e "$file" ] || continue
  dir=$(dirname "$file")
  matched=0
  for boundary in "${boundaries[@]}"; do
    if [ "$dir" = "$boundary" ]; then
      matched=1
      break
    fi
  done
  if [ "$matched" -eq 0 ]; then
    offenders+=("$file")
  fi
done < <(git ls-files --cached --others --exclude-standard -- '*_test.go' | sort -u)

if [ "${#offenders[@]}" -gt 0 ]; then
  echo 'test files outside the test boundaries:'
  printf '  %s\n' "${offenders[@]}"
  echo 'test through apps/web/internal/services or apps/web/internal/api instead.'
  exit 1
fi
