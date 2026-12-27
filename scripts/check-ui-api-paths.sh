#!/usr/bin/env bash
# Fails if apps/web/ui or packages/uikit references /api/ paths or APIRoutes directly.
set -euo pipefail
cd "$(dirname "$0")/.."

apiPattern='(/api/|["'\''`]/api["'\''`]|\bAPIRoutes\b)'

dirs=("$@")
[ "${#dirs[@]}" -gt 0 ] || dirs=(apps/web/ui packages/uikit)
existing=()
for dir in "${dirs[@]}"; do
  [ -d "$dir" ] && existing+=("$dir")
done
[ "${#existing[@]}" -gt 0 ] || exit 0

if hits=$(grep -rnE "$apiPattern" "${existing[@]}" \
  --include='*.templ' --include='*.go' --include='*.js' --include='*.css' --include='*.html' \
  --exclude-dir=cmd); then
  echo "$hits"
  echo "UI renders or references an API path (/api/): post to a UI action route that calls apiclient.Client instead."
  exit 1
fi
