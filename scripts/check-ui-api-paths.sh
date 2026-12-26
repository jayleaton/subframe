#!/usr/bin/env bash
# Fails if apps/web/ui references /api/ paths directly.
set -euo pipefail
cd "$(dirname "$0")/.."

apiPrefix=/api/

dirs=("$@")
[ "${#dirs[@]}" -gt 0 ] || dirs=(apps/web/ui)
existing=()
for dir in "${dirs[@]}"; do
  [ -d "$dir" ] && existing+=("$dir")
done
[ "${#existing[@]}" -gt 0 ] || exit 0

if hits=$(grep -rnF "$apiPrefix" "${existing[@]}" \
  --include='*.templ' --include='*.go' --include='*.js' --include='*.css' --include='*.html' \
  --exclude-dir=cmd); then
  echo "$hits"
  echo "UI renders or serves an API path ($apiPrefix): post to a UI action route that calls apiclient.Client instead."
  exit 1
fi
