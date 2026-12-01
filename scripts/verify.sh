#!/usr/bin/env bash
set -eu

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

strict=0
pytest_args=()
for arg in "$@"; do
  if [ "$arg" = "--strict" ]; then
    strict=1
  else
    pytest_args+=("$arg")
  fi
done

branch="$(git rev-parse --abbrev-ref HEAD)"
commit="$(git rev-parse --short HEAD)"
echo "git branch: $branch"
echo "git commit: $commit"

if [ -n "${FOLLOW_ASSETS:-}" ]; then
  echo "FOLLOW_ASSETS: $FOLLOW_ASSETS"
else
  echo "FOLLOW_ASSETS: 未設定"
fi

if [ "$strict" -eq 1 ]; then
  echo "mode: strict (FOLLOW_STRICT=1)"
  export FOLLOW_STRICT=1
fi

python3 -m pytest -rs "${pytest_args[@]}"
