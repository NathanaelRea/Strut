#!/usr/bin/env bash
set -euo pipefail

echo "main_sha=$(git rev-parse HEAD)" >> "$GITHUB_OUTPUT"
if git ls-remote --exit-code --heads origin bench-data; then
  git fetch origin refs/heads/bench-data:refs/remotes/origin/bench-data
  git show origin/bench-data:history.jsonl > history.jsonl
  if jq -es --arg sha "$(git rev-parse HEAD)" 'any(.[]; .main_sha == $sha)' history.jsonl >/dev/null; then
    echo "recorded=true" >> "$GITHUB_OUTPUT"
  fi
  rm history.jsonl
else
  status=$?
  if [[ "$status" != 2 ]]; then exit "$status"; fi
fi
