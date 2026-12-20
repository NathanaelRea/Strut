#!/usr/bin/env bash
set -euo pipefail
git fetch --no-tags --depth=1 origin refs/heads/bench-data
if git cat-file -e "FETCH_HEAD:seeded/$GITHUB_SHA.json" 2>/dev/null; then
  echo "Already measured $GITHUB_SHA"
  echo "skip=true" >> "$GITHUB_OUTPUT"
else
  echo "seed=$((16#${GITHUB_SHA:0:12}))" >> "$GITHUB_OUTPUT"
fi
