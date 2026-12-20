#!/usr/bin/env bash
set -euo pipefail
# Follow first-parent history so a squash merge and a regular merge both work.
sha=$(git log --first-parent --reverse --format=%H --diff-filter=A "$BASE" -- src/mojo/solver/run_case/analysis/transient_window.mojo | sed -n '1p')
echo "sha=$sha" >> "$GITHUB_OUTPUT"
if [[ -n "$sha" ]]; then
  git worktree add --detach .seed-anchor "$sha"
  echo "cpu=$(uv run scripts/ci_benchmark.py cpu-fingerprint)" >> "$GITHUB_OUTPUT"
fi
