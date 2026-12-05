#!/usr/bin/env bash
set -euo pipefail

baseline=$1
title=$2
shift 2

status=0
uv run scripts/ci_benchmark.py compare \
  --baseline "$baseline" \
  --candidate build/strut/strut \
  --title "$title" \
  --markdown-out benchmark.md \
  --json-out benchmark.json \
  "$@" || status=$?

# PRs publish the report before a separate step enforces the exit code.
if [[ "${REPORT_EXIT_CODE:-0}" == 1 ]]; then
  echo "exit_code=$status" >> "$GITHUB_OUTPUT"
else
  exit "$status"
fi
