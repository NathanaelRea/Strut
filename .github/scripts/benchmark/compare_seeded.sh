#!/usr/bin/env bash
set -euo pipefail

base_checkout=$1
options=()
if ! git -C "$base_checkout" grep -q STRUT_TRANSIENT_WARMUP_STEPS -- src/mojo; then
  options+=(--legacy-baseline)
fi

status=0
uv run scripts/ci_benchmark.py seeded \
  --seed "$PR_NUMBER" \
  --baseline "$base_checkout/build/strut/strut" \
  --candidate build/strut/strut \
  --out-dir benchmark-seeded \
  "${options[@]}" || status=$?

if [[ -f benchmark-seeded/report.md ]]; then
  echo >> benchmark.md
  cat benchmark-seeded/report.md >> benchmark.md
fi
echo "exit_code=$status" >> "$GITHUB_OUTPUT"
