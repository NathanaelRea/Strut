#!/usr/bin/env bash
set -euo pipefail
common=(--seed "$PR_NUMBER" --candidate build/strut/strut --adaptive --repeat 8)
uv run scripts/ci_benchmark.py seeded "${common[@]}" --suite controls --baseline "$1/build/strut/strut" \
  --out-dir benchmark-seeded/controls "${@:2}"
if [[ -n "${ANCHOR_SHA:-}" ]]; then
  for suite in pr controls; do
    path=benchmark-seeded
    if [[ "$suite" == controls ]]; then path+=/controls; fi
    BASE_SHA=$ANCHOR_SHA uv run scripts/ci_benchmark.py seeded "${common[@]}" --suite "$suite" \
      --baseline .seed-anchor/build/strut/strut --replay-report "$path/report.json" --out-dir "$path/history" || {
        # A corrected response can legitimately differ from the old anchor.
        # Keep PR-vs-base parity blocking and surface incompatible historical cases.
        test -s "$path/history/report.json" || exit 1
        echo "::warning::Some historical inputs could not be compared. See the seeded report."
      }
  done
fi
