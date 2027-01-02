#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
lscpu > results/cpu.txt
export BASE_SHA=868071ed5736ea788409f8c3462d4053f804cf8a
git diff --exit-code a333f8d95926f24dd14b25387bfc26636330e55d HEAD -- src
git worktree add --detach "$RUNNER_TEMP/base" "$BASE_SHA"
(cd "$RUNNER_TEMP/base" && uv run --locked python scripts/build_mojo_solver.py)
uv run python scripts/build_mojo_solver.py
uv run scripts/ci_benchmark.py seeded --suite history --seed 143749683477286 \
  --repeat 8 --confirm --replay-report history/report.json \
  --baseline "$RUNNER_TEMP/base/build/strut/strut" --candidate build/strut/strut --out-dir results
jq -e '(.cases | length) == 116 and all(.cases[]; .error == "")' results/report.json
cat results/report.md >> "$GITHUB_STEP_SUMMARY"
