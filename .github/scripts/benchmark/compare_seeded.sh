#!/usr/bin/env bash
set -euo pipefail

base_checkout=$1
options=()
if ! git -C "$base_checkout" grep -q STRUT_TRANSIENT_WARMUP_STEPS -- src/mojo; then
  options+=(--legacy-baseline)
fi

common=(
  --seed "$PR_NUMBER" --adaptive --repeat 8
  --baseline "$base_checkout/build/strut/strut"
  --candidate build/strut/strut
  "${options[@]}"
)
status=0
uv run scripts/ci_benchmark.py seeded "${common[@]}" --out-dir benchmark-seeded || status=$?

controls=0
timeout -k 5 60 uv run scripts/ci_benchmark.py seeded "${common[@]}" \
  --suite controls --out-dir benchmark-seeded/controls || controls=$?

for file in benchmark-seeded/report.md benchmark-seeded/controls/report.md; do
  if [[ -f "$file" ]]; then
    echo >> benchmark.md
    cat "$file" >> benchmark.md
  fi
done
if [[ $controls == 124 ]]; then
  echo "Seeded controls reached the 60 second budget. See artifacts for completed results." >> benchmark.md
elif [[ $controls != 0 ]]; then
  status=$controls
fi
echo "exit_code=$status" >> "$GITHUB_OUTPUT"
