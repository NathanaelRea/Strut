#!/usr/bin/env bash
set -euo pipefail

base_checkout=$1
options=()
if ! git -C "$base_checkout" grep -q STRUT_TRANSIENT_WARMUP_STEPS -- src/mojo; then
  options+=(--legacy-baseline)
fi

status=0
uv run scripts/ci_benchmark.py seeded \
  --seed "$PR_NUMBER" --adaptive --repeat 8 \
  --baseline "$base_checkout/build/strut/strut" \
  --candidate build/strut/strut \
  --out-dir benchmark-seeded \
  "${options[@]}" || status=$?

if [[ -f benchmark-seeded/report.md ]]; then
  echo >> benchmark.md
  cat benchmark-seeded/report.md >> benchmark.md
fi
extra=0
timeout -k 5 60 .github/scripts/benchmark/extra_seeded.sh "$base_checkout" "${options[@]}" || extra=$?
for file in benchmark-seeded/controls/report.md benchmark-seeded/{,controls/}history/report.md; do
  if [[ -f "$file" ]]; then
    echo >> benchmark.md
    if [[ "$file" == */history/* ]]; then
      echo "#### Historical comparison against \`${ANCHOR_SHA:0:12}\`" >> benchmark.md
      sed '1d;s/Base µs/Anchor µs/g;s/Base iter/Anchor iter/g' "$file" >> benchmark.md
    else
      cat "$file" >> benchmark.md
    fi
  fi
done
if [[ $extra == 124 ]]; then
  echo "Additional seeded comparisons reached the 60 second budget. See artifacts for completed suites." >> benchmark.md
elif [[ $extra != 0 ]]; then
  status=$extra
fi
echo "exit_code=$status" >> "$GITHUB_OUTPUT"
