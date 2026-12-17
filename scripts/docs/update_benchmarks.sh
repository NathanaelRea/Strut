#!/usr/bin/env bash
# Refresh the published wall-time comparisons from completed benchmark runs.
set -euo pipefail
cd "$(dirname "$0")/../.."

results=(
    --results benchmark/results-validation/summary.json
    --large-results benchmark/results-megatall-40steps/summary.json
    --large-results benchmark/results-synthetic/summary.json
    --umfpack-results benchmark/results-umfpack/summary.json
    --umfpack-8-results benchmark/results-umfpack-8/summary.json
    --hybrid-times benchmark/results-megatall-40steps/hybrid-times.json
)
uv run scripts/docs/plot_readme_benchmark.py "${results[@]}"
uv run scripts/plot_markdown_benchmarks.py "${results[@]}" \
    --output docs/benchmark-opensees-examples.md
uv run scripts/docs/plot_engine_examples.py --megatall-only
