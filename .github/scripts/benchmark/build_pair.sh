#!/usr/bin/env bash
set -euo pipefail

other_worktree=$1
current_label=$2
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT

# Each checkout has its own Actions cache. Disable the secondary shared
# solver cache so these builds use separate output and cache directories.
export STRUT_BUILD_CACHE=0

(
    cd "$other_worktree"
    uv sync --locked --managed-python
    uv run python scripts/build_mojo_solver.py
) >"$logs/other" 2>&1 &
other_pid=$!

uv run python scripts/build_mojo_solver.py >"$logs/current" 2>&1 &
current_pid=$!

status=0
if ! wait "$other_pid"; then
    echo "::error::Solver build failed in $other_worktree"
    status=1
fi
if ! wait "$current_pid"; then
    echo "::error::$current_label solver build failed"
    status=1
fi

echo "::group::Solver build in $other_worktree"
cat "$logs/other"
echo "::endgroup::"
echo "::group::$current_label solver build"
cat "$logs/current"
echo "::endgroup::"
exit "$status"
