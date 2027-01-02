#!/usr/bin/env bash
set -euo pipefail

input=history/inputs/control_shell_104/input.json
echo "7669edafe83b33591b465c1e0f6d5fe6e40baaf50cff99a2fbfbc6d08279ac6f  $input" | sha256sum -c -
mkdir -p results
lscpu > results/cpu.txt
git fetch --no-tags origin refs/pull/151/head
test "$(git rev-parse FETCH_HEAD)" = 9d1eefb063917593a0c4f31fc61dd2a035c5c3de
git diff --exit-code a01ad6cf FETCH_HEAD
runtime=$(uv run python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/modular/lib")')
export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

build() {
    local ref=$1 name=$2
    local tree="$RUNNER_TEMP/source-$name"
    git worktree add --detach "$tree" "$ref"
    if [[ $name == fields-only ]]; then
        # Add just the two new members and their initializers from f014825e.
        local file=src/mojo/solver/run_case/analysis/transient_sparse.mojo
        sed -i '/^    var mass_entry_rayleigh:/a\    var compact_columns: List[UInt32]\n    var effective_source: List[UInt32]
          /^        self.mass_entry_rayleigh = \[\]/a\        self.compact_columns = []\n        self.effective_source = []' "$tree/$file"
        git -C "$tree" diff > results/fields-only.patch
    fi
    (cd "$tree" && uv run --locked python scripts/build_mojo_solver.py)
    cp "$tree/build/strut/strut" "results/$name"
    git worktree remove --force "$tree"
}

compare() {
    local base=$1 candidate=$2
    local out="results/$base-vs-$candidate"
    uv run scripts/simulate.py --input "$input" --threads 1 --warmup 10 \
        --baseline "results/$base" --candidate "results/$candidate" --output "$out" \
        | tee "$out.log"
    echo "- $base to $candidate $(tail -1 "$out.log")" >> "$GITHUB_STEP_SUMMARY"
}

# The first and last commits only change documentation and research data.
base=fc4f90b8
build "$base" "$base"
previous=$base
for ref in 20bd40be abb55634 f014825e e317327f; do
    build "$ref" "$ref"
    compare "$previous" "$ref"
    if [[ $previous != "$base" ]]; then compare "$base" "$ref"; fi
    previous=$ref
done
# Test whether the added sparse matrix fields alone change linear step times.
build abb55634 fields-only
compare abb55634 fields-only
compare fields-only f014825e
