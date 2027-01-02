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
    local assembly=src/mojo/solver/assembly
    if [[ $name == truss || $name == both ]]; then
        git -C "$tree" restore --source=e317327f "$assembly/context.mojo"
    fi
    if [[ $name == frame || $name == both ]]; then
        git -C "$tree" restore --source=e317327f "$assembly/frame3d_scratch.mojo"
    fi
    if [[ $name == separate-residual ]]; then
        sed -i '/^def _newmark_residual_paired_rows(/i @inline(.never)' \
            "$tree/src/mojo/solver/run_case/analysis/transient_linear.mojo"
    fi
    git -C "$tree" diff > "results/$name.patch"
    test -s "results/$name.patch"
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

# Reuse the exact binaries from the previous 8573C isolation run.
base=f014825e
head=e317327f
echo "e8578fb5020ada7046ca15e23e0fa07ec3706e8a22649a99586320b6d7291fcf  previous/$base" | sha256sum -c -
echo "125ebf6abda065678e99e8de766d6787c61bb938416624fb4eaed74007f0cb7a  previous/$head" | sha256sum -c -
install "previous/$base" "results/$base"
install "previous/$head" "results/$head"
compare "$base" "$head"
for name in truss frame both; do
    build "$base" "$name"
    compare "$base" "$name"
    compare "$name" "$head"
done
build "$head" separate-residual
compare "$base" separate-residual
compare "$head" separate-residual
