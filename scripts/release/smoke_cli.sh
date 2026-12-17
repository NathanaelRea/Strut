#!/bin/sh
set -eu

launcher=$(realpath -s -- "$1")
repo=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cd "$work"
cp "$repo/tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/truss1.tcl" Example1.tcl
sed 's/^numberer RCM$/numberer AMD/' Example1.tcl > amd.tcl
grep -qx 'numberer AMD' amd.tcl

run_strut() {
    env -i PATH="${launcher%/*}:/usr/bin:/bin" "${launcher##*/}" "$@"
}

# Exercise the Mojo thread pool through the shared library entry point.
env -i PATH=/usr/bin:/bin STRUT_THREADS=2 "$launcher" --calibrate-cpu-shells > timings.txt
grep -q "^dispatch 2 " timings.txt
run_strut Example1.tcl --output example
run_strut amd.tcl --output amd
for result in example/Node.out amd/Node.out; do
    awk 'NF { tip = $NF } END { exit !(tip < -0.70 && tip > -0.71) }' "$result"
done
run_strut "$repo/tests/fixtures/strut_parity_geo/asd_coupled_hinge.tcl" --output hinge
test "$(wc -l < hinge/disp.out)" -eq 80
printf 'CLI solved the truss, AMD-numbered truss, and hinge models\n'
