#!/usr/bin/env bash
set -euo pipefail

input=history/inputs/control_shell_104/input.json
echo "7669edafe83b33591b465c1e0f6d5fe6e40baaf50cff99a2fbfbc6d08279ac6f  $input" | sha256sum -c -
# Cached binaries can reference a temporary checkout removed after a midpoint.
runtime=$(uv run python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/modular/lib")')
export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p results
lscpu > results/cpu.txt
uv run scripts/simulate.py --input "$input" --threads 1 --warmup 10 \
  --bisect --good 3ec741f9ab091e10a7f9015bc9d250e91c3ab305 \
  --bad 82bd54d1fb26b6492214f3cf9f87181cbb4fc092 --output results \
  2>&1 | tee results/bisect.log
