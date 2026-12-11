#!/usr/bin/env bash
set -euo pipefail

launcher="$(command -v mpiexec)"
mpi_lib="$(dirname "$launcher")/../lib"
export LD_LIBRARY_PATH="$mpi_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export STRUT_OPENSEESPY_MPI_LAUNCHER="$launcher"
# Some hosted runners expose an InfiniBand device that UCX cannot open, which aborts MPI_Init.
export UCX_TLS="${UCX_TLS:-tcp,sm,self}"

exec python -m pytest -q tests/validation/test_openseespy_parity.py -k source_python_mpi
