# GPU backend

The default, `--backend cpu`, and `--backend auto` select the CPU. The experimental
`--backend gpu` accelerates symmetric sparse LDLᵀ. It needs at least 256 free
DOFs and `SparseSYM`, `SuperLU`, or `UmfPack` with a symmetric matrix.
An unsupported request fails with a backend error. On large models the GPU
can also evaluate Steel02 fiber sections during assembly. The CPU handles
the remaining elements, global assembly and triangular solves.

## Install the optional GPU toolchain

The Linux x86-64 wheel includes Strut's GPU source. CPU users can run the
standard installation without a compiler or GPU driver. For a supported AMD
GPU with a working HIP runtime and Linux VRAM counters, install the GPU extra
in the Python environment where you run Strut.

```bash
python -m pip install 'strut-fea[gpu]'
strut --check-gpu
strut model.tcl --backend gpu
STRUT_BACKEND=gpu python model.py
STRUT_BACKEND=gpu strut gui model.tcl
```

Set `STRUT_BACKEND` before importing `strut.opensees`. Explicit CLI options
override the environment. The interactive Tcl and Python engines accelerate
sparse factorization and keep Steel02 histories on the CPU for live queries.
The JSON solver can also run eligible Steel02 sweeps on the GPU.

The first GPU request compiles a shared library for the CPU and accelerator
detected by Mojo. The launcher checks that the installed solver can load it
and see a device before caching it under `~/.cache/strut/gpu`. Set
`STRUT_CACHE_DIR` to change the cache root. The CLI and Python API reuse that
library in the same environment. Changing the target, kernel sources, pinned
toolchain or wheel runtime invalidates the cache. A newer GPU must be
supported by the pinned compiler and installed drivers.

The packaged CLI runs GPU commands under the memory guard. A Python process
reserves the GPU lock and caps the MAX pool at import until the process
exits. Run the Python process under the guard as well for active RAM and
VRAM monitoring. The default job budget is 3 GiB including context overhead.
The standalone CLI archive does not include the Python build helper.

## Build from a checkout

```bash
uv sync --group gpu
uv run python scripts/build_mojo_solver.py --gpu
uv run python scripts/run_strut_case.py --input model.json --output out-gpu \
    --backend gpu --explain-backend
```

Mojo builds for the GPU it detects. Set `HIP_VISIBLE_DEVICES` or
`CUDA_VISIBLE_DEVICES` before building and running. On a workstation, always
use the GPU guard. The build's device check and `run_strut_case.py --backend gpu`
already do this. To run the solver directly, use
`uv run scripts/gpu_guard.py -- build/strut/strut_gpu model.json --backend gpu`.
Unguarded, MAX can reserve 90% of free VRAM and crash the desktop.

## How the work is split

For a large factor with independent branches, Strut selects a contiguous
prefix of complete subtrees for the GPU. The current estimate budgets up to
18% of the packed factorization work for that prefix, based on the Radeon
RX 9070 XT and Ryzen 7 9800X3D. The CPU works on independent branches while
the GPU factors its panels and transfers the result into the shared host
factor. When the transfer completes, CPU workers can process the ancestors.
Smaller factors and trees without a suitable split use the full GPU schedule.

`--explain-backend` counts factorizations that use the GPU, including hybrid
ones. Set `STRUT_VERBOSE=1` to see how many panels were assigned to the GPU.
Panel widths and heights vary, so panel count alone does not measure work.
The GPU computes row scales and updates in FP64. Concurrent additions can
change the last bits between runs.

Both backends can parallelize forward substitution. Independent subtrees
update their own rows. Each ancestor then gathers contributions in the
same column order as the serial solve. Large row ranges are split across
workers. Small problems and trees with a long serial dependency chain
keep the serial forward pass.

## Steel02 fiber sections

The GPU can evaluate large groups of displacement-based 3D beams with
linear or PDelta transformations. The CPU projects displacements into
section strains, then assembles other elements while the GPU computes
the section forces and tangent matrices. The frame sweep runs last so
that section results can transfer back while the CPU is busy. This can
change the last bits of sums at shared nodes.

The device holds committed history. Each trial starts from that history.
A rejected trial can be discarded without copying history back. On commit
the device replays the accepted deformations and updates history in place.

The batch must cover every instance of each selected section. It uses
the most common eligible padded width by fiber count, with 500,000 to
8 million total slots. Each slot uses 76 bytes of device history. Mixed
sections, element recorders, live sessions and unsupported loading or
stage changes keep fiber evaluation on the CPU. Set `STRUT_GPU_STEEL=0`
to disable this optimization while retaining GPU factorization. With
`STRUT_VERBOSE=1` the log reports the number of beams, section instances
and padded fiber slots actually offloaded.

## Verification

Run the [MegaTall benchmark](../benchmark/README.md#large-models) to time
both backends and compare all recorder outputs. The smaller check below
exercises repeated factorizations, invalid inputs and recovery on both full
GPU and hybrid schedules. The second check compares all nine section
response terms through strain reversals and rejected trials. Set `STRUT_GPU_GRAPH=0` to test direct launches.

```bash
HIP_VISIBLE_DEVICES=0 uv run scripts/gpu_guard.py -- uv run mojo \
    -D ASSERT=safe --fp-mode contract=off -I src/mojo \
    -I src/mojo/gpu_targets/device benchmark/gpu/check_ldlt.mojo
HIP_VISIBLE_DEVICES=0 uv run scripts/gpu_guard.py -- uv run mojo \
    -D ASSERT=safe --fp-mode contract=off -I src/mojo \
    -I src/mojo/gpu_targets/device benchmark/gpu/check_steel.mojo
```
