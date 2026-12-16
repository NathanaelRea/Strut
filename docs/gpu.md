# GPU backend

The default, `--backend cpu`, and `--backend auto` select the CPU. The experimental
`--backend gpu` accelerates symmetric sparse LDLᵀ. It needs at least 256 free
DOFs and `SparseSYM`, `SuperLU`, or `UmfPack` with a symmetric matrix.
An unsupported request fails with a backend error. On large models the GPU
can also evaluate beam fibers and layered ShellMITC4 sections during assembly. The CPU handles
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
sparse factorization and keep material histories on the CPU for live queries.
The JSON solver can also run eligible fiber sweeps on the GPU.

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

## Beam fiber sections

The GPU can evaluate large groups of displacement-based 3D beams with
linear or PDelta transformations. The CPU projects displacements into
section strains, then assembles other elements while the GPU computes
the section forces and tangent matrices. The frame sweep runs last so
that section results can transfer back while the CPU is busy. This can
change the last bits of sums at shared nodes.

A section can contain multiple Steel02, Concrete01 and Concrete02 definitions.
The planner batches sections with the same ordered group widths. It projects
each beam once, launches one sweep per material group and adds the nine
response terms in the same order as the CPU. A section stays on one backend
for the entire analysis. Every instance of a selected section must be covered.
Other material types, element recorders, live sessions and unsupported loads
or stage changes keep affected work on the CPU.

The device holds committed history and replays the accepted deformation on
commit. Concrete02 also retains the last trial stress and tangent for a
near-zero strain increment. Rejecting a trial restores the committed response
for that branch. History takes 76 bytes per padded Steel02 slot and 48 per
concrete slot, plus 32 bytes per Concrete02 instance.

With the GPU backend selected, `STRUT_GPU_FIBERS` controls placement.

- `auto` (default) selects large batches and considers the number of sweeps.
- `steel` limits offload to single-group Steel02 batches without applying the performance threshold.
- `all` bypasses the performance threshold for testing.
- `off` keeps fibers on the CPU while retaining GPU factorization.
  The older `STRUT_GPU_STEEL=0` also disables all fiber offload.

## First-use calibration

Installation requires no access to a GPU. With `auto`, the first GPU command
prints a notice to standard error before compiling the plugin and another
before calibrating. Both steps run automatically without prompting. Later
commands reuse both caches silently while the configuration stays the same.
Set `STRUT_THREADS` before launching Strut or importing the Python API.
Run `strut --check-gpu` with that setting to complete setup ahead of a job.

The checkout's JSON runner and MegaTall benchmark apply the same calibration
policy to a directly compiled GPU solver. The benchmark prepares the GPU
once before any CPU or GPU samples and reports setup time and cache status
separately under `gpu_setup` in `summary.json`.

For each beam material the installed solver compares 48-fiber sections at five sizes
from about 250,000 to 4 million slots. It times eight trial and commit cycles
after three warmups, including transfers, and checks all nine response terms
against the CPU. For shells, it checks 33 response terms at four sizes from
16,384 to 131,072 Gauss points. Each beam material must achieve at least 1.10× CPU throughput at the
selected size and every larger sample. Shells require 1.50× because the
standalone test excludes projection and assembly overhead. A family with no such size stays on
the CPU. A calibration error keeps material work on the CPU for that run, leaves
GPU factorization available and retries on the next launch.

A `calibration-*.json` file beside the plugin contains the timings and
minimum slot counts. A new plugin, solver binary, CPU model, GPU configuration,
CPU affinity or `STRUT_THREADS` setting gets a separate calibration. To repeat
a noisy measurement, remove its JSON file and run `strut --check-gpu` again
on an idle machine. The source runners keep their cache under
`gpu/direct` and key it on the compiled solver. The bare native binary
does not run the Python calibration helper. Without calibration, including
with `STRUT_GPU_CALIBRATE=0`, automatic placement keeps materials on the CPU.
Explicit `steel`, `all` and `off` modes also skip calibration.

Each family is tested against its average slots per launch. At least one
family must qualify. Where another batch already overlaps assembly, the
planner compares measured GPU trial time against CPU trial plus commit time
for Steel02 because the queued GPU commit can overlap other work. A family
that never won a full trial and commit keeps its entire section on the CPU.

All modes respect the shared 8 million padded slot cap and the eligibility
checks. Set `STRUT_VERBOSE=1` to see the instances, beams, padded slots and
material groups for each selected batch.

## Experimental worker and partition calibration

The [MegaTall calibration experiments](../benchmark/README.md#calibration-experiments)
used a local solver build. The following describes that prototype. The
implementation on this branch still calibrates material placement and uses
the 18% GPU work budget described above.

With `STRUT_THREADS` unset, Strut tests worker counts based on physical cores,
SMT siblings, process affinity and Linux cgroup v2 CPU quotas. An explicit
`STRUT_THREADS=N` or GUI worker count fixes the number of workers. Set it before
launching Strut or importing the Python API. CPU-only jobs keep their existing
performance-core default.

Machine calibration uses five synthetic sparse matrices. These reproduce
connectivity patterns and exercise the linear solver. They do not simulate
nonlinear elements or run complete structural analyses.

| Proxy | Grid | DOFs per node | Floor diaphragms |
| --- | --- | ---: | --- |
| Tall frame | 9 × 9 × 60 | 6 | Yes |
| Wide frame | 14 × 14 × 15 | 6 | Yes |
| Thin shell | 144 × 112 × 1 | 6 | No |
| Solid | 24 × 20 × 20 | 3 | No |
| Long bridge | 10 × 7 × 180 | 6 | No |

Strut tests 0.75, 1, 1.25, 1.5, 1.75 and 2 times the physical core count,
rounded and capped at the available logical CPUs and quota. For each team
it measures CPU factorization and triangular solves on every matrix, plus
memory bandwidth copying 128 MiB between two buffers. Each matrix uses
two warmups, five timed cycles and a residual check. The bandwidth test
uses one warmup and five timed copies. Each of the six median throughputs
is divided by the best observed for that workload. Strut chooses the
smallest team within 2% of the best geometric mean of those relative rates.

That team runs the hybrid probes for each matrix, including transfers
and synchronization. An unavailable split uses the CPU timing for scoring.
The initial GPU budget minimizes the worst relative slowdown across the
five shapes. Material calibration and assembly use the machine team.
An explicit single worker skips hybrid scheduling.

**Model-specific factorization.** On the first factorization of an eligible
tree, Strut maps the four budgets to whole subtrees. It rejects cuts that
split a CPU task or leave no independent CPU work. There is no separate
minimum GPU subtree size in FLOPs. The CPU scheduler still groups small
leaves into tasks. Strut tests each distinct hybrid cut and CPU-only
factorization with the selected worker count and its nearest lower and
higher candidates, when available. An explicit worker count stays fixed.
A full GPU plan needs only one trial team.

For each combination Strut warms the plan and times three numeric
factorizations of the same assembled matrix, including row scaling, transfers
and CPU completion. Trials do not advance the model or write recorder
output. The fastest median among successful plans with consistent negative
pivot counts wins. The CPU option requires a successful device reference.
The requested factorization runs afresh with the winning plan.

The launcher saves the winning panel and factor worker counts in a `tree-*.cut` file beside
the calibration JSON. The key covers the machine configuration, solver,
candidate workers, ordered panel structure and work estimates. The solver
validates the cached cut against the current graph before reuse. Set
`STRUT_VERBOSE=1` to see cold trial times and the selected panel and worker counts.
Remove the corresponding cut file to repeat a model sweep.
`strut --check-gpu` prepares the machine cache. The actual matrix
is available only when the model runs.

The checkout's JSON runner and MegaTall benchmark apply the same calibration
policy to a directly compiled GPU solver. MegaTall runs a separate model
warmup before timing either backend. It uses the same base worker count for
both, allows the GPU backend to tune factor workers, reports machine setup and model warmup separately under `gpu_setup`
in `summary.json`, and rejects samples that unexpectedly recalibrate.

The prototype records CPU-selected factorizations separately in
`calibrated_cpu_factorizations`. A CPU choice leaves GPU material evaluation
available. In the prototype GUI, clearing **Solver threads** restores automatic
selection. The run log shows the base worker count and initial GPU budget.

## Layered shell sections

The installed GPU backend can also run a complete sweep of fixed-frame
ShellMITC4 elements with ConcreteS layers and axis-aligned Steel02 rebar.
The host projects six membrane and curvature strains per Gauss point. The GPU
returns six force and moment resultants and 27 tangent terms. The CPU adds
the elastic and drilling contributions and assembles the global matrix.

With `STRUT_GPU_SHELLS=auto` (default), the sweep must reach its
calibrated crossover in Gauss points. Smaller standalone wins can
disappear when beam and shell work share the GPU. With no calibration,
shells stay on the CPU. Set `STRUT_GPU_SHELLS=0` to turn off shell offload
or `STRUT_GPU_SHELLS=1` to bypass the performance threshold for a comparison.
Eligibility checks still apply. A mixed set of shell types, inclined bars,
thermal layers, unsupported loads or stages, live queries, element recorders
or a shell workspace over 384 MiB keep the sweep on the CPU.

Principal directions use normalized stress components on device. The host
uses trigonometric functions. Rounding can differ, especially near cracking.
See the [shell crossover benchmark](../benchmark/gpu/shells/README.md).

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
