# GPU backend

The default, `--backend cpu`, and `--backend auto` select the CPU. The experimental
`--backend gpu` accelerates symmetric sparse LDLᵀ. It needs at least 256 free
DOFs and `SparseSYM`, `SuperLU`, or `UmfPack` with a symmetric matrix.
An unsupported request fails with a backend error. On large models the GPU
can also evaluate beam fibers and layered ShellMITC4 sections during assembly. The CPU handles
the remaining elements, global assembly and triangular solves.

## Install the optional GPU toolchain

The Linux x86-64 wheel includes Strut's GPU source. The standard installation provides the CPU compiler. GPU runs use the bundled host and a separately compiled plugin. For a supported AMD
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

Strut makes two separate decisions. Material calibration determines which
section responses to compute on the GPU. [Worker and partition calibration](#worker-and-partition-calibration)
chooses how to factor the assembled matrix. A model can use GPU materials
even when CPU factorization wins.

### One earthquake step

This example shows one Newmark iteration with GPU materials and a hybrid
LDLᵀ factorization. Both devices work on the **same trial state**. The
arrows show data dependencies, not measured durations.

```mermaid
sequenceDiagram
    participant CPU as CPU workers
    participant GPU as GPU
    CPU->>CPU: Predict motion and project section strains
    CPU->>GPU: Eligible beam and shell strains
    par Trial assembly
        GPU->>GPU: Evaluate materials and sum section responses
    and
        CPU->>CPU: Assemble other elements
    end
    GPU-->>CPU: Section forces, moments and tangents
    CPU->>CPU: Assemble effective stiffness A and residual r
    CPU->>GPU: All sparse values of A
    GPU-->>CPU: Row scales for pivot checks
    par Numeric factorization
        GPU->>GPU: Factor selected subtrees
        GPU-->>CPU: Packed factor columns and status
    and
        CPU->>CPU: Factor independent branches
    end
    CPU->>CPU: Finish shared ancestors as their children complete
    CPU->>CPU: Solve for the correction and test convergence
    alt Converged
        CPU->>CPU: Commit state and advance time
    else Another iteration needed
        CPU->>CPU: Update the trial state at the same time
    end
```

The row scales must arrive before CPU factorization starts. The return
copy of the factor can overlap CPU work. The calling thread waits for that
copy while workers write other columns of the same host buffer. The
residual and the forward, diagonal and backward solves stay on the CPU.

### Which subtrees can run together?

A panel groups columns of the reordered matrix. A parent needs its
children's contributions before it can factor its own columns. Strut
estimates each panel's work from its dimensions and incoming updates,
then sums those estimates up the elimination tree.

```mermaid
flowchart BT
    subgraph device["GPU · contiguous prefix"]
        A["Panel A"] --> G["Panel G"]
        B["Panel B"] --> G
    end
    subgraph host["CPU"]
        C["Branch C"] --> P["Parent P"]
        P --> R["Root"]
        Q["Branch Q"] --> R
    end
    G -->|Copy A, B and G together| P
```

In this example the GPU can finish A, B and G without CPU input. After
the copy succeeds, the caller marks G complete. If C has finished, a
worker can start P immediately, even while Q is running. Only the root
needs both P and Q. Packing the GPU columns together lets Strut return
them in one transfer.

For each candidate work budget, Strut scans panels in storage order.
Among prefixes within budget it prefers the one ending at the largest
subtree by estimated work. The whole prefix goes to the GPU, so it may
contain several complete subtrees. **18% is one of four trial budgets.**
The [MegaTall sweep](../benchmark/README.md#calibration-experiments) shows
how four budgets produced three distinct cuts. The fastest cut depends
on the matrix and worker count.

The design draws on [concurrent CPU–GPU sparse LDLᵀ factorization](https://doi.org/10.1016/j.jocs.2024.102312)
for scheduling independent work and [GPU Accelerated Sparse Cholesky Factorization](https://doi.org/10.1109/SCW63240.2024.00098)
for dense updates inside sparse factorization. Strut measures its own
candidate cuts and worker counts on the model's first matrix.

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
CPU affinity, `STRUT_THREADS` setting, or 64 MiB class of the guarded device pool
gets a separate calibration. To repeat
a noisy measurement, remove its JSON file and run `strut --check-gpu` again
on an idle machine. The source runners keep their cache under
`gpu/direct` and key it on the compiled solver. The bare native binary
does not run the Python calibration helper. Without calibration, including
with `STRUT_GPU_CALIBRATE=0`, automatic placement keeps materials on the CPU.
Explicit `steel`, `all` and `off` fiber modes also skip calibration.
Skipping calibration bypasses the model sweep too. For a large parallel
factor (at least a billion estimated operations), the uncalibrated planner
treats the GPU as one extra worker and tries a work budget of
`max(1, floor(100 / (workers + 1)))` percent. Smaller factors and trees
without a valid cut use full GPU factorization on this path.

Each family is tested against its average slots per launch. At least one
family must qualify. Where another batch already overlaps assembly, the
planner compares measured GPU trial time against CPU trial plus commit time
for Steel02 because the queued GPU commit can overlap other work. A family
that never won a full trial and commit keeps its entire section on the CPU.

All modes respect the fiber memory budget and the eligibility checks. Set `STRUT_VERBOSE=1` to see the instances, beams, padded slots and
material groups for each selected batch.

<a id="experimental-worker-and-partition-calibration"></a>

## Worker and partition calibration

The GPU launcher runs worker and partition calibration as part of first-use
calibration in `auto` mode. The machine cache stores a base CPU worker count,
an initial GPU work budget and the material crossovers. The solver uses a
separate cache for factorization plans measured on actual elimination trees.

```mermaid
flowchart TD
    A["GPU launch in auto mode"] --> B{"Machine cache hit?"}
    B -->|No| C["Measure CPU teams, hybrid budgets and material crossovers"]
    B -->|Yes| D["Load machine settings"]
    C --> E{"Eligible tree?"}
    D --> E
    E -->|Yes| H{"Valid tree cache entry?"}
    E -->|No| I["Use the standard factorization schedule"]
    H -->|No| F["Time factorization plans on the assembled matrix"]
    F --> G["Use the selected plan"]
    H -->|Yes| G
```

**Machine calibration.** With `STRUT_THREADS` unset, Strut derives candidate
worker counts from the physical cores and SMT siblings visible in the process
affinity mask. It tests 0.75, 1, 1.25, 1.5, 1.75 and 2 times that core count,
rounded and capped by the available logical CPUs and any tighter Linux cgroup
v1 or v2 CPU quota. Set `STRUT_THREADS=N` before launching Strut or importing the
Python API to test a single worker count. CPU-only jobs use the [detected worker limit](../src/mojo/tuning/README.md#cpu-defaults-and-optional-calibration) by default.

The worker probes use five synthetic sparse lattices that reproduce different
connectivity patterns.

| Proxy | Grid | DOFs per node | Floor diaphragms |
| --- | --- | ---: | --- |
| Tall frame | 9 × 9 × 60 | 6 | Yes |
| Wide frame | 14 × 14 × 15 | 6 | Yes |
| Thin shell | 144 × 112 × 1 | 6 | No |
| Solid | 24 × 20 × 20 | 3 | No |
| Long bridge | 10 × 7 × 180 | 6 | No |

Each candidate team factors and solves all five systems with two warmups,
five timed cycles and a residual check per system. It also copies 128 MiB
between two buffers with one warmup and five timed copies. Strut divides each
median throughput by the best observed for that workload, takes the geometric
mean of the six relative rates, and chooses the smallest team within a factor
of 1.02 of the highest score.

The selected team tests GPU budgets of 10%, 18%, 30% and 45% of the estimated
factorization work on each lattice. The probes include transfers,
synchronization and triangular solves. If a budget yields no valid hybrid
split on a lattice, Strut scores it using that lattice's CPU timing. The
initial budget is tried first on the model tree. It minimizes the worst slowdown relative to the fastest tested
budget on each lattice. Material calibration and assembly use the base
worker count. A base count of one skips hybrid probes and per-tree tuning.

**Tree calibration.** During symbolic analysis of an eligible model, Strut
maps the four budgets to contiguous prefixes of complete subtrees. A valid
cut leaves independent CPU work and keeps each coarsened CPU task intact.
The solver considers each distinct valid hybrid cut and a CPU-only plan.
If no hybrid cut is valid, it compares full GPU and CPU-only plans. The
candidate factor worker counts include the base count and the measured teams
from two workers up to twice the base count. The tree sweep can find a team
that fares better with the actual GPU split. An explicit
`STRUT_THREADS` fixes the candidate count. The full GPU plan uses the base
count.

For a tree without a valid cached plan, the first numeric factorization warms
each candidate and times three numeric factorizations of the same assembled
matrix, including row scaling, transfers and CPU completion. Strut chooses
the fastest median among successful plans with consistent negative pivot
counts. The CPU-only plan is eligible after a device plan succeeds. The solver
then factors the matrix again with the winning plan. Trial factors leave model
state and recorder output untouched.

Set `STRUT_GPU_STAGED_CALIBRATION=1` to try a shorter search on a new
tree. It requires a legal hybrid cut, multiple worker counts and more
than four cut and worker combinations. The default remains exhaustive.

1. Warm and time each cut once with the base worker count, including CPU.
2. Confirm the two fastest cuts with a warmup and three timed factors each.
3. On the cut with the faster median, warm and time each other worker count
   once. Confirm the fastest challenger with a warmup and three timed factors.
   Switch workers only if its median beats the confirmed base median.

Four cuts and three worker counts take 24 trial factors instead of 48
when all trials succeed. A failed trial or inconsistent negative pivot
count restarts the exhaustive search. The staged search can miss a cut
that performs better with a different worker count. Compare both cold
and cached runs before relying on it for long analyses. Staged plans use
separate `*-staged-v1.cut` files. Machine calibration is unchanged.

The solver saves the winning GPU panel count and factor worker count in a
`tree-*.cut` file beside the machine calibration JSON. The key covers the
machine configuration, solver, candidate workers, ordered panel structure and
work estimates. The solver checks the saved choice against the current tree's
eligible cuts and worker counts before reuse. Set `STRUT_VERBOSE=1` to see
trial timings and the selected panel and worker counts. Remove the matching
cut file to repeat the model sweep. `strut --check-gpu` prepares the machine
cache, and the model run supplies the assembled matrix for any new tree trials.

The checkout's JSON runner and MegaTall benchmark use the same calibration
policy. When tree calibration is enabled, MegaTall runs a model warmup before
timing either backend. Both backends use the same base worker count, and the
GPU backend can tune its factor worker count independently. The benchmark
reports machine setup and model warmup separately under `gpu_setup` in
`summary.json` and rejects timed samples that recalibrate the tree.

The runtime metrics count CPU-only factorizations selected by calibration in
`calibrated_cpu_factorizations`. Those runs can still evaluate materials on the
GPU. The [MegaTall calibration experiments](../benchmark/README.md#calibration-experiments)
show the measurements from the original local builds.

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
or a workspace outside the shell memory budget keep the sweep on the CPU.

Shell and fiber plans each receive up to one quarter of the configured MAX
pool, leaving half for factorization and allocation overhead. Shell estimates
include the padded layer history and tables. Fiber estimates include all
resident batches and their padded slot histories, material tables and
per-instance buffers. Without a configured pool, the fallback limits are
384 MiB of shell workspace and 8 million padded fiber slots. Standalone
calibration skips samples that exceed its device budget.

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
    -D ASSERT=safe --fp-mode contract=off -I "$(uv run scripts/mojo_target.py)" -I src/mojo \
    -I src/mojo/gpu_targets/device benchmark/gpu/check_ldlt.mojo
HIP_VISIBLE_DEVICES=0 uv run scripts/gpu_guard.py -- uv run mojo \
    -D ASSERT=safe --fp-mode contract=off -I "$(uv run scripts/mojo_target.py)" -I src/mojo \
    -I src/mojo/gpu_targets/device benchmark/gpu/check_steel.mojo
```
