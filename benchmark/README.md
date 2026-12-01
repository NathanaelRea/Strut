# Benchmark

Tools for comparing native Linux OpenSees, OpenSeesMP, and Strut runtime performance.

## When the GPU helps

The best GPU results here came from workloads with many parallel operations
that keep their working data on the device. The table compares the Radeon
RX 9070 XT with eight threads on a Ryzen 7 9800X3D. Crossover sizes depend on
the hardware, mesh, and solver.

| Workload | Measured result | What was timed |
| --- | --- | --- |
| Homogeneous elastic plane strain on a regular grid | CPU led through 512² cells. GPU was 1.71× faster at 1024² with eight loads and 6.06× faster at 2048² with eight loads. | Setup and all eight linear solves using matrix-free multigrid-preconditioned CG. [Plane-strain results](gpu/geotech/README.md#elastic-plane-strain-multigrid) |
| Batched Steel02 and Concrete01 fibers | GPU was 4.44× faster at about 4.56 million fibers over 40 increments. Grouping by material saved about 5% of GPU time. | Local material updates and history writes with GPU-resident state. [Fiber results](gpu/fibers/README.md#rx-9070-xt-results) |
| Batched Drucker–Prager integration points | GPU was 7.90× faster at about 4.19 million points over 40 increments. | Local return mapping with GPU-resident state. [Drucker–Prager results](gpu/geotech/README.md#local-druckerprager-return-mapping) |
| MegaTall replay with STRUMPACK | GPU was 1.16× faster than STRUMPACK CPU across the timed calls and took longer than Strut CPU LDLᵀ for factorization and solves. | Reordering, value updates, factorization, and solves on captured matrices. [STRUMPACK results](gpu/multifrontal/README.md#measured-replay) |
| MegaTall with Strut's GPU LDLᵀ | The GPU analysis took 26.80 s versus 21.65 s on the CPU with the same NESDIS ordering. | Ten gravity steps and thirty earthquake steps, including CPU assembly and triangular solves. [MegaTall results](#large-models) |

Strut's `--backend gpu` currently offloads numeric LDLᵀ. The plane-strain
and material experiments run through their own benchmark programs. The
plane-strain result depends on a repeated stencil and a multigrid hierarchy
that stays on the device. Irregular meshes, variable materials, and different
preconditioners can shift the crossover. A material kernel's improvement
applies to its share of the analysis time.

GPU builds need the MAX GPU APIs. Install them and build the GPU solver once:

```bash
uv sync --group gpu
uv run python scripts/build_mojo_solver.py --gpu
```

Run every GPU job through `scripts/gpu_guard.py`; `run_strut_case.py
--backend gpu` and the benchmark runners here do this already. Unguarded, MAX
reserves 90% of free VRAM at its first allocation, which on a GPU that also
drives the display can crash the desktop. The guard runs one GPU job at a time,
caps MAX's pool (`--vram-budget-gib`, default 3 GiB, or
`STRUT_GPU_VRAM_BUDGET_GIB`) and kills jobs that run VRAM or RAM low.

Strut requires at least 256 free DOFs to try its GPU backend. Measure the
crossover on your workload. Use the same input, CPU thread count, and solver
settings for both runs. Use separate output directories and compare
`analysis_time_us.txt` across repeated runs. Check the recorder results and
confirm that the GPU run reports factorizations on-device.

```bash
STRUT_THREADS=8 uv run python scripts/run_strut_case.py --input model.json \
    --output out-cpu --backend cpu --explain-backend
STRUT_THREADS=8 uv run python scripts/run_strut_case.py --input model.json \
    --output out-gpu --backend gpu --explain-backend
```

## Micro

Focused section and material microbenchmarks live in `benchmark/micro/`.
Both accept solver JSON or a direct-Tcl manifest with `--case`. Each
microbenchmark builds its Tcl input with the native front end.

Examples:

```bash
uv run python benchmark/micro/run_section_micro.py
uv run python benchmark/micro/run_material_compare.py
uv run python benchmark/micro/run_material_compare.py --compare steel02_uniaxial,steel02_fiber_scalar
```

## Synthetic cases

`scripts/gen_synthetic_case.py` generates models that scale along one axis each, so a
single cost center can be measured apart from the others. The OpenSees example suite
tops out at 40 DOFs, which hides anything that grows with model size.

| Family | Stresses | Scale with |
| --- | --- | --- |
| `rc_frame2d` | 2D fiber section state determination | `--bays`, `--stories`, `--fiber-subdiv` |
| `rc_frame3d` | biaxial fiber sections, multi-point constraints | `--bays`, `--bays-z`, `--stories` |
| `elastic_frame2d` | global assembly and the linear solve only | `--bays`, `--stories` |
| `shell_wall` | sparse storage and factorization (24 DOF elements) | `--bays`, `--stories` |

```bash
uv run python scripts/gen_synthetic_case.py rc_frame2d --bays 6 --stories 12 --steps 100 --output .tmp/synthetic/rc2d_6x12.json
uv run python scripts/gen_synthetic_case.py rc_frame3d --bays 3 --bays-z 3 --stories 6 --steps 50 --output .tmp/synthetic/rc3d_3x3x6.json
uv run python scripts/gen_synthetic_case.py elastic_frame2d --bays 30 --stories 30 --steps 50 --output .tmp/synthetic/el_30.json
uv run python scripts/gen_synthetic_case.py elastic_frame2d --bays 30 --stories 30 --steps 50 --nonlinear-driver --output .tmp/synthetic/el_nl_30.json
uv run python scripts/gen_synthetic_case.py shell_wall --bays 20 --stories 20 --steps 20 --output .tmp/synthetic/shell_20.json
```

`--rigid-diaphragm` ties each floor with multi-point constraints (equalDOF in 2D,
rigidDiaphragm in 3D) and switches the constraint handler to Transformation.
`--system` and `--algorithm` select the linear system and nonlinear algorithm.

## A/B comparing two solver builds

`scripts/ab_compare.py` runs a baseline and a candidate solver binary on identical
inputs, compares every recorder output numerically, and reports solve time for both.
It needs no OpenSees binary, so it is the fast loop for refactors: "did results
change, and how much faster is it?"

```bash
cp build/strut/strut build/baseline/strut   # before the change
uv run scripts/ab_compare.py --baseline build/baseline/strut --candidate build/strut/strut
uv run scripts/ab_compare.py --baseline build/baseline/strut --candidate build/strut/strut --cases opensees_example_ex5_frame2d_eq_uniform_rc_fiber --repeat 3
uv run scripts/ab_compare.py --baseline build/baseline/strut --candidate build/strut/strut --no-validation-cases --extra-json .tmp/synthetic/*.json
```

- Runs keep recorders on, so times include output formatting; use `--min-ms` to hide tiny cases.
- `DIFF` means an output differs beyond `--rtol`/`--atol`. Changes that reorder floating-point
  sums can move results by the nonlinear convergence tolerance (about 1e-6 relative in
  forces); rerun the case with a tighter `tol` to tell that apart from a real change.
- This checks Strut against Strut. Parity against OpenSees is still `uv run run_tests.py`.

## Pull request benchmark

`.github/workflows/benchmark.yml` times PRs that touch the solver, scripts, validation
cases, OpenSees fixtures, Python environment, or benchmark workflow against their base
branch. Timings from different shared runners differ by tens of
percent, so there is no stored baseline: the job builds both solvers on one runner and
`scripts/ci_benchmark.py` runs them alternately on the same inputs. The table lands in
the job summary and a PR comment that each push updates.

The suite is about fifteen timed cases of 20 ms to 1 s, picked to cover the code paths
rather than every model: 2D and 3D force- and displacement-based fiber frames (Linear,
PDelta, Corotational; rigid diaphragms), elastic frames through the linear and nonlinear
transient drivers, a shell wall on SparseSYM, mega-tall slices (layered ConcreteS shells,
trusses, diaphragms) on UmfPack and on SparseSYM at 1 and 4 threads, and a few OpenSees
examples (Ex5/Ex6 frames, a quad solid, a DisplacementControl pushover). Every other
validation case that runs without pinned ground motions is too short to time, so it only
gets its outputs compared.

The job fails when the PR crashes on a case main runs, or when a timed case is more than
15% slower in two measurements in a row. Output differences are flagged but do not fail
the job, since fixes change results on purpose. Large-model scaling (the full mega-tall
case) is still a local measurement.

```bash
uv run scripts/ci_benchmark.py prepare
uv run scripts/ci_benchmark.py compare --baseline build/baseline/strut --candidate build/strut/strut
uv run scripts/ci_benchmark.py compare --baseline build/baseline/strut --candidate build/strut/strut --only megatall_slice_sparse_t4
```

## Sampling profiler

`scripts/profile_sample.py` gives a source-line profile without `perf` or root. It
builds a line-table solver (`build/strut/strut_g1`) and a small `perf_event_open`
sampler (`scripts/profiling/usample.c`), then attributes samples through inlining.
`--profile` (speedscope) answers "which phase"; this answers "which code".

```bash
uv run scripts/profile_sample.py --case opensees_example_ex5_frame2d_eq_uniform_rc_fiber
uv run scripts/profile_sample.py --input .tmp/synthetic/rc3d_3x3x6.json --top 40
```

It samples the main thread only. In a threaded phase that is one worker's share of
the work, so compare phases by wall time, not by sample counts.

## Runner

Use `scripts/run_benchmarks.py` to run the default enabled validation cases on
the selected engines, or a custom case list from `tests/validation/`. The Strut solver is precompiled before
timing (cached at `build/strut/strut`, or `build/strut/strut_profile` for `--profile` runs).

Examples:

```bash
uv run scripts/run_benchmarks.py
uv run scripts/run_benchmarks.py --cases elastic_beam_cantilever,elastic_frame_portal
uv run scripts/run_benchmarks.py --cases tests/validation/elastic_frame_two_story/elastic_frame_two_story.json
uv run scripts/run_benchmarks.py --engine strut
uv run scripts/run_benchmarks.py --engine all
uv run scripts/run_benchmarks.py --no-batch
uv run scripts/run_benchmarks.py --engine both --strut-single-thread --repeat 3
uv run scripts/run_benchmarks.py --gen-frame-bays 18 --gen-frame-stories 17 --gen-frame-element forceBeamColumn2d --cases force_beam_column2d_fiber_frame_18bay_17story --no-archive
uv run scripts/run_benchmarks.py --benchmark-suite root_cause_v1
uv run scripts/run_benchmarks.py --benchmark-suite opt_fast_v1 --engine strut --profile benchmark/speedscope --no-archive
uv run scripts/run_benchmarks.py --benchmark-suite opt_full_v1 --engine all --profile benchmark/speedscope --no-archive
uv run scripts/run_benchmarks.py --list-benchmark-suites
uv run scripts/run_benchmarks.py --engine strut --cases opensees_example_rc_frame_earthquake --profile benchmark/speedscope --no-archive
uv run scripts/run_benchmarks.py --engine strut --cases force_beam_column3d_portal_benchmark,nonlinear_beam_column3d_portal_benchmark,disp_beam_column3d_portal_benchmark --no-archive
uv run scripts/compare_benchmarks.py benchmark/results-profile/summary.json /tmp/phase7results_after/summary.json --max-regression-pct 5 --min-regression-us 50 --require-improvement opensees_example_rc_frame_earthquake=10
```

`--strut-single-thread` adds a second Strut pass with `STRUT_THREADS=1`, stored as
`strut_single_thread` next to the default-threads `strut` result. Use it when the
question is how much of a speedup is threading and how much is the code.

Use `--e2e` to measure process startup, Tcl input processing, analysis and
recorder output. The runner invokes OpenSees and the prebuilt Strut binary
directly on the staged Tcl bundle. Live and domain replay follow each
case's manifest. JSON-authored cases run from emitted Tcl in OpenSees
and JSON in Strut. For example:

```bash
uv run scripts/run_benchmarks.py --e2e --engine both --no-archive \
    --cases opensees_example_basic_truss,opensees_source_example_4_1
```

The end-to-end summaries store `e2e_median_s` alongside `analysis_us` where
the engine exposes it. OpenSees times `analyze` and `eigen`, which include any
recorder work they perform. Strut live replay currently provides only
end-to-end timings. OpenSees recorder outputs stay in the staged bundle under
`benchmark/results-e2e/tcl/opensees/`.

The published validation suite starts from the enabled cases and excludes
`opensees_megatall_building_model1_dynamiccpu`, which runs 2,000 earthquake
steps. The separate MegaTall measurements use the shortened cases below.
The mega-tall builders export solver JSON from the native Tcl binary, then
select the stages and recorder set for the shortened model.
Run the suite with `--engine both --no-batch --strut-single-thread --repeat 3`
and `STRUT_THREADS=8`, once for analysis timing and once with `--e2e`.
To regenerate the report from the default output directories:

```bash
uv run scripts/plot_markdown_benchmarks.py --preserve-large-models \
    --e2e-results benchmark/results-e2e/summary.json
```

A direct Tcl manifest can set `benchmark_skip` to a reason string. The runner
then leaves the case out and logs the reason. Use it when the two engines do
different work on the same script, so a pair of times would not be a
comparison. The two unconfined Ex9c sections are marked: OpenSees stops
converging at step 24 of 100 and the script then fails on an undefined
variable, while Strut completes the history.

### Large models

The example suite tops out at a few hundred DOFs. Its fiber frames and soil
columns thread, but nothing in it exercises sparse factorization at scale. Two
kinds of larger input fill that gap. Both are generated, so build them first;
they are timed separately from the examples because OpenSees needs minutes on
them.

**MegaTall building.** The headline benchmark uses all 10 gravity steps and the
first 500 of 2,000 earthquake steps. With a 0.02 s step, this covers 10 of the
40 simulated seconds. Both engines use the same reconstructed model, synthetic
ground motion, and solver settings. See the [measured results](../docs/benchmark-opensees-examples.md#megatall_model1_510steps).

```bash
uv run scripts/build_megatall_benchmark_case.py --gravity-steps 10 --transient-steps 500
STRUT_THREADS=8 uv run scripts/run_benchmarks.py --engine both --no-batch --strut-single-thread --no-archive \
    --cases benchmark/.tmp/megatall_model1_510steps/megatall_model1_510steps.json \
    --output-root benchmark/results-megatall-510steps
```

Allow roughly five hours for OpenSees on the benchmark machine. Check that
OpenSees reaches 10 s of simulated time before using its timing. The case builder
defaults to 30 earthquake steps for a shorter run of roughly 15 minutes.

To refresh Strut timings against the recorded OpenSees baseline, use
`--engine strut` in the benchmark command. The resource runner also reports peak
memory for a single Strut configuration:

```bash
STRUT_THREADS=8 uv run scripts/measure_megatall_resources.py \
    --input benchmark/.tmp/megatall_model1_510steps/megatall_model1_510steps.json \
    --compute-only --timeout-seconds 3600 --output-report benchmark/.tmp/megatall-8.json
```

For a CPU comparison between Strut revisions, feed the generated 40-step JSON
to each solver binary with recorders enabled. The
[paired CPU results](../docs/performance-log.md#element-sweeps-and-recorders-on-5c6fc05)
record analysis time and one-minute load from quiet runs, alongside byte
comparisons of all 371 files at one and eight threads.

**Mega-tall Mojo GPU spike.** Run the same 10 gravity and 30 earthquake steps
with eight CPU threads and with the experimental Mojo GPU numeric LDLᵀ
factorization.

```bash
HIP_VISIBLE_DEVICES=0 STRUT_GPU_VRAM_BUDGET_GIB=6 \
    uv run benchmark/gpu/run_megatall.py benchmark/.tmp/gpu-run
```

The runner builds the CPU and GPU executables, runs compute-only timings,
checks that all 40 GPU factors ran on-device, and compares all 40 rows of
the 371 recorders. The new output directory receives solver logs and
`summary.json`. Use `--repeat` for multiple timing pairs. On NVIDIA, select
the device with `CUDA_VISIBLE_DEVICES`.

The spike uploads changing matrix values to a reusable GPU schedule built
from Strut's symbolic factorization. It downloads the packed factor for the
CPU triangular solve. The report includes the analysis speedup and an
upper bound that treats numeric LDLᵀ as free. It also estimates the analysis
time if every LDLᵀ operation ran at the measured register-resident FP64
throughput.

To use NESDIS on both engines, pass the shared library from a 64-bit
CHOLMOD 5.3.4 installation with the Partition module enabled. The Mojo solver
calls the library directly.

```bash
uv run benchmark/gpu/run_megatall.py benchmark/.tmp/gpu-nesdis \
    --ordering-library /path/to/libcholmod.so.5
```

On the Ryzen 7 9800X3D and Radeon RX 9070 XT, one paired compute-only
run with CHOLMOD NESDIS gave the following times.

| Backend | Full analysis | Numeric LDLᵀ |
| --- | ---: | ---: |
| CPU (8 threads) | 21.65 s | 6.47 s |
| Mojo GPU | 26.80 s | 11.10 s |

The GPU performed all 40 factorizations. The paired recorder runs matched
across 371 files with a worst scaled difference of `3.50e-11`. The
register-resident FP64 measurement gives an optimistic 1.26× speedup over
the CPU run with the rest of the CPU timing held fixed. Making numeric LDLᵀ
instant would cap the analysis speedup at 1.43× under the same assumption.

The earlier standalone HIP spike was measured on a Ryzen 7 9800X3D and
Radeon RX 9070 XT with ROCm 7.1.1.
Each entry is one compute-only run. The GPU column includes CPU assembly,
symbolic analysis, transfers, and the CPU triangular solve.

| Ordering | Structural work per factor | CPU analysis | ROCm analysis |
| --- | ---: | ---: | ---: |
| Strut default | 100.3 GFLOP | 30.37 s | 38.29 s |
| CHOLMOD NESDIS | 29.1 GFLOP | 20.87 s | 23.61 s |

With the default ordering, numeric LDLᵀ consumed 13.97 seconds on the CPU
and 22.11 seconds on the GPU, including 0.38 seconds of GPU factor readback.
The 0.64 TFLOP/s register-resident FP64 probe gives an optimistic 22.71-second
analysis with that ordering and the rest of the CPU timing held fixed.
With NESDIS, the same estimate is 16.57 seconds, or 1.26× the measured
NESDIS CPU run. Each GPU run matched its CPU recorder pass with a worst
scaled difference below `8e-11`.

**Sparse solver replay.** Capture the real mega-tall tangents and Newton
right-hand sides in a fresh file. Capture is a separate CPU run because the
trace writes about 1.4 GB. The reference solutions come from Strut's FP64
LDLᵀ solve.

```bash
uv run python scripts/build_mojo_solver.py
mkdir -p benchmark/.tmp/replay
STRUT_THREADS=8 STRUT_LINEAR_TRACE="$PWD/benchmark/.tmp/replay/megatall.bin" \
    uv run build/strut/strut \
    --input benchmark/.tmp/megatall_model1_40steps/megatall_model1_40steps.json \
    --output benchmark/.tmp/replay/capture --compute-only
uv run python benchmark/gpu/linear_trace.py benchmark/.tmp/replay/megatall.bin
```

The trace has little-endian 64-bit record tags. Pattern records `1` store
`n`, `nnz`, and the zero-based lower-triangle CSC column pointers and row
indices. Tangent records `2` store `nnz` FP64 values. Solve records `3`
store the length-`n` FP64 right-hand side and solution. A new pattern starts
another symbolic analysis, and one tangent can have several solves.

Build the replay executable. On a GPU host the device include path selects
the GPU factorizer; set `STRUT_REPLAY_GPU=1` and run through the guard to
replay on the GPU.

```bash
uv run mojo build -I src/mojo -I src/mojo/gpu_targets/device -I benchmark/gpu \
    benchmark/gpu/replay_ldlt.mojo -o benchmark/.tmp/replay/replay_ldlt
uv run benchmark/.tmp/replay/replay_ldlt benchmark/.tmp/replay/megatall.bin 8 equilibrate gmres
STRUT_REPLAY_GPU=1 uv run scripts/gpu_guard.py -- \
    benchmark/.tmp/replay/replay_ldlt benchmark/.tmp/replay/megatall.bin 8 equilibrate gmres
```

Use the same `STRUT_LDLT_NESDIS` library for each replay to compare with
the NESDIS results. Replay arguments set the maximum number of refinements,
enable symmetric diagonal equilibration, and select right-preconditioned
GMRES. Omitting `gmres` uses residual correction with the factor directly.
The report checks every solution against the CPU capture at a relative
infinity-norm tolerance of `1e-5`. GPU factor timings include value uploads,
factor readback, and any enabled equilibration. Triangular solves and
refinement are reported separately.

In the earlier HIP experiment on the 40-tangent, 50-RHS NESDIS trace,
the FP32 GPU factorization took
3.37 seconds with equilibration. GMRES recovered all 50 solutions with
worst relative error `3.37e-6`, and spent 7.52 seconds on refinement.
Including each first triangular solve, numeric replay took 12.02 seconds.
The FP64 GPU and FP64 CPU numeric replays took 10.16 and 9.37 seconds
respectively. Direct residual correction with up to eight corrections
missed the solution tolerance for 20 right-hand sides both with and
without equilibration. These are replay timings, with CPU triangular
solves and CPU FP64 residuals.

The companion experiments cover [HIP STRUMPACK replay](gpu/multifrontal/README.md),
[GPU fiber material updates](gpu/fibers/README.md), and
[plane-strain multigrid and Drucker–Prager updates](gpu/geotech/README.md).

**Synthetic 3D frames.** Fiber beam-column frames big enough to thread:

```bash
uv run python scripts/gen_synthetic_case.py rc_frame3d --bays 5 --bays-z 5 --stories 8 --steps 40 \
    --system SparseSYM --gravity nodal --name rc_frame3d_force_5x5x8 \
    --output benchmark/.tmp/rc_frame3d_force_5x5x8/rc_frame3d_force_5x5x8.json
uv run python scripts/gen_synthetic_case.py rc_frame3d --bays 5 --bays-z 5 --stories 8 --steps 40 \
    --system SparseSYM --gravity nodal --element dispBeamColumn3d --geom-transf PDelta \
    --name rc_frame3d_disp_pdelta_5x5x8 \
    --output benchmark/.tmp/rc_frame3d_disp_pdelta_5x5x8/rc_frame3d_disp_pdelta_5x5x8.json
uv run scripts/run_benchmarks.py --engine both --no-batch --strut-single-thread --no-archive --repeat 3 \
    --cases benchmark/.tmp/rc_frame3d_force_5x5x8/rc_frame3d_force_5x5x8.json,benchmark/.tmp/rc_frame3d_disp_pdelta_5x5x8/rc_frame3d_disp_pdelta_5x5x8.json \
    --output-root benchmark/results-synthetic
```

The runner takes a generated case only as `<name>/<name>.json`.

### Do the large models match OpenSees?

Yes, to the six digits OpenSees prints. `scripts/parity_report.py` runs a case in
both engines and prints, for every recorder group, the largest difference divided
by the group's peak value:

```bash
uv run scripts/build_megatall_benchmark_case.py --tight
uv run scripts/parity_report.py --strut-system SparseSYM \
    benchmark/.tmp/megatall_model1_40steps_tight/megatall_model1_40steps_tight.json
```

| Check | Worst difference / peak |
| --- | ---: |
| Mega-tall, 10 gravity + 30 transient steps, tolerance `1e-7`: 116 base reactions, 128 story displacements, 127 drifts | 4e-6 |
| Whole building, static gravity plus 2% lateral: 1,356 nodes on all six DOFs, 116 reactions | 4e-6 |
| Seven slices of the model, static and under the strongest part of the record (`tests/validation/test_megatall_slices.py`) | 4e-6 |
| Synthetic 3D frames, roof displacement over the run | 5e-6 |

The 30-step mega-tall comparison runs OpenSees with `UmfPack` and a tolerance of `1e-7`
instead of the model's own `SparseSYM` and `NormDispIncr 0.05`. With the model's own
settings OpenSees stops 2.5% (story displacements) and 4.5% (drifts) away from its
own converged answer, because its `SparseSYM` is inexact on rigid-diaphragm systems.
Strut, with the same loose settings, is within 0.01% and 0.1% of that answer. The
timings use the model's own settings in both engines. The 500-step run verified
completion in each engine with recorders disabled.

`scripts/megatall_slice.py` cuts a few stories out of the model, with their real
nodes, sections, beam orientations and diaphragms, fixes the lowest level and loads
it, optionally followed by an earthquake stage. A slice runs in seconds, and
`--types` narrows a mismatch to one element type:

```bash
uv run scripts/megatall_slice.py --z-min 0 --z-max 12 --transient-steps 60
uv run scripts/parity_report.py \
    benchmark/.tmp/megatall_slice_z0_12_eq60/megatall_slice_z0_12_eq60.json
```

Synthetic frames with `--rigid-diaphragm` and `SparseSYM` cannot be compared, for the
same reason: OpenSees does not converge on them. With `--system UmfPack` they match
to 1e-6.

Optimization loop suites:

- `opt_fast_v1`: short feedback loop for iterative profiling work.
- `opt_full_v1`: broader end-to-end suite for milestone checks, including the 3D beam-column portal benchmarks.

Upcoming element benchmarks (disabled until element support lands):

- `elastic_truss_basic`
- `elastic_two_node_link_basic`
- `elastic_zero_length_basic`
- `elastic_four_node_quad_basic`
- `elastic_shell_basic`

Run these explicitly once enabled:

```bash
uv run scripts/run_benchmarks.py --cases elastic_truss_basic,elastic_four_node_quad_basic --include-disabled
```

## Centrifuge test

The full centrifuge benchmark runs both gravity stages and all nine shaking
and drainage phases to 360 s. The published model reports a 38.6-hour run.
Install the [generated fixture](../scripts/centrifuge_recon/README.md) and select
the manifest explicitly. Its `opensees_only` flag runs native Tcl while Strut's
soil elements, material staging and pore-pressure boundary conditions are
unavailable.

```sh
uv run scripts/setup_reference_data.py
uv run scripts/run_benchmarks.py \
  --cases benchmark/OpenSees/centrifuge/direct_tcl_case.json \
  --engine opensees --repeat 1 --warmup 0 --no-batch
```

## Results

- `benchmark/results/` contains the latest run (summary plus last-run outputs).
- Runs with `--profile` write to `benchmark/results-profile/` and default to `--no-archive`.
- `--profile` builds and reuses a dedicated `build/strut/strut_profile` binary, so switching between normal and profiled runs does not overwrite the default solver.
- `--profile <DIR>` works in both per-case and batch runs and writes per-case files as `<case>.speedscope.json` into `DIR`.
- Compute-only outputs are written to `benchmark/results/opensees/`, `benchmark/results/openseesmp/`, and `benchmark/results/strut/` (or the `results-profile` equivalents when profiling).
- `metadata.json` records machine, build and run metadata, including the `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` settings applied to OpenSees and OpenSeesMP runs.
- `uv run scripts/compare_benchmarks.py` compares two `summary.json` files and can fail on regressions or unmet improvement targets.
- Use `--min-regression-us` to ignore tiny absolute timing swings on very small cases.
- `phase_summary.csv` records per-case phase timing columns (parse/model-build/assembly/solve/output).
- `phase_rollup.csv` records phase-level aggregates (mean/median/min/max).
- `benchmark/archive/` contains timestamped summary snapshots.
- The benchmark runner defaults to compute-only. Run `uv run run_tests.py` for full parity validation.
- With compute-only timing, OpenSees, OpenSeesMP and Strut run without recorders. A missing or nonpositive analysis time fails the case.
- The runner prints progress per case and pass while running.
- `analysis_time_us.txt` is solve-only for all engines (OpenSees/OpenSeesMP `analyze/eigen`, Strut solve phase).
- Batch mode is enabled for compatible OpenSees inputs by default. Direct Tcl and modal cases run in their own processes. Use `--no-batch` to run every case independently. OpenSeesMP and Strut run per case.
- Batch Tcl workloads use the staged bundle for both engines. Strut times the native solver with `--input-tcl --compute-only`. Interactive Tcl workloads use `--e2e`.
- `--engine both` runs the legacy OpenSees + Strut pair. `--engine all` runs OpenSees + OpenSeesMP + Strut.
- `uv run scripts/run_benchmarks.py` now defaults to `--engine all`.
- Default runs benchmark all enabled cases in `tests/validation/` on the selected engines.
- `--include-disabled` adds disabled validation cases to the default run.
- Benchmark participation is controlled by case selection plus `enabled`, not by a separate `status` flag.
- Default batch runs (without `--cases` or `--gen-frame-*`) also auto-include generated medium-size frame benchmarks.

Both directories are ignored by git.

## Plots

The plot helper requires matplotlib:

```bash
uv run scripts/plot_benchmarks.py --output benchmark/results/plots.pdf
uv run scripts/plot_markdown_benchmarks.py --output docs/benchmark-opensees-examples.md
uv run scripts/plot_markdown_benchmarks.py --mp --output docs/benchmark-opensees-examples.md
uv run scripts/plot_markdown_benchmarks.py --large-results benchmark/results-megatall/summary.json \
    --large-results benchmark/results-synthetic/summary.json
```

Benchmark PDFs use a log-scale y-axis for both recent-case and archive charts.
The Markdown mode groups the measured validation cases by source family and OpenSees run time (over one second, under one second). Cases where every engine took under 1 s still run, but the page leaves them out and only counts them, because start-up and timer noise swamp the difference below that. Cases with no timing at all stay listed. The same cutoff applies to the end-to-end table and the validation suite total. It lists every case where Strut takes longer, in descending order of extra time. Pass `--e2e-results benchmark/results-e2e/summary.json` to append a separate wall-clock table, and `--preserve-large-models` to retain the large-model measurements already in the output. Pass `--mp` to include OpenSeesMP.
When the summary came from a `--strut-single-thread` run, the charts show `opensees`, `strut` (one thread) and `strut-<threads>`.
`--large-results` takes the summary of a separate run and gives each of its cases its own chart under "Large models".
`--note "..."` prints a sentence under the header; use it to say what else the machine was doing during the run.

Group and order cases in the bar chart (default is prefix grouping, disable with `--group-by none`):

```bash
uv run scripts/plot_benchmarks.py --group-by prefix
uv run scripts/plot_benchmarks.py --group-by config --group-config benchmark/groups.json
```

## Runtime knobs

| Variable | Effect |
| --- | --- |
| `STRUT_THREADS=N` | Worker threads for element state determination (fiber beam-columns in 2D and 3D, layered shells, quads, u-p elements, bricks) and sparse factorization. A sweep threads when its estimated work (integration points times fibers or layers) is large enough, so a few expensive elements thread and many cheap ones do not. Default: performance cores. `1` runs the whole solve on one thread. |
| `STRUT_VERBOSE=1` | Print sparse LDLT statistics (ordering, factor size, flops) or why the solver fell back. |
| `STRUT_DUMP_SPARSE_PATTERN=path` | Write the lower-triangular CSC pattern of the first sparse system, for `build/strut/sparse_ldlt_bench --pattern path`. |

Threaded element sweeps compute in parallel and scatter serially in element order, so
results are bit-identical for any thread count.
