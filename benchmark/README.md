# Benchmark

Tools for comparing native Linux OpenSees, OpenSeesMP, and Strut runtime performance.

## Reproducible earthquake steps

Use a seed to generate a structural model, run the CPU solver and measure committed earthquake steps. Run from the repository root after the [usual setup](../docs/setup.md). MegaTall generation uses the solver to translate the reconstructed Tcl model, including in generate-only mode.

```sh
uv run scripts/simulate.py --seed 12345
uv run scripts/simulate.py --seed 12345 --domain rc-frame --compare opensees
uv run scripts/simulate.py --seed 12345 --count 10 --compare threads
uv run scripts/simulate.py --seed 12345 --suite pr --generate-only
```

Each run prints the exact command to replay and creates a new directory in
`benchmark/.tmp/simulation/`. Keep the manifest and input JSON together.
The manifest records the recipe version, resolved domain, size, warmup, measured
length, declared model coverage and any failure. Named random streams isolate
geometry, materials, mass and excitation. Replay with the same revision or
use the archived JSON directly for a comparison across generator versions.
`--count` runs consecutive individual seeds. A suite seed selects a set of
individual scenarios, so copy the expanded command to reproduce just one case.

The generator samples strong-motion excerpts from the committed El Centro
record, interpolates its 0.02 s samples onto a 0.01 s grid, scales the first
40 samples to a target peak of 1, 2.5 or 5 m/s² and ramps the first eight
samples. The excerpt starts from the model's initial or gravity-loaded state.
It does not reconstruct the response to earlier shaking. With the same seed,
increasing `--steps` preserves the earlier excitation. Use the large-model
suite to check whether a change holds up through longer histories.

### Suites

| Suite | Selection |
|---|---|
| `smoke` | One small model per domain, ten measured steps |
| `reference` | Eleven fixed medium models, including displacement-based RC and Concrete04 controls |
| `boundary` | Fiber counts around 32, 48 and 64, a single steel beam in an RC frame and varying elastic frame dimensions |
| `pr` | Reference cases, one rotating case per domain and the four boundary cases |
| `explore` | One fresh small case per domain for a given suite seed |
| `nightly` | 32 exploration rounds, 288 models, seeded by the main commit |
| `large` | Nine larger models with 400 measured steps |
| `regression` | Preserved failures in `scripts/simulation/suites.py`, initially empty |

The domains are `rc-frame`, `steel-frame`, `mixed`, `elastic-frame`,
`braced-frame`, `hinges` (rotational base springs), `shell`, `tower`
(a frame with an L-shaped shell core) and `megatall`. The last varies
eligible frame fibers on reconstructed 6, 12 or 30 m slices and keeps the
original shell and truss materials. Declared coverage describes input types.
An inelastic material declaration alone cannot establish that it yielded.

### Timing and parity

The solver enables its window when `STRUT_TRANSIENT_WARMUP_STEPS` is set.
The default CLI scenario skips ten transient steps and measures the next
40. Override with `--warmup` and `--steps`. The solver sums elapsed time
inside fixed-step Newmark advances, including assembly, solves, worker
synchronization, iterations and state commit. Startup, model construction,
gravity, transient setup, warmup and recorder sampling stay outside the
window. `transient_window.json` is only written after a complete run.
Linear solves count one iteration per step. The existing
`analysis_time_us.txt` keeps its original meaning.

`--compare opensees` runs the exported Tcl, verifies the final domain time
and compares recorder histories with the existing parity harness.
`--compare threads` checks one against four workers, or a specified
`--threads` count against one. A failed case retains its logs and causes
a nonzero exit after the other cases run.

To reproduce CI, pass the PR number as the suite seed. Both binaries run
the exact same generated JSON in alternating order.

```sh
uv run scripts/ci_benchmark.py seeded --seed 148 --baseline /path/to/base/strut \
    --candidate build/strut/strut --out-dir benchmark/.tmp/seeded
```

The report includes per-step timings, iteration counts, paired bootstrap
intervals, per-domain geometric means and an equal-weight mean across domains
for each thread count. The JSON retains all samples and process resource
usage. Memory and process metrics span the whole invocation. Shared runners
can be noisy, particularly for short windows. Timing deltas are informational.
Missing or invalid windows and recorder differences fail the comparison.
When the base predates the timer, `--legacy-baseline` checks its outputs
once and reports only candidate timings. The PR workflow detects this case.

### Historical comparisons

On every PR, the seeded benchmark compares the base and candidate. It also
runs 12 fixed RC combinations (three concrete laws, two steel laws and two
beam formulations) and five element controls. Geometry, loads and shaking
stay fixed across the RC combinations. Each paired comparison starts with
two samples in opposite orders. If either pair differs by at least 5%, it
continues to eight pairs. Two-sample screens omit the confidence interval.

The historical anchor is the first commit in main's first-parent history
that added the transient timer. This also works after a squash merge.
The anchor build is cached by commit, runner CPU and assertion mode.
After the timer lands on main, CI replays the exact saved inputs against
the anchor and the candidate. The additional controls and anchor comparisons
share a 60-second budget, excluding compilation. A timeout leaves a notice
and the completed results. Compare ratios within a job. Raw times from
different runners are unsuitable for detecting drift.

Nightly runs and manual dispatches on main use the first 12 hex digits of
the head SHA as a seed. A serialized preflight skips heads already stored in
`bench-data` under `seeded/<sha>.json`. The history suite runs the PR models
and both control geometries at one and four threads. Each historical record
includes the anchor, input hashes, declared coverage, CPU and per-case ratios.
The workflow also checks 288 small models against OpenSees. A parity failure
fails the workflow independently of successful performance recording.

A slowdown qualifies for an issue when the median ratio is at least 1.15,
the lower end of the 95% paired bootstrap interval exceeds 1.10, and the
baseline measures at least 10 ms of transient work. A fresh batch of eight
pairs must pass the same checks. One issue groups new signals. A retry skips
an issue already filed for that SHA. Open issues suppress matching families
across commits, even if rotating seeds change. Closing an issue allows a
future head to report the signal again.

### Investigate a regression

Download the workflow artifact and use the affected case's `input.json`.
Match the reported thread count and warmup. The simulator saves a copy of
the frozen input, its SHA-256 and paired sample data under the output directory.
A seed with its original recipe options can replace `--input`.

```sh
uv run scripts/simulate.py --input "$CASE" --threads 4 --warmup 10 \
    --baseline "$GOOD_BINARY" --candidate "$BAD_BINARY"
uv run scripts/simulate.py --input "$CASE" --threads 4 --warmup 10 \
    --bisect --good "$ANCHOR_SHA" --bad "$HEAD_SHA"
uv run scripts/simulate.py --seed 101 --size medium --control Concrete04-Steel02-force \
    --profile --baseline "$GOOD_PROFILE_BINARY" --candidate "$BAD_PROFILE_BINARY"
```

Bisection builds trusted revisions in temporary detached worktrees with the
shared build cache. Both endpoints must support the timer and input schema.
It requires a measurable slowdown of at least 5%, then searches first-parent
history for the midpoint of the observed change. It checks the adjacent
commits directly and stops as inconclusive on noisy classifications, failed
builds or recorder differences. This assumes one sustained change. With
multiple slowdowns or reversals it can locate one transition without
identifying the earliest cause.

For profiling, build both revisions with
`STRUT_PROFILE=1 uv run python scripts/build_mojo_solver.py` and use the
resulting `strut_profile` binaries. The separate diagnostic runs save
Speedscope traces and exclusive phase times for measured transient frames.
The trace includes recorder work and profiling overhead, so use the paired
window measurements to quantify the regression.

## Upstream OpenSees examples

The inventory covers all 373 files in the pinned upstream tree. Each driver maps to its registered cases, and each helper or data file has a description. Tcl manifests identify known failures and any instrumentation or adaptations. The fixture installer extracts the upstream snapshot into `tests/fixtures/opensees/upstream/OpenSeesSource/EXAMPLES/`. Parity tests and benchmarks stage their inputs from fixtures into writable run directories. [Case inventory](../tests/fixtures/opensees/source_examples.json)

The default fixture installation and parity suite include the upstream snapshot. Set `STRUT_RUN_SOURCE_EXAMPLES=0` to omit the additional workloads. The benchmark suites select the source workloads explicitly.

```sh
uv run scripts/setup_reference_data.py install --fixtures-only
uv run scripts/setup_opensees.py install
uv run python scripts/build_mojo_solver.py
uv run python scripts/build_mojo_solver.py --python
uv run pytest -q tests/validation/test_parity_cases.py tests/validation/test_openseespy_parity.py -k opensees_source
uv run scripts/run_benchmarks.py --benchmark-suite opensees_source --engine both --warmup 1 --repeat 3
uv run scripts/run_python_benchmarks.py --benchmark-suite opensees_source --engine both --warmup 1 --repeat 3
```

Choose `--engine opensees` for Tcl or `--engine openseespy` for Python to include validated reference-only workloads. A strict expected failure checks the recorded diagnostic. An unexpected pass flags the case for promotion to paired benchmarks. The full 59-motion SmallMP parity check is opt-in. Its El Centro variant runs routinely. The short RockingBC case covers gravity, pushover and 0.02 seconds of free vibration. The full suite also runs `opensees_source_rocking_bc_full` through 9.24 seconds, including all impacts. The paired TripleFrictionPendulumX case covers the ten gravity steps. ShadowTruss timings cover the numerical model with local elements.

## Python OpenSeesPy drop-in

```sh
uv run scripts/setup_reference_data.py install --fixtures-only
STRUT_MOJO_ASSERT=none uv run python scripts/build_mojo_solver.py --python
uv run python scripts/run_python_benchmarks.py --warmup 1 --repeat 3
```

The runner uses the same script and inputs for both backends. Each warmup
and measured sample starts a fresh process. The runner alternates backend
order and compares every sample's calls, typed returns, and recorder files
against the pinned OpenSeesPy oracle. The scaled models use a fresh OpenSeesPy
reference from the same generated inputs. A failed comparison excludes the
case from the timing results and makes the command exit nonzero.

Wall time includes process startup, imports, model construction, solver calls,
the Python recording proxy, and process teardown. The measurement excludes
workspace staging, trace serialization, and parent-side comparison. Startup
includes process launch through completion of the backend import. Import
measures the backend import itself. The output directory
`benchmark/results-python/` contains `summary.csv`, per-run samples and parity
status in `summary.json`, and machine and thread settings in `metadata.json`.
Use `--case` to repeat selected cases. Use `--threads default` for Strut's
default worker count and `--engine openseespy` for reference-only timings
through the oracle.

The two upstream sparse solver benchmark programs use a small CPU mesh and a built-in solver from each program’s comparison. GPU and custom solver branches require separate coverage.

Run the three two-rank truss tests with the locked MPICH build used in CI.

```sh
uv run --group mpi-test --extra mpi bash .github/scripts/test_mpi_parity.sh
```

A custom launcher must support Hydra and the OpenSeesPy wheel's embedded MPICH
4.3.2. Install the `mpi` extra for Strut and make the matching MPICH shared
library visible to the system loader. The examples below use an MPICH
installation at `/path/to/mpich`.

```sh
export LD_LIBRARY_PATH="/path/to/mpich/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
STRUT_OPENSEESPY_MPI_LAUNCHER=/path/to/mpich/bin/mpiexec uv run --extra mpi pytest -q tests/validation/test_openseespy_parity.py -k source_python_mpi
uv run --extra mpi scripts/run_python_benchmarks.py --case source_example_mpi_paralleltruss_explicit --mpi-launcher /path/to/mpich/bin/mpiexec --warmup 0 --repeat 1
```

For the explicit source example the harness checks 31 analysis calls and
the final node 4 displacement on each rank. Strut exchanges the rank-local truss definitions, sums contributions
to shared nodal mass and load, and runs the assembled CPU model on each rank.
This path supports fixed truss models with Plain load patterns, ParallelPlain
numbering, and the MPIDiagonal explicit transient analysis used by the driver.
Its timings include assembly and replicated solving. Supply the same
`--mpi-launcher` to `--benchmark-suite opensees_source` to include the MPI case
in a suite run.

The same launcher accepts `--case doc_paralleltruss` and
`--case doc_paralleltruss2`. The first model uses a replicated CPU solve
for the partitioned static truss. A second load pattern on rank 0 drives
the shared node under displacement control. In the second model each
rank solves its own complete truss with UmfPack. The two ranks report
different displacements because rank 1 doubles the elastic modulus.

The passing handwritten, Tcl-port and documentation cases run alongside the
generated workloads. The documentation inventory records the upstream examples
excluded from timings.
[Documentation example inventory](../docs/openseespy-examples-inventory.md)

| Generated workload | Model and analysis |
| --- | --- |
| `bench_fiber_frame` | 14 stories, five bays, 154 displacement-based fiber elements, 150 Newmark steps |
| `bench_fiber_wall_loop` | 60-story fiber cantilever wall with timed node displacements, element forces and section deformations at both integration points, 200 `analyze(1, dt)` calls |
| `bench_fiber_wall_batch` | The same wall, recorders and step count in one `analyze(200, dt)` call |
| `bench_recorder_pushover` | Fiber cantilever under displacement control, 120 `analyze(1)` calls with timed node displacement, element force and section deformation |
| `bench_recorder_nodes_loop` | 2,048 recorded bar-end nodes, 24 static `analyze(1)` calls |
| `bench_recorder_nodes_batch` | The same bars and step count in one `analyze(24)` call |
| `bench_truss_grid` | 45 columns by 21 rows of nodes, 2,660 bars, 20 static load steps |
| `bench_analyze_loop` | One elastic bar, 4,000 `analyze(1)` calls |
| `bench_analyze_batch` | The same bar and step count in one `analyze(4000)` call |

The loop and batch measurements include proxy overhead on each call. The
models can run standalone under the pinned wheel with
`uv run python scripts/python_benchmark_models.py CASE [DIMENSIONS ...]`.

### Solver JSON as OpenSeesPy

Generate a standalone script from a solver JSON case. Path time-series values
are embedded during generation. Relative recorder paths resolve from the
working directory when the script runs.

```sh
case_json=tests/validation/elastic_beam_cantilever/elastic_beam_cantilever.json
uv run python scripts/json_to_py.py "$case_json" -o benchmark/.tmp/cantilever.py
mkdir -p benchmark/.tmp/cantilever-openseespy benchmark/.tmp/cantilever-strut
(cd benchmark/.tmp/cantilever-openseespy && uv run python ../cantilever.py)
(cd benchmark/.tmp/cantilever-strut && uv run python -c 'import runpy; from strut import opensees as ops; runpy.run_path("../cantilever.py", init_globals={"ops": ops})')

uv run python scripts/run_python_benchmarks.py --case "$case_json" --warmup 0 --repeat 1
uv run python scripts/validate_json_to_py.py --report benchmark/.tmp/json-python-validation.json
```

Run the two backends in separate working directories to keep both sets of
recorders. The validation command selects the enabled solver JSON cases from
the Tcl benchmark inventory. Pass explicit JSON paths to check generated
benchmark inputs or use `--include-disabled` to include disabled cases.

For one sample per CPU configuration, the resource runner measures generated
Tcl, Strut's JSON entry point, and both Python backends without the oracle's
per-call recording proxy. It keeps the engine logs, recorder files, and
phase timings in the output directory. The full megatall input is opt-in.

```sh
STRUT_MOJO_ASSERT=none uv run python scripts/build_mojo_solver.py
STRUT_MOJO_ASSERT=none uv run python scripts/build_mojo_solver.py --python
uv run scripts/build_megatall_benchmark_case.py
uv run scripts/build_megatall_benchmark_case.py --tight
uv run python -u scripts/measure_json_python.py \
    benchmark/.tmp/megatall_model1_40steps/megatall_model1_40steps.json \
    --output benchmark/.tmp/megatall-python
uv run python -u scripts/measure_json_python.py \
    benchmark/.tmp/megatall_model1_40steps_tight/megatall_model1_40steps_tight.json \
    --output benchmark/.tmp/megatall-python \
    --engine tcl --engine openseespy --engine strut-python-8
```

The OpenSeesPy mega-tall runs can take over half an hour each. The generated
drift recorder writes the two intermediate displacement columns to a companion
`.disp` file.
[OpenSeesPy Drift recorder behavior](../docs/openseespy-bugs.md#the-drift-recorder-misparses-its-node-and-direction-flags)

The conversion sweep checked 51 enabled solver JSON validation cases and four
generated frame benchmarks. OpenSeesPy matched OpenSees Tcl with the case
tolerances on all 55. Strut's Python backend passed 41. The remaining 14
differed in these ways.

- Eleven linear static analyses returned `-3` from Strut's live session and
  `0` from OpenSeesPy. Strut routes static `algorithm Linear` through Newton
  convergence checks. These include the 3D fiber cantilevers, 3D portal
  configurations, two-bay and two-story frames, and both 18-bay, 17-story
  frame benchmarks.
- The two `elastic_two_node_link_*_pdelta` cases completed. The same live
  Newton path changed the PDelta responses compared with OpenSees's
  single linear solve. The first node-2 displacement mismatch was about
  1.4% in each case.
- In `strut_shell_mitc4_modal`, the oracle's signed eigenvector query
  differed at a component of magnitude 2.4401487. The mode-shape recorder
  comparison accepts the opposite eigenvector sign.

The Tcl output also passed a byte comparison against `00a2db8f` across
62 successfully generated scripts, including validation, benchmark, and
the staged and standalone static-retry fixtures. The input scan covered
all 845 tracked JSON files and ten additional generated or test inputs.

### CPU results, 2026-11-30

AMD Ryzen 7 9800X3D on Fedora Linux x86-64, CPython 3.12.15, OpenSeesPy
3.8.0.0, and Mojo 1.2.0 with assertions disabled. The run used one Strut
worker and one BLAS/OpenMP thread. All 276 measured runs and 92 warmups
matched their reference across 46 cases. Each wall-time cell gives the
median [min, max] of three samples. Startup and import columns give the two
medians.

| Case | OpenSeesPy wall (ms) | Strut wall (ms) | OpenSeesPy startup / import (ms) | Strut startup / import (ms) | OpenSeesPy / Strut |
| --- | ---: | ---: | ---: | ---: | ---: |
| `concrete01_cycle` | 152.81 [113.86, 153.89] | 82.44 [76.96, 83.07] | 140.44 / 86.87 | 62.29 / 25.08 | 1.85× |
| `corot_truss_cycle` | 127.79 [104.49, 130.21] | 92.78 [82.06, 128.81] | 115.90 / 79.74 | 69.60 / 24.39 | 1.38× |
| `cyclic_retry` | 123.97 [123.88, 171.62] | 58.43 [57.47, 74.15] | 115.03 / 78.96 | 49.86 / 20.91 | 2.12× |
| `disp_beam_circular_fibers` | 86.92 [86.50, 136.31] | 89.09 [71.03, 153.73] | 68.38 / 32.07 | 63.08 / 22.51 | 0.98× |
| `disp_beam_lagrange_equaldof` | 151.81 [104.00, 152.22] | 100.12 [79.86, 106.92] | 118.59 / 80.91 | 77.56 / 34.19 | 1.52× |
| `disp_beam_steel01_3d` | 126.34 [121.46, 131.16] | 66.16 [64.62, 91.76] | 109.12 / 79.26 | 50.62 / 21.28 | 1.91× |
| `elastic_beam_corot` | 117.44 [81.05, 117.77] | 74.65 [74.62, 104.34] | 106.24 / 75.80 | 62.41 / 24.02 | 1.57× |
| `elastic_beam_corot_3d` | 195.85 [167.76, 200.67] | 121.57 [93.39, 153.55] | 115.41 / 80.68 | 59.85 / 24.21 | 1.61× |
| `elastic_beam_linear` | 115.36 [113.93, 115.57] | 58.38 [57.41, 61.17] | 106.25 / 76.24 | 50.36 / 19.70 | 1.98× |
| `elastic_force_beam_3d` | 130.86 [82.09, 131.11] | 68.85 [63.06, 70.85] | 115.95 / 80.14 | 57.57 / 22.99 | 1.90× |
| `elastic_planar_truss` | 139.61 [116.53, 141.35] | 58.33 [57.12, 70.15] | 130.20 / 77.52 | 49.33 / 20.47 | 2.39× |
| `elastic_truss` | 126.60 [125.05, 127.44] | 64.92 [64.42, 65.83] | 114.98 / 82.07 | 54.49 / 22.17 | 1.95× |
| `force_beam_steel01` | 121.84 [69.42, 127.67] | 77.93 [64.98, 83.76] | 109.26 / 79.06 | 59.25 / 24.03 | 1.56× |
| `hysteretic_cycle` | 120.49 [105.97, 140.97] | 84.70 [76.17, 104.58] | 106.91 / 76.53 | 61.65 / 23.60 | 1.42× |
| `malformed_calls` | 113.21 [112.73, 115.63] | 55.50 [54.65, 56.40] | 104.84 / 76.25 | 48.88 / 20.39 | 2.04× |
| `modal_full_lapack` | 123.74 [116.24, 131.88] | 72.45 [61.22, 115.13] | 109.42 / 79.34 | 58.04 / 23.77 | 1.71× |
| `multiple_plain_static` | 113.56 [113.19, 117.22] | 58.16 [56.31, 58.45] | 104.69 / 76.41 | 48.85 / 19.94 | 1.95× |
| `multiple_plain_transient` | 117.95 [114.02, 124.35] | 59.18 [57.63, 59.86] | 106.13 / 77.50 | 49.58 / 20.27 | 1.99× |
| `newmark_rayleigh_trig` | 129.98 [128.54, 133.99] | 82.95 [74.03, 83.40] | 116.96 / 80.17 | 66.92 / 28.98 | 1.57× |
| `query_helpers` | 137.40 [136.62, 137.46] | 79.24 [77.35, 80.99] | 105.66 / 76.59 | 48.60 / 20.30 | 1.73× |
| `recorder_lifecycle` | 124.48 [117.82, 128.31] | 69.30 [58.53, 105.74] | 111.72 / 79.90 | 56.34 / 23.15 | 1.80× |
| `rigid_diaphragm` | 122.94 [122.93, 123.74] | 58.28 [57.63, 58.53] | 106.50 / 77.49 | 48.02 / 19.76 | 2.11× |
| `steel01_truss_cycle` | 115.53 [111.75, 124.29] | 57.91 [57.21, 58.58] | 105.50 / 77.68 | 49.35 / 19.41 | 2.00× |
| `steel02_iso_cycle` | 127.50 [117.76, 131.38] | 61.40 [60.33, 72.34] | 115.25 / 79.86 | 49.93 / 20.31 | 2.08× |
| `transient_path_file` | 115.39 [113.88, 116.35] | 56.92 [55.28, 57.68] | 105.27 / 76.38 | 48.98 / 20.51 | 2.03× |
| `transient_path_list` | 122.92 [76.17, 147.42] | 73.26 [61.40, 75.40] | 112.22 / 82.69 | 64.66 / 23.48 | 1.68× |
| `doc_3dframe_rendering` | 162.78 [151.70, 175.74] | 1388.02 [986.69, 1392.93] | 114.74 / 79.69 | 48.64 / 19.55 | 0.12× |
| `doc_canti2deq` | 124.42 [122.33, 124.79] | 59.84 [58.12, 61.17] | 106.53 / 77.35 | 49.24 / 20.04 | 2.08× |
| `doc_demo_cantilever_3el_3d` | 302.39 [299.47, 364.32] | 244.61 [241.99, 264.52] | 108.06 / 77.46 | 49.65 / 20.17 | 1.24× |
| `doc_demo_plot_fiber_section` | 298.62 [298.14, 376.70] | 243.79 [242.91, 271.83] | 106.65 / 77.74 | 49.39 / 20.93 | 1.22× |
| `doc_demo_portal_frame_time_history_anim` | 361.49 [335.01, 365.65] | 348.90 [343.97, 400.50] | 80.61 / 51.11 | 49.22 / 20.56 | 1.04× |
| `doc_eigenvalue_mass_units_bridge_example` | 102.80 [102.44, 131.52] | 72.15 [70.75, 87.01] | 89.26 / 55.37 | 57.79 / 23.34 | 1.42× |
| `doc_elastictruss` | 294.92 [293.09, 307.27] | 295.24 [237.52, 304.57] | 106.38 / 78.07 | 56.83 / 23.91 | 1.00× |
| `doc_example2a` | 121.59 [116.68, 132.21] | 66.76 [65.40, 90.15] | 105.89 / 76.93 | 50.45 / 20.28 | 1.82× |
| `doc_hello` | 114.95 [113.62, 114.98] | 57.60 [55.24, 57.94] | 105.60 / 76.88 | 49.02 / 20.05 | 2.00× |
| `doc_inelasticfibersection` | 125.84 [125.58, 137.30] | 70.58 [69.65, 156.24] | 112.71 / 79.72 | 60.80 / 23.70 | 1.78× |
| `doc_inelasticfibersectionportal2dframe` | 119.92 [119.22, 240.59] | 62.47 [61.33, 71.77] | 106.27 / 77.29 | 51.69 / 22.50 | 1.92× |
| `doc_momentcurvature` | 117.45 [116.32, 119.17] | 58.90 [57.95, 60.29] | 106.64 / 76.67 | 49.08 / 20.78 | 1.99× |
| `doc_nonlineartruss` | 309.65 [304.74, 310.08] | 268.54 [253.07, 347.16] | 105.03 / 77.13 | 50.41 / 20.58 | 1.15× |
| `doc_portalframe2d` | 128.80 [128.78, 136.21] | 72.76 [67.50, 76.40] | 115.82 / 80.67 | 58.71 / 22.88 | 1.77× |
| `doc_rcframegravity` | 117.95 [117.90, 119.09] | 60.13 [58.21, 62.38] | 105.68 / 77.29 | 49.70 / 19.89 | 1.96× |
| `doc_rcframepushover` | 818.70 [774.55, 886.47] | 191.83 [173.80, 199.87] | 106.25 / 78.03 | 61.31 / 24.96 | 4.27× |
| `bench_fiber_frame` | 391.13 [385.55, 425.31] | 128.70 [127.87, 181.81] | 106.98 / 78.80 | 51.29 / 21.01 | 3.04× |
| `bench_truss_grid` | 195.92 [194.57, 197.87] | 146.39 [145.39, 159.00] | 105.48 / 75.91 | 49.04 / 20.45 | 1.34× |
| `bench_analyze_loop` | 112.63 [90.74, 137.95] | 106.01 [103.22, 127.59] | 92.18 / 34.61 | 63.76 / 23.61 | 1.06× |
| `bench_analyze_batch` | 117.14 [116.14, 117.54] | 60.75 [60.48, 61.93] | 105.91 / 76.68 | 49.20 / 20.30 | 1.93× |

### Tcl workload ports, CPU

These runs use the same machine and versions as the table above. Each
configuration uses one warmup and three measured subprocesses. Each pair
gives the one-worker and default-worker medians in seconds. `--threads default`
unsets `STRUT_THREADS`. The benchmark CSV and JSON include backend import,
startup through import, and the time spent inside `analyze()` and `eigen()`.

| Case | OpenSeesPy wall (s) | Strut wall (s) | OpenSeesPy / Strut |
| --- | ---: | ---: | ---: |
| `rc_frame3d_force_5x5x8` | 15.651 / 15.462 | 1.101 / 0.568 | 14.22× / 27.24× |
| `rc_frame3d_disp_pdelta_5x5x8` | 15.821 / 15.765 | 1.063 / 0.680 | 14.89× / 23.17× |
| `ex5_frame2d_analyze_static_push` | 7.591 / 7.566 | 0.249 / 0.172 | 30.53× / 44.03× |
| `ex6_genericframe2d_analyze_static_push` | 5.879 / 5.906 | 0.159 / 0.103 | 36.91× / 57.20× |
| `ex7_frame3d_analyze_dynamic_eq_uniform` | 10.278 | — | — |
| `ex7_frame3d_analyze_dynamic_eq_bidirect` | 10.707 | — | — |
| `ex8_genericframe3d_analyze_dynamic_eq_uniform` | 8.076 | — | — |
| `ex8_genericframe3d_analyze_static_push` | 21.179 | 3.220 / 1.993 | 6.58× / 10.63× |
| `total_stress_single` | 23.124 | — | — |
| `doc_3dframe_rendering` with the pivot cache | 0.151 / 0.151 | 0.449 / 0.448 | 0.34× / 0.34× |
| `doc_3dframe_rendering` with the partial eigensolver (2026-12-01) | 0.146 / 0.117 | 0.082 / 0.081 | 1.78× / 1.45× |

Single OpenSeesPy values apply to both thread settings. The three
earthquake ports require a change of constraint handler after gravity.
The soil column adds sampled recorders to an active set. These four
cases have OpenSeesPy-only timings.

The [performance log](../docs/performance-log.md#same-model-tcl-and-python-cpu-benchmarks)
includes the four-engine comparison and the status of the remaining ports.

### Recorder workloads, CPU, 2026-12-05

These cases time recorders on the same model looped and batched. Medians
of three runs with one Strut worker, measured under load from other jobs
(1-minute load about 7), after the shared recorder sink. The
[performance log](../docs/performance-log.md#recorder-sink-and-per-value-cost)
has the before numbers, the per-value cost and the method.

| Case | OpenSeesPy wall (ms) | Strut wall (ms) | OpenSeesPy / Strut |
| --- | ---: | ---: | ---: |
| `bench_fiber_wall_loop` | 890.84 | 253.50 | 3.51× |
| `bench_fiber_wall_batch` | 906.11 | 252.74 | 3.59× |
| `bench_recorder_pushover` | 174.96 | 57.98 | 3.02× |
| `bench_recorder_nodes_loop` | 197.38 | 112.42 | 1.76× |
| `bench_recorder_nodes_batch` | 197.67 | 111.74 | 1.77× |
| `strut_recorder_tcl_loop` (OpenSees Tcl) | 14.79 | 32.34 | 0.46× |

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
| MegaTall with Strut Hybrid (8 cores + GPU, experimental) | Hybrid took 99.77 s versus 108.98 s on eight CPU threads. | One run with 10 gravity and 400 earthquake steps, including startup and three grouped recorders. Calibration and warmup ran before timing. [MegaTall results](#large-models) |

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

Each sample measures wall time from engine process startup through analysis
and recorder output. OpenSees runs Tcl directly, and Strut uses the prebuilt
binary. For JSON-authored cases, OpenSees runs emitted Tcl and Strut reads JSON.
Tcl workloads use staged bundles. Live and domain replay follow the case manifest.
OpenSeesMP wall time includes its MPI launcher.

The summaries report median and minimum wall times in seconds. The secondary
`analysis_us` metric is the median time spent in OpenSees `analyze` and `eigen`
or the Strut solve phase, where available. These phases can include recorder work.

### Wall time or compute-only?

Wall time with recorders is what users experience, so it is the default and
the only timing we publish against OpenSees.

Recorder output can hide changes in element, material or solver time.
For instance, OpenSees calculates reactions over the whole domain for each
reaction recorder. MegaTall groups the 116 base nodes in one recorder.

`--compute-only` disables recorders on both engines and reports median and
minimum analysis time: OpenSees's `analyze` and `eigen` calls and Strut's
solve phase. Use it when optimizing or bisecting a specific part of the
solver, and when checking that work for regressions. Compare compute-only
runs only with each other, on the same machine, and confirm a win in wall time
before publishing it. Live Tcl replay cases have no separate solve timer, so
this mode skips them.

```bash
# Run one case on both engines.
uv run scripts/run_benchmarks.py --compute-only --engine both --cases elastic_beam_cantilever

# Run in the baseline and candidate checkouts, respectively, with the same settings.
uv run scripts/run_benchmarks.py --compute-only --engine strut --cases force_beam_column2d_fiber_cantilever --repeat 5 --output-root /tmp/strut-baseline --no-archive
uv run scripts/run_benchmarks.py --compute-only --engine strut --cases force_beam_column2d_fiber_cantilever --repeat 5 --output-root /tmp/strut-candidate --no-archive
uv run scripts/compare_benchmarks.py /tmp/strut-baseline/summary.json /tmp/strut-candidate/summary.json

# Profile the final Strut sample.
uv run scripts/run_benchmarks.py --compute-only --engine strut --cases force_beam_column2d_fiber_cantilever --profile benchmark/speedscope
```

### Case selection

The default validation suite skips cases whose manifest sets a
`benchmark_opt_in` reason, such as `opensees_megatall_building_model1_dynamiccpu`,
which runs 2,000 earthquake steps. Use `--include-opt-in` to add them to the
default suite or `--cases` to select one by name, path, or glob. The separate MegaTall
measurements use the shortened cases below.
The mega-tall builders export solver JSON from the native Tcl binary, then
select the stages and recorder set for the shortened model.
The exploratory report used one timed run per validation case and configuration.

```bash
STRUT_THREADS=8 uv run scripts/run_benchmarks.py --engine both --strut-single-thread --repeat 1 --warmup 0 --output-root benchmark/results-validation
uv run scripts/plot_markdown_benchmarks.py --results benchmark/results-validation/summary.json --preserve-large-models
```

A direct Tcl manifest can set `benchmark_skip` to a reason string. The runner
then leaves the case out and logs the reason. Use it when the two engines do
different work on the same script, so a pair of times would not be a
comparison. The two unconfined Ex9c sections are timed through the
moment-curvature retry sequence. Both engines record 24 rows before
the script exits the analysis after a convergence failure.

### Large models

The [earthquake benchmarks](earthquakes/README.md) add an 11-second published
slope, a scalable saturated embankment and a curved highway viaduct. Run
these opt-in cases separately from the default example suite.

**MegaTall building.** The headline benchmark uses 10 gravity steps and the
first 400 earthquake steps, covering 8 s of shaking. Both engines use the
same reconstructed model and synthetic ground motion. The
[MegaTall study](../docs/research/megatall-benchmark.md) explains the
duration, solver choices and separate 1,000-step accuracy check.
The case name counts all 410 steps. The commands below reproduce the
workloads and sample counts in the [README](../README.md#performance).

Both engines run generated Tcl with the three retained recorder commands from
[Model 1](https://opensees.berkeley.edu/wiki/index.php/Mega-Tall_Building_Benchmark_Models).
They write 116 vertical base reactions to `reaction.txt`, 128 horizontal story
displacements to `storyx.txt` and 127 drift histories to `drift1.txt`.
The first two include time. The shortened benchmark still omits the three
whole-building displacement dumps. After timing, the runner checks the
dimensions and splits the three files into 371 histories for comparison.

Earlier results used one OpenSees recorder per node or drift pair and
Strut's JSON input. Splitting the reactions triggered 116 domain-wide
calculations per step in OpenSees (see `SRC/recorder/NodeRecorder.cpp`,
lines 547–552). The previous 122.1× eight-thread headline therefore does
not represent the original grouping. Regenerate both cases before comparing.

```bash
uv run scripts/build_megatall_benchmark_case.py --transient-steps 400
STRUT_THREADS=8 uv run scripts/run_benchmarks.py --engine strut --strut-single-thread --no-archive \
    --cases benchmark/.tmp/megatall_model1_410steps/megatall_model1_410steps.json \
    --repeat 1 --warmup 0 --output-root benchmark/results-megatall-410steps
```

**OpenSees tuning.** For standard OpenSees we used the fastest solver and
numbering we tested on this tower and machine. The benchmark generator changes the OpenSees input
from Model 1’s `system SparseSYM` and `numberer RCM` to `system UmfPack`
and `numberer Plain` in both stages. Strut keeps the original settings.
We tested one and eight BLAS threads on the earlier 30-step earthquake. The best solver and
numbering can vary with the model and hardware.

UmfPack orders the equations internally.
On this tower, starting from Plain reduced the work in the first gravity
factorization from 172.5 to 136.7 billion floating-point operations compared
with RCM. Both runs keep the same integration scheme, convergence tests,
tolerances and fallback algorithms.

The runner sets both `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` for
standard OpenSees. The OS schedules threads without CPU pinning. Allow
about 49 minutes for the one-core run on a Ryzen 7 9800X3D. Its output
serves as the reference for [patched OpenSeesSP](#openseessp-on-megatall),
the eight-core baseline.

```bash
uv run scripts/build_megatall_benchmark_case.py --system UmfPack --transient-steps 400
case=megatall_model1_410steps_umfpack
uv run scripts/run_benchmarks.py --engine opensees --no-archive --repeat 1 --warmup 0 \
    --cases "benchmark/.tmp/$case/$case.json" --opensees-threads 1 --output-root benchmark/results-umfpack
```

For Hybrid, [build the GPU solver](#when-the-gpu-helps) and use the Tcl input
from the Strut CPU run above. The command prepares the GPU and runs the
model once before timing. It checks the grouped files after each run and
writes the timed run's wall time in seconds to
`benchmark/results-megatall-410steps/hybrid-times.json`. Automatic
calibration can choose a different panel split on another machine.

```bash
HIP_VISIBLE_DEVICES=0 STRUT_GPU_VRAM_BUDGET_GIB=4 \
    MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=2147483648 \
    uv run scripts/gpu_guard.py --wait -- uv run --group gpu python benchmark/gpu/time_megatall_hybrid.py \
    --case benchmark/.tmp/megatall_model1_410steps/megatall_model1_410steps.json \
    --output-root benchmark/results-megatall-410steps --threads 8 --repeat 1
```

#### Earlier 30-step earthquake

The earlier benchmark used 10 gravity and 30 earthquake steps (0.6 s of
shaking). Omit `--transient-steps` to generate this shorter case.

The resource runner reports peak memory for a single Strut configuration.

```bash
uv run scripts/build_megatall_benchmark_case.py
STRUT_THREADS=8 uv run scripts/measure_megatall_resources.py \
    --input benchmark/.tmp/megatall_model1_40steps/megatall_model1_40steps.json \
    --compute-only --timeout-seconds 3600 --output-report benchmark/.tmp/megatall-8.json
```

For a CPU comparison between Strut revisions, feed the generated 40-step JSON
to each solver binary with recorders enabled. The
[paired CPU results](../docs/performance-log.md#element-sweeps-and-recorders-on-5c6fc05)
record analysis time and one-minute load from quiet runs, alongside byte
comparisons of all 371 files at one and eight threads.

**MegaTall with recorders.** On 2026-12-17 we timed revision `cb49b400`
on a Ryzen 7 9800X3D and Radeon RX 9070 XT. The table shows process wall time
in seconds, including input, analysis and output.
The hybrid run used 8 base workers, 8 factor workers and 2,940 GPU panels.
We excluded GPU calibration and a preliminary run to select the partition.

| Configuration | Run 1 | Run 2 | Run 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| OpenSees 3.8.0, 1 core | 229.954 | 229.608 | 229.657 | 229.657 |
| Strut, 1 core | 26.838 | 26.873 | 26.761 | 26.838 |
| OpenSees 3.8.0, 8 cores | 159.407 | 159.756 | 159.250 | 159.407 |
| OpenSeesSP 3.8.0, patched, 8 ranks | 34.387 | 34.385 | 33.784 | 34.385 |
| Strut, 8 cores | 10.094 | 9.898 | 9.776 | 9.898 |
| Strut Hybrid (8 cores + GPU, experimental) | 9.659 | 9.626 | 9.584 | 9.626 |

Each retained output set contained 40 rows and 14,840 response values.
All six standard OpenSees runs produced identical recorder files.
Two patched SP runs matched every value. In the other run, one drift
differed by `1e-13` (0.253 parts per million of peak drift). Strut's one-core
and eight-core outputs also agreed exactly. Compared with single-thread
Strut, the largest absolute difference divided by the peak for its group
was `1.45e-6` for OpenSees and `1.38e-11` for Hybrid. Against the previous
grouped OpenSees run with RCM, one drift changed by `1e-13` at the
recorded precision. All 40 steps still converged in 50 iterations.

#### OpenSeesSP on MegaTall

We built OpenSeesSP 3.8.0 from source for Linux x86-64. The pinned
[package crashes during MUMPS initialization](../docs/opensees-bugs.md#the-pinned-mpi-builds-fail-on-the-published-mumps-examples).
The build script uses matching MUMPS headers and libraries and separates
the two METIS versions. It also applies a [local source patch](OpenSees/sp-nodal-graph.patch)
to [preserve transformed nodal mass terms](../docs/opensees-bugs.md#openseessp-can-drop-transformed-nodal-mass-terms).
The chart labels this build **OpenSeesSP (8 cores, patched)**.
We chose Mumps, RCM and eight MPI ranks with one BLAS thread each.
OpenSeesSP used METIS to partition the model automatically. We did
not assign elements or floors to ranks or pin ranks to specific cores.

After generating the standard one-core run above, run these commands from
the repository root with GCC, Git, curl and uv installed. Each invocation
needs a fresh results directory.

```bash
source scripts/opensees_env.sh
sp=$(benchmark/OpenSees/build_sp.sh benchmark/.tmp/sp)
case=megatall_model1_410steps_umfpack
uv run python benchmark/OpenSees/run_sp.py --solver "$sp" \
    --mpiexec "$(strut_opensees_ready_prefix)/bin/mpiexec" --repeat 1 --timeout 3600 \
    --input "benchmark/results-umfpack/tcl/$case/model.tcl" \
    --reference "benchmark/results-umfpack/opensees/$case" --output-root benchmark/results-sp
```

SP uses the same solver and numbering in both stages, with `wipeAnalysis` after `loadConst` to
release the gravity solver before creating the transient solver. The model,
loading, time steps and convergence tests stay the same. The timer includes
MPI startup, analysis, output and reconstruction. It excludes the build and
the comparison against the reference.

SP warns against using DriftRecorder and returned only 21 of 127 drifts
in our first gravity step. We kept the grouped reaction recorder and saved
horizontal node displacements at 17 significant digits. The runner restores
story order and calculates each drift as `(uJ - uI) / abs(zJ - zI)` before
rounding to the original six significant digits. It checks every row and
writes `summary.json`. A maximum error above 10 parts per million of any
recorder group's reference peak fails the run.

To reproduce the failure, build with `OPENSEES_SP_NODAL_GRAPH=0` and use
a separate output directory. With the library fixes alone, all gravity
responses matched, but earthquake drift differed by 1.16% of peak and
story displacement by 0.476%. We excluded these runs from the chart.

#### MegaTall with 600 earthquake steps

The longer eight-core comparison uses 10 gravity steps and 600 earthquake
steps. It covers 12 s of shaking, including the largest input pulse at
11.38 s. The following commands use the patched `$sp` executable from above
and compare SP directly with Strut's grouped output. The SP runner reads
the step count from the generated Tcl and checks all 610 rows. Allow more
than the default 600 s timeout for SP.

```bash
case=megatall_model1_610steps
out=benchmark/results-megatall-610steps
uv run scripts/build_megatall_benchmark_case.py --transient-steps 600
STRUT_THREADS=8 uv run scripts/run_benchmarks.py --engine strut --no-archive \
    --cases "benchmark/.tmp/$case/$case.json" --repeat 1 --warmup 0 --output-root "$out"
uv run scripts/build_megatall_benchmark_case.py --transient-steps 600 --system UmfPack
uv run scripts/json_to_tcl.py "benchmark/.tmp/${case}_umfpack/${case}_umfpack.json" "$out/umfpack.tcl"
uv run python benchmark/OpenSees/run_sp.py --solver "$sp" \
    --mpiexec "$(strut_opensees_ready_prefix)/bin/mpiexec" --repeat 1 --timeout 3600 \
    --input "$out/umfpack.tcl" --reference "$out/strut/$case" --output-root "$out/sp"
```

#### MegaTall analysis timing

Run the shorter case (10 gravity and 30 earthquake steps) on eight CPU
threads and on the experimental hybrid solver.

```bash
HIP_VISIBLE_DEVICES=0 STRUT_GPU_VRAM_BUDGET_GIB=4 \
    MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=2147483648 \
    uv run benchmark/gpu/run_megatall.py benchmark/.tmp/gpu-run --threads 8 --repeat 12
```

The runner builds both executables, prepares the GPU before the first sample
and alternates which backend runs first. It times analysis with recorders off.
It checks all 40 factorizations against the selected plan, including a
[CPU factorization chosen by GPU calibration](../docs/gpu.md#worker-and-partition-calibration).
Separate runs compare all 40 rows in each of the 371 recorders. The new output
directory receives solver logs and `summary.json`. On NVIDIA, select the
device with `CUDA_VISIBLE_DEVICES`.

The GPU evaluates eligible Steel02, Concrete01 and Concrete02 fiber groups
while the CPU assembles other elements. The [placement rules](../docs/gpu.md#beam-fiber-sections)
keep small groups on the CPU.
In the [hybrid schedule](../docs/gpu.md#which-subtrees-can-run-together),
the GPU factors independent subtrees while CPU workers process other branches.
The GPU transfers the packed prefix to the host before the
workers finish the shared ancestors. Both backends solve on the CPU. The
[schedule](../docs/gpu.md#how-the-work-is-split) uses the same symbolic pattern
across stages when possible. The approach draws on
[concurrent CPU–GPU LDLᵀ](https://doi.org/10.1016/j.jocs.2024.102312) and
[GPU sparse Cholesky update techniques](https://doi.org/10.1109/SCW63240.2024.00098).

The report includes median analysis times, paired wins, panel counts for a
hybrid run and the speedup if numeric LDLᵀ were free. The register-resident
FP64 estimate assumes every operation runs on the GPU at the measured peak.
It excludes transfer costs and concurrent CPU work, so it cannot predict
hybrid performance.

**Ryzen 7 9800X3D and Radeon RX 9070 XT, default ordering.** On 2026-12-15
we timed 12 trials each at 8 and 13 workers, rotating through all six run
orders twice at each setting. To include a previous build, save its CPU executable outside
the build directory and pass `--baseline-cpu /path/to/saved/strut --repeat 12`.
For this measurement we waited for low background CPU usage before each
run. The times exclude parsing, model construction and recorder output.

| Workers | Solver | Median analysis | Median numeric LDLᵀ | Median triangular solves |
| ---: | --- | ---: | ---: | ---: |
| 8 | Merged CPU at `a94467de` | 8.072 s | 2.263 s | 0.881 s |
| 8 | Updated CPU | 7.460 s | 2.249 s | 0.654 s |
| 8 | Hybrid | 6.384 s | 2.018 s | 0.652 s |
| 13 | Merged CPU at `a94467de` | 8.124 s | 2.146 s | 0.883 s |
| 13 | Updated CPU | 7.333 s | 2.133 s | 0.655 s |
| 13 | Hybrid | 6.149 s | 1.855 s | 0.651 s |

Hybrid finished first in all 24 trials. With eight workers, it reduced
median analysis time by 20.9% relative to the merged CPU and 14.4% relative
to the updated CPU. With 13 workers the reductions were 24.3% and 16.2%.
The median paired saving against the updated CPU was 1.107 s with eight
workers and 1.176 s with 13.

The runner uses `STRUT_THREADS` or the solver’s default performance-core count. To reproduce the tuned result, add
`--threads 13` to the benchmark command and choose a fresh output directory.
For a regular solve on this machine, use `STRUT_THREADS=13` and
`--backend gpu`. The best setting can vary with the hardware and model.

The updated CPU and hybrid share parallel forward substitution, batched
matrix assembly and reduced copying of Newmark matrices. Hybrid also ran
84,930 section instances (4,076,640 padded Steel02 slots) on the GPU.
The GPU factored 2,940 of 17,362 panels in each of 40 factorizations.
Across all 371 recorder files the worst scaled error against the merged
CPU was `1.17e-10` for hybrid and zero for the updated CPU.

A separate six-trial comparison at 13 workers isolated the GPU work.
Median analysis took 7.348 s on the updated CPU, 7.155 s with GPU
factorization alone (`STRUT_GPU_STEEL=0`), and 6.245 s with both
optimizations. Overlapping Steel02 evaluation with the rest of assembly
saved 0.910 s in that comparison.

#### Calibration experiments

The following experiments used local builds with [expanded calibration](../docs/gpu.md#worker-and-partition-calibration).
The [400-step wall-time comparison](../README.md#performance) used eight factor workers. The 6.012 s
result below measures **hybrid analysis only**. The CPU-only baseline used
eight workers without automatic CPU calibration.

**Five-shape calibration on Model1, 40 steps.** On a Ryzen 7 9800X3D and
RX 9070 XT, cold machine calibration took 16.02 s. A cached launch took
0.15 s. The machine picked eight workers for assembly, triangular solves
and material calibration. The model then compared CPU and hybrid
factorization on the first stiffness matrix. Times below are median
milliseconds over three factorizations after one warmup, including row
scaling, transfers and synchronization.

| Factor workers | CPU only | 1,360 GPU panels | 2,940 GPU panels | 7,327 GPU panels |
| --- | ---: | ---: | ---: | ---: |
| 6 | 69.41 | 64.89 | 58.51 | 82.87 |
| 8 | 55.81 | 52.65 | 51.60 | 82.20 |
| 10 | 56.74 | 52.24 | **48.88** | 81.40 |

The first analysis including the tree sweep took 9.45 s. The benchmark
ran that warmup separately. In three alternating compute-only pairs, the
median was 7.775 s on eight CPU workers and 6.012 s with automatic GPU
placement (22.7% less analysis time). Hybrid won all three pairs. It used
ten factor workers and 2,940 of 17,362 panels on the GPU, plus GPU fiber
and shell evaluation. All 371 recorder files agreed with the CPU within
a worst scaled error of `1.09e-10`. A separate test of the CPU factor
choice with GPU materials gave `1.05e-10`. These measurements describe
one machine and one model. See [GPU calibration](../docs/gpu.md) for the
synthetic workloads, cache keys and override behavior.

**Earlier two-lattice calibration on Model1, 40 steps.** On the Ryzen 7 9800X3D
and RX 9070 XT, the machine calibration took 6.28 s and selected 13 CPU
workers. The 10%, 18%, 30% and 45% work budgets yielded three distinct
valid cuts on this tree. Each cell below is the median of three numeric
factorizations of the first matrix after warming that cut, including
transfers and synchronization. Panel counts are out of 17,362 and do
not represent percentages of work.

| CPU workers | 1,360 GPU panels | 2,940 GPU panels | 7,327 GPU panels |
| --- | ---: | ---: | ---: |
| Automatic (13) | 49.45 ms | **45.36 ms** | 82.03 ms |
| Fixed 8 | **53.20 ms** | 53.48 ms | 83.54 ms |
| Fixed 13 | 49.19 ms | **45.86 ms** | 81.93 ms |

The two smaller cuts were close at eight workers. The largest cut took
about 81% longer than the winner in automatic mode. These are samples
from one sweep per setting. After warming the model separately, three
rotating compute-only runs per setting reused the cached winners. Median
analysis took 5.987 s with automatic selection, 6.157 s with eight and
6.055 s with 13. In a separate recorder check at 13 workers, all 371
files matched the CPU within a worst scaled error of `1.10e-10`.

In a separate CPU-only sweep with recorders, the median wall times of
three runs each were 8.975, 8.824, 8.782, 8.763, 8.761 and 9.492 s for
8, 10, 12, 13, 14 and 16 workers respectively. All 371 files matched
the eight-worker reference exactly. The CPU-only default is unchanged.

#### Installed wheel with mixed sections

A separate test used the generic
x86-64-v3 wheel, a cached GPU plugin, eight workers and full recorder output.
The medians of three runs in rotating order were 10.293 s for CPU, 8.530 s for
hybrid with `STRUT_GPU_FIBERS=steel`, and 8.094 s for hybrid with the default
`auto` policy. Compare these times within this test because the native builds
above use a different CPU target. Automatic placement added 3,720 mixed
Steel02 and Concrete01 instances to reach 88,650 instances. The worst scaled
recorder error for automatic placement was `1.17e-10`. See the
[material crossover measurements](gpu/fibers/README.md#section-crossover)
for how batch size affects placement.

**Calibrated wheel with layered shells.** On the same 40-step case with
eight workers, the x86-64-v3 wheel took 9.663 s on CPU, 7.989 s with hybrid
factorization and beam offload, and 7.653 s with automatic placement including
66,464 shell Gauss points. These are median analysis times from three runs
in rotating order with all 371 recorders. Median command wall times were
10.933 s, 9.374 s and 9.028 s respectively. The worst scaled error for
automatic placement was `1.20e-10`. We ran `strut --check-gpu` before timing
to exclude compilation and calibration. The checkout benchmark records
preparation separately under `gpu_setup` in `summary.json`.

To use NESDIS on both engines, pass the shared library from a 64-bit
CHOLMOD 5.3.4 installation with the Partition module enabled. The Mojo solver
calls the library directly.

```bash
uv run benchmark/gpu/run_megatall.py benchmark/.tmp/gpu-nesdis \
    --ordering-library /path/to/libcholmod.so.5
```

**Historical GPU-only factorization.** An earlier version on the Ryzen 7
9800X3D and Radeon RX 9070 XT gave the following times in one paired
compute-only run with CHOLMOD NESDIS.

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

To screen for exact reuse, choose a pattern with multiple tangents from the
trace reader's output. For example, when the earthquake is pattern 2, run
`uv run benchmark/gpu/trace_condensation.py benchmark/.tmp/replay/megatall.bin --pattern 2`.
This CPU check measures bitwise changes and bounds the fill from
eliminating invariant equations first. The [MegaTall results](../docs/research/megatall-next-speedup.md#eliminate-invariant-equations-first)
explain why a high fraction of unchanged entries can still be costly.

Build the replay executable. On a GPU host the device include path selects
the GPU factorizer; set `STRUT_REPLAY_GPU=1` and run through the guard to
replay on the GPU.

```bash
uv run mojo build -I "$(uv run scripts/mojo_target.py)" -I src/mojo -I src/mojo/gpu_targets/device -I benchmark/gpu \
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

**Synthetic 3D frames.** Both 1,728-DOF frames run 10 gravity steps and
40 earthquake steps at 0.01 s. Use the median of three trials.

```bash
uv run python scripts/gen_synthetic_case.py rc_frame3d --bays 5 --bays-z 5 --stories 8 --steps 40 \
    --system SparseSYM --gravity nodal --name rc_frame3d_force_5x5x8 \
    --output benchmark/.tmp/rc_frame3d_force_5x5x8/rc_frame3d_force_5x5x8.json
uv run python scripts/gen_synthetic_case.py rc_frame3d --bays 5 --bays-z 5 --stories 8 --steps 40 \
    --system SparseSYM --gravity nodal --element dispBeamColumn3d --geom-transf PDelta \
    --name rc_frame3d_disp_pdelta_5x5x8 \
    --output benchmark/.tmp/rc_frame3d_disp_pdelta_5x5x8/rc_frame3d_disp_pdelta_5x5x8.json
STRUT_THREADS=8 uv run scripts/run_benchmarks.py --engine both --strut-single-thread --no-archive --repeat 3 --warmup 0 \
    --cases benchmark/.tmp/rc_frame3d_force_5x5x8/rc_frame3d_force_5x5x8.json,benchmark/.tmp/rc_frame3d_disp_pdelta_5x5x8/rc_frame3d_disp_pdelta_5x5x8.json \
    --output-root benchmark/results-synthetic
```

The runner takes a generated case only as `<name>/<name>.json`.

### Do the large models match OpenSees?

The [400-step benchmark](../docs/research/megatall-benchmark.md#the-400-step-benchmark)
agreed within 4.86 parts per million of each recorder group’s peak. For the
shorter checks below, `scripts/parity_report.py` runs both engines and divides
the largest difference in each recorder group by its peak value.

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

The 30-step MegaTall parity check uses OpenSees with `UmfPack` and a
tolerance of `1e-7`. The timings keep `NormDispIncr 0.05` in both engines.
Serial OpenSees uses UmfPack + Plain, patched SP uses Mumps + RCM and
Strut uses SparseSYM + RCM. In a separate
[1,000-step accuracy check](../docs/research/megatall-benchmark.md#the-1000-step-check),
both UmfPack orderings agreed closely with Strut at the timing tolerance.
Their largest drift difference from a tighter solve was 0.0388% of peak.
OpenSees with the model's original SparseSYM + RCM settings diverged
sharply at step 413.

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
  --engine opensees --repeat 1 --warmup 0
```

The Tcl recorder-loop case records displacements and axial forces over 200
`analyze 1` calls.

```sh
uv run scripts/run_benchmarks.py --engine both --cases strut_recorder_tcl_loop
```

## Results

- `benchmark/results/` contains the latest run (summary plus last-run outputs).
- Compute-only runs write to `benchmark/results-compute/`. Wall-time runs with `--profile` write to `benchmark/results-profile/`. Profiling runs default to `--no-archive`.
- `--profile` builds and reuses a dedicated `build/strut/strut_profile` binary, so switching between normal and profiled runs does not overwrite the default solver.
- `--profile <DIR>` writes a `<case>.speedscope.json` file for the final Strut sample when supported by its input mode.
- The final sample's recorder files are under `benchmark/results/<engine>/<case>/` (or the corresponding `results-profile` directory).
- `metadata.json` records machine, build and run metadata, including the OpenBLAS and OpenMP thread limits set by `--opensees-threads` (default 1, per rank for OpenSeesMP).
- `uv run scripts/compare_benchmarks.py` compares two `summary.json` files and can fail on regressions or unmet improvement targets.
- Use `--min-regression-us` to ignore tiny absolute timing swings on very small cases.
- `phase_summary.csv` records per-case phase timing columns (parse/model-build/assembly/solve/output).
- `phase_rollup.csv` records phase-level aggregates (mean/median/min/max).
- `benchmark/archive/` contains timestamped summary snapshots.
- Run `uv run run_tests.py` for parity validation.
- The runner prints progress per case and pass.
- `--engine both` runs OpenSees and Strut and is the default. Use `--mp` or `--engine all` to add OpenSeesMP.
- Default runs benchmark all enabled cases in `tests/validation/` on the selected engines.
- `--include-disabled` adds disabled validation cases to the default run.
- Benchmark participation is controlled by case selection plus `enabled`, not by a separate `status` flag.

Both directories are ignored by git.

## Plots

The plot helper requires matplotlib:

```bash
uv run scripts/plot_benchmarks.py --output benchmark/results/plots.pdf
uv run scripts/plot_markdown_benchmarks.py --output docs/benchmark-opensees-examples.md
uv run scripts/plot_markdown_benchmarks.py --mp --output docs/benchmark-opensees-examples.md
uv run scripts/plot_markdown_benchmarks.py --results benchmark/results-validation/summary.json \
    --large-results benchmark/results-megatall-410steps/summary.json \
    --large-results benchmark/results-synthetic/summary.json \
    --umfpack-results benchmark/results-umfpack/summary.json \
    --sp-results benchmark/results-sp/summary.json \
    --hybrid-times benchmark/results-megatall-410steps/hybrid-times.json
```

Benchmark PDFs use a log-scale y-axis for both recent-case and archive charts.
The Markdown report groups cases by source family and OpenSees wall time.
It counts cases that finish in under 1 s on every measured engine and leaves
them out of the charts, tables, and validation suite total. Cases with no
timings stay listed. The slowdown table sorts published cases by extra Strut
time. Pass `--preserve-large-models` to reuse the large-model timings from a
previous wall-time report. When refreshing MegaTall, the generator also
keeps the historical 40-step “Solver JSON as Python” subsection.
Pass `--mp` to include OpenSeesMP.

To refresh the README, full report and both themes of the tower charts together,
run the [default validation suite](#case-selection), [the tower configurations](#large-models)
and the two synthetic 3D frames above. Use the same Strut revision and thread count.
Match the repeat count across tower configurations (one or three). The
frames and validation suite may use different repeat counts. From the
repository root, run

```bash
scripts/docs/update_benchmarks.sh
```

The updater reads five `summary.json` files and the Hybrid wall times from the output directories above. It rewrites only the two marked benchmark sections in the README.
The “up to” headline rounds the largest one-core speedup across MegaTall and both 3D frames to the nearest whole number. The table reports each speedup to one decimal place. To redraw only the README charts from the current table, run
`uv run scripts/docs/plot_readme_benchmark.py`.

The MegaTall chart pairs the CPU times by core count and compares Hybrid with eight-core OpenSeesSP. The summary table omits multi-core speedups for cases without a matching OpenSees timing.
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
| `STRUT_FIBER_DEFER_HISTORY=0\|1` | Force banked trial history (`0`) or recomputation at commit (`1`) for 3D Steel02, Concrete01 and Concrete02 fibers. When unset, recompute once their combined padded banked state reaches two thirds of the last-level cache. Concrete02 retains its trial stress and tangent banks. Strut reads the Linux CPU 0 L3 size and assumes 32 MiB if it is unavailable. |
| `STRUT_EIGEN_SOLVER=dense` or `sparse` | Force the dense or the partial sparse eigensolver for `eigen` and modal damping. By default the sparse one runs from 64 free DOFs up when at most a quarter of the modes are requested. `sparse` drops the size limit only. |
| `STRUT_VERBOSE=1` | Print sparse LDLT statistics (ordering, factor size, flops) or why the solver fell back. |
| `STRUT_DUMP_SPARSE_PATTERN=path` | Write the lower-triangular CSC pattern of the first sparse system, for `build/strut/sparse_ldlt_bench --pattern path`. |

Threaded element sweeps compute in parallel and scatter serially in element order, so
results are bit-identical for any thread count.

Run the 3D Concrete02 history crossover sweep with
`uv run scripts/bench_fiber_history_crossover.py --threads 1,4,8 --check`.
It alternates forced layouts and compares recorder bytes. The check fails if
the automatic choice is more than 5% slower than the other layout at any size.
