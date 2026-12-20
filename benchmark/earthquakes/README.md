# Earthquake benchmarks

Each solver invocation has a **1,000 s wall-time limit** in `run_benchmarks.py`. A timeout fails the sample. Queue time, retries by external schedulers and separate samples are outside this limit.

Run these explicitly from the repository root. The generators write standalone
Tcl and a direct Tcl manifest under `benchmark/.tmp/`. Generation and input
staging are outside the timed region. The measured wall time includes model
construction, gravity, shaking and recorder output.

```sh
uv run scripts/setup_reference_data.py
uv run python scripts/build_mojo_solver.py
bridge=$(uv run scripts/build_earthquake_benchmark.py bridge --size small)
soil=$(uv run scripts/build_earthquake_benchmark.py embankment --size small)
uv run scripts/run_benchmarks.py --cases "$bridge,$soil" --engine both \
    --opensees-threads 1 --repeat 1 --warmup 0 --no-archive \
    --output-root benchmark/.tmp/earthquake-results
```

Use `--size small`, `medium`, `large` (default) or `xl`. The size sets the
discretization and duration or time step. For a quick pilot, add `--steps 100`
to the generator. This takes a prefix with the preset time step and keeps the
same gravity stage. The pilot has a separate case name. For a full one-core
OpenSees run of the large cases use

```sh
bridge=$(uv run scripts/build_earthquake_benchmark.py bridge)
soil=$(uv run scripts/build_earthquake_benchmark.py embankment)
uv run scripts/run_benchmarks.py --cases "$bridge,$soil" --engine opensees \
    --opensees-threads 1 --repeat 1 --warmup 0 --no-archive \
    --output-root benchmark/.tmp/earthquake-large
```

The thread option limits OpenMP and OpenBLAS. For CPU affinity on Linux,
prefix the benchmark command with `taskset -c 3` using an available core.
Each invocation cleans its output directories. Use a distinct output root
when keeping multiple runs. The runner reports timings and completion.
For a separate recorder comparison use `uv run scripts/run_case.py "$bridge"`
or `uv run scripts/run_case.py "$soil"`. A completed timing run alone does
not establish numerical parity.

## Input motion

Both generators use the 1954 Northern Calif-03 earthquake recorded at
Ferndale City Hall. The pinned [OpenSeesPy examples](https://github.com/zhuminjie/OpenSeesPyDoc/tree/ce0d8f1ded3c722119c44d5b3a2073c9dce47828/pyExamples/GM)
supply the 44° and 314° components (GM11 and GM21). The original records
have 8,000 samples spaced 0.005 s apart. Accelerations in g are multiplied by
9.80665. The bridge uses both horizontal components. The embankment uses
the integral of the 44° component, computed by the trapezoidal rule at the
original sample spacing with zero initial velocity. Inputs are interpolated
linearly onto the preset clock. The strongest accelerations occur around
6.9–7.1 s. A short prefix is useful for measuring setup and initial solves
but misses the most nonlinear part of the response.

## Published slope

```sh
uv run scripts/run_benchmarks.py --engine opensees --opensees-threads 1 \
    --cases benchmark/earthquakes/slope/direct_tcl_case.json \
    --repeat 1 --warmup 0 --no-archive --output-root benchmark/.tmp/slope-2200-os
```

This runs the [McGann and Arduino slope](../../scripts/slope_recon/README.md)
with its own velocity record, 30 gravity steps and 2,200 nominal steps of
0.005 s. The original script can halve the step on failure. Check that the
dynamic histories reach 10.995 s (the last sampled step) before using a timing. Allow several GB for
the full-field stress and strain recorders. The existing 200-step validation
case is unchanged.

## Generated models

These are synthetic workloads for solver comparisons. They have no
site-specific calibration and do not reproduce a particular test or bridge.
The design references are [MSBridge](https://soilquake.net/msbridge/) for
multi-span bridge analysis and the [LEAP-UCD-2017 simulations](https://link.springer.com/chapter/10.1007/978-3-030-22818-7_21)
for coupled soil response. In particular, the embankment geometry, sand law
and input motion differ from LEAP.

| Preset | Bridge spans × panels per span | Bridge steps | Embankment quadUP elements | Embankment steps |
| --- | ---: | ---: | ---: | ---: |
| small | 3 × 4 | 500 | 66 | 900 |
| medium | 10 × 6 | 1,500 | 600 | 950 |
| large | 24 × 12 | 3,000 | 4,160 | 1,800 |
| xl | 36 × 16 | 2,000 | 12,144 | 1,200 |

**Bridge.** Each 32 m span has a 12 m wide ShellMITC4 deck with four
panels across, two longitudinal girders and transverse diaphragms. Twin
variable-height reinforced concrete shafts have fiber sections, P-Delta
transformations and elastic cap beams. Oriented zero-length springs
represent bilinear bearing shear, with equivalent springs for the pile
groups and abutments. There are no explicit piles or soil continuum.
After ten static gravity increments, the model holds gravity constant and
applies bidirectional uniform acceleration for 20 s (small and medium),
15 s (large) or 10 s (xl). The six histories at
the middle bent cover deck and toe displacement, bearing force and
deformation, pier base section force and deformation (including curvature)
and foundation reaction. Units are N, m and s.

**Embankment.** A 7 m high drained elastic fill with a 12 m crest rests
on an 80 m wide, 18 m deep foundation. The saturated foundation uses
PressureDependMultiYield02 for dense basal and looser upper sand layers,
coupled displacement and pore pressure, tied lateral boundaries and
distributed horizontal viscous dashpots at the base. The velocity is
treated as an incident wave with twice the tributary impedance applied
as a load factor. Elastic and plastic gravity stages precede shaking at
0.01 s per step. The first recorder row at time zero is the consolidated
state. Subtract it from later rows to obtain settlement or excess pore
pressure. Recorders sample displacements, horizontal accelerations,
pore pressures and stresses. Units are kN, m, s and kPa.

Compare engines using the same preset and step count. Changing presets
changes the physical or numerical model, so a size sweep is not a
mesh-convergence study. The shorter windows on the finest meshes retain the main shaking and
leave headroom below the time limit. Runtime depends on the hardware and
nonlinear iteration count.
