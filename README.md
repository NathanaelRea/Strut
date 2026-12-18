# 🔥 Strut 🔥

<!-- readme-benchmark-intro:start -->
**Nonlinear structural analysis, about 10× faster than OpenSees on one core.**

On the [MegaTall benchmark](#performance), Strut was 8.6× faster than OpenSees on one core and 3.5× faster than patched OpenSeesSP on eight cores. Speedups vary by model.
<!-- readme-benchmark-intro:end -->

Run Strut from the command line or Python. The optional GUI shows forces, drift and displacement as the analysis runs.

<img src="docs/images/gui/tower-systems.png" alt="Close-up of a megatall tower in Strut, with the core, outriggers and belt trusses coloured by structural system">

## Install

Install the engine and GUI on Linux x86-64 with AVX2, or follow the [Windows setup guide](docs/windows.md).

```bash
uv tool install strut-fea
```

The wheel runs immediately without a compiler. Strut selects the bundled x86-64-v3 or x86-64-v4 solver for your CPU. The CLI and Python API share the same library. Run `strut calibrate` if you want to measure scheduling and memory performance on your machine.

For experimental GPU acceleration, see [installing the GPU extra](docs/gpu.md#install-the-optional-gpu-toolchain).

## Quick start

```bash
strut model.tcl       # Run an OpenSees script without the GUI
strut gui model.tcl   # Open the same script in the GUI
strut gui             # Choose a Tcl or Python model in the GUI file picker
```

[Standalone CLI](https://github.com/NathanaelRea/Strut/releases) · [Build from source](gui/README.md#run-from-source)

## GUI

Open the local URL printed by `strut gui`. The GUI runs your Tcl and OpenSeesPy scripts unchanged. It calls the Strut CLI directly for Tcl and routes OpenSeesPy imports to Strut’s Python API. Both use the same multithreaded solver.

Only open trusted scripts. Inspecting a model executes its code.

Find the storey with the largest drift, then scrub through the load history to see when it happened. The model, shear, overturning moment and displacement plots follow the same step.

<img src="docs/images/gui/tower-storeys.png" alt="Twelve-storey frame at step 50 with storey shear, overturning moment, local drift and translation plotted against height">

Select a column to see its fibre section in the Inspector. In the Model tree, select a material to preview its stress–strain curve or double-click it to jump to its definition in the script.

<img src="docs/images/gui/fibre-section.png" alt="Model tree and Steel02 stress–strain preview on the left, an eight-storey frame in the centre and the selected column’s 582 fibres in the Inspector on the right">

You can also inspect member end forces and trace a recorded fibre’s stress–strain loop. [GUI guide](gui/README.md)

## Engine

Strut’s [Mojo](https://www.modular.com/mojo) solver handles static, transient and modal analysis. It parallelizes element calculations without requiring you to partition the model.

For Tcl, replace `OpenSees model.tcl` with `strut model.tcl`. Recorder output goes to `model/` by default. Use `--output` to choose another directory.

To run Python scripts outside the GUI, install `strut-fea` in your project and change one import.

```diff
- import openseespy.opensees as ops
+ import strut.opensees as ops
```

[Supported commands](docs/supported-commands.md) · [Python parity tests](docs/harness.md#openseespy-drop-in-parity) · [Independent verification](docs/verification.md) · [Six worked comparisons](docs/engine-comparisons.md) · [GPU backend](docs/gpu.md)

Strut is experimental. Validate results against a known solution before relying on them for design or research.

## Performance

Run `strut optimize --show` to inspect CPU detection and cached settings. The [tuning guide](src/mojo/tuning/README.md) explains calibration, local builds and solver defaults.

<!-- readme-benchmark-performance:start -->
On eight CPU cores, Strut took **9.90 seconds** and patched OpenSeesSP took **34.4 seconds** to run 10 gravity steps and 0.6 seconds of shaking on a 162,624-DOF tower. [Strut Hybrid (8 cores + GPU, experimental)](docs/gpu.md) took **9.63 seconds** with a Radeon RX 9070 XT and eight CPU workers. At tight tolerances, the tower and both frame models [matched OpenSees within 10 parts per million](benchmark/README.md#do-the-large-models-match-opensees).

**We tuned the original MegaTall input for the fastest matching OpenSees runs we found.** On one core, we changed SparseSYM and RCM to UmfPack and Plain. On eight cores, we used [a patched OpenSeesSP 3.8.0 build](benchmark/README.md#openseessp-on-megatall) with Mumps and RCM on eight MPI ranks. METIS partitioned the model automatically. SP records grouped reactions and node displacements. We include the time to reconstruct story displacements and drifts. Strut kept SparseSYM and RCM. All runs use the same loads, time steps and convergence criteria.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme-benchmark-dark.svg">
  <img alt="Mega-tall building, 162,624 DOFs, wall time with recorders for 40 steps. One core, OpenSees 229.7 s and Strut 26.8 s (8.6x faster). Eight cores, OpenSeesSP (8 cores, patched) 34.4 s and Strut 9.90 s (3.5x faster). Strut Hybrid (8 cores + GPU, experimental) 9.63 s (3.6x faster than eight-core OpenSeesSP)." src="docs/images/readme-benchmark-light.svg">
</picture>

| Model | OpenSees (1 core) | Strut (1 core) | OpenSeesSP (8 cores, patched) | Strut (8 cores) | Strut Hybrid (8 cores + GPU, experimental) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mega-tall building, 162,624 DOFs | 229.7 s | 26.8 s (**8.6x**) | 34.4 s | 9.90 s (**3.5x**) | 9.63 s (**3.6x**) |
| 3D fiber frame, force-based, 1,728 DOFs | 5.63 s | 0.604 s (**9.3x**) | — | 0.243 s | — |
| 3D fiber frame, displacement-based with P-Delta, 1,728 DOFs | 5.85 s | 0.608 s (**9.6x**) | — | 0.249 s | — |
| Validation suite, 53 cases taking at least 1 s, total | 579.5 s | 215.8 s (**2.7x**) | — | 180.0 s | — |

Median wall time over three runs. CPU speedups compare equal core counts. Hybrid uses eight-core OpenSeesSP as its baseline. We tuned OpenSees and calibrated Hybrid before timing. Times include startup, model construction, analysis and output. A dash means no timing was collected. We measured MegaTall on 2026-12-17 with Strut [`cb49b400`](https://github.com/NathanaelRea/Strut/commit/cb49b400aad5d846981d211dd9c4aaa591292741). Other cases used [`b3938d62`](https://github.com/NathanaelRea/Strut/commit/b3938d624daf0c09aea5b929faf0414312a6c9c5).
<!-- readme-benchmark-performance:end -->

**[Why Strut is fast](docs/why-strut-is-fast.md)** explains the solver and the cost of recording reactions. The benchmark asks OpenSees for 116 support reactions separately, which triggers 116 whole-building calculations per step. The reconstructed Tcl groups them in one request.

[Run the benchmarks](benchmark/README.md#runner) · [Full report](docs/benchmark-opensees-examples.md) · [History](https://nathanaelrea.github.io/Strut/) · [Performance log](docs/performance-log.md)

<details>
<summary>Optional numerical libraries</summary>

Frame analyses use Strut's native solvers by default. For comparisons with
OpenSees, set `STRUT_LAPACK_LIBRARY` to the path of its LAPACK or OpenBLAS
shared library before starting Strut. This selects LAPACK for the supported
frame solves and preserves the original order of 2D fiber contributions.
It costs more time and memory than combining fibers at the same depth.
Roundoff can change the convergence history of nonlinear models.

The standalone CLI and Python wheel can use system OpenBLAS for RockingBC
contact solves, system UMFPACK for RockingBC models using `system UmfPack`,
and system ARPACK for the default generalized RockingBC eigenproblem.
Static load control with transformed multipoint constraints can use system
SuperLU for `SparseGeneral` to preserve the reference pivoting and reactions.
On Ubuntu 24.04 or 26.04, install `libopenblas0-pthread`, `libumfpack6`, and
`libarpack2t64`. Ubuntu 24.04 also provides `libsuperlu6`. Strut currently
supports sequential SuperLU 5 and 6. On Ubuntu 22.04, install `libopenblas0-pthread`,
`libumfpack5`, `libsuperlu5`, and `libarpack2`. Strut uses its native solvers when a
system library is unavailable. The pinned OpenSees reference's RockingBC
force and contact histories are sensitive to the numerical library and
its selected BLAS kernel.

Set `STRUT_SUPERLU_REUSE_TREE=1` to reproduce the reference's symbolic ordering
when equations are removed during native static LoadControl analysis with the
same SparseGeneral system. Reusing the older elimination tree can produce an
inaccurate linear solution. By default Strut computes fresh symbolic ordering
after a resize.

For parity tests, `uv run run_tests.py` also builds sequential SuperLU 6.0.1
with its internal BLAS kernels in the user cache. This requires a C compiler
and Make on the first run. To run Tcl parity directly with pytest, prepare
the same library with `uv run scripts/setup_superlu.py`. The Tcl and
OpenSeesPy documentation comparisons select the BLAS and LAPACK libraries
of their respective reference distributions for the Strut subprocess.

</details>

## License

The [GUI](gui/) is [MIT licensed](gui/LICENSE). See the [engine terms](COPYRIGHT.md) and [third-party notices](THIRD_PARTY_NOTICES.md).
