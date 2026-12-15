# 🔥 Strut 🔥

**Nonlinear structural analysis, 113× faster than OpenSees on MegaTall.**

On a [162,624-DOF tower benchmark](#performance), Strut took 9.25 seconds on eight threads versus 1,047.8 seconds in OpenSees. Speedups vary by model.

Run Strut from the command line or Python. The optional GUI shows forces, drift and displacement as the analysis runs.

<img src="docs/images/gui/tower-systems.png" alt="Close-up of a megatall tower in Strut, with the core, outriggers and belt trusses coloured by structural system">

## Install

Install the engine and GUI on Linux x86-64 with AVX2, or follow the [Windows setup guide](docs/windows.md).

```bash
uv tool install strut-fea
```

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

[Supported commands](docs/supported-commands.md) · [Python parity tests](docs/harness.md#openseespy-drop-in-parity) · [Six worked comparisons](docs/engine-comparisons.md) · [GPU backend](docs/gpu.md)

Strut is experimental. Validate results against a known solution before relying on them for design or research.

## Performance

On a 162,624-DOF tower, 10 gravity steps and 0.6 seconds of shaking took **9.25 seconds** on eight threads versus **1,047.8 seconds** in OpenSees. At tight tolerances, the tower and both frame models [matched OpenSees within 10 parts per million](benchmark/README.md#do-the-large-models-match-opensees).

<!-- Regenerate after editing the table below: uv run scripts/docs/plot_readme_benchmark.py -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme-benchmark-dark.svg">
  <img alt="Mega-tall building, 162,624 DOFs, wall time with recorders for 40 steps: OpenSees 1047.8 s, Strut on 1 thread 25.65 s (40.9x faster), Strut on 8 threads 9.25 s (113.3x faster)" src="docs/images/readme-benchmark-light.svg">
</picture>

| Model | opensees | strut (1 thread) | strut-8 (8 threads) |
| --- | ---: | ---: | ---: |
| Mega-tall building, 162,624 DOFs | 1047.8 s | 25.65 s (**40.9x**) | 9.25 s (**113.3x**) |
| 3D fiber frame, force-based, 1,728 DOFs | 5.53 s | 0.686 s (**8.1x**) | 0.243 s (**22.7x**) |
| 3D fiber frame, displacement-based with P-Delta, 1,728 DOFs | 5.73 s | 0.649 s (**8.8x**) | 0.281 s (**20.4x**) |
| 23 OpenSees example and validation scripts taking at least 1 s, total | 92.0 s | 20.8 s (**4.4x**) | 16.0 s (**5.7x**) |

Median wall time over three runs with recorders enabled. Strut ran at [`45ace13a`](docs/performance-log.md#2026-12-15--constrained-assembly-and-sparse-newmark-updates-on-cpu) for the tower and `d5fd4466` for the other models. The OpenSees results are from 2026-12-06. The tower uses SparseSYM in Strut and [UmfPack in OpenSees](docs/performance-log.md#2026-12-06--opensees-with-umfpack-as-a-stronger-mega-tall-baseline).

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
