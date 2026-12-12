# 🔥 Strut 🔥

**Nonlinear structural analysis, 100x faster than OpenSees.**

Strut is a finite element engine for static, transient and modal analysis of frames, walls, shells and soil, written in [Mojo](https://www.modular.com/mojo). It runs OpenSees Tcl scripts unchanged and is a drop-in replacement for OpenSeesPy. For a 162,624-DOF tall building, 10 gravity steps and the first 0.6 s of shaking take about 17 minutes in OpenSees and 11 seconds in Strut on eight threads.

<!-- Regenerate after editing the table below: uv run scripts/docs/plot_readme_benchmark.py -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme-benchmark-dark.svg">
  <img alt="Mega-tall building, 162,624 DOFs, wall time with recorders for 40 steps: OpenSees 1047.8 s, Strut on 1 thread 27.7 s (37.8x faster), Strut on 8 threads 10.7 s (98.0x faster)" src="docs/images/readme-benchmark-light.svg">
</picture>

| Model | opensees | strut (1 thread) | strut-8 (8 threads) |
| --- | ---: | ---: | ---: |
| Mega-tall building, 162,624 DOFs | 1047.8 s | 27.7 s (**37.8x**) | 10.7 s (**98.0x**) |
| 3D fiber frame, force-based, 1,728 DOFs | 5.53 s | 0.686 s (**8.1x**) | 0.243 s (**22.7x**) |
| 3D fiber frame, displacement-based with P-Delta, 1,728 DOFs | 5.73 s | 0.649 s (**8.8x**) | 0.281 s (**20.4x**) |
| 23 OpenSees example and validation scripts taking at least 1 s, total | 92.0 s | 20.8 s (**4.4x**) | 16.0 s (**5.7x**) |

Times are medians of three wall-time runs with recorders enabled. Strut was re-run at `d5fd4466`; the OpenSees times are from the 2026-12-06 run. For the mega-tall, OpenSees uses `system UmfPack`, which is 1.7x faster than the model's own `SparseSYM` (1765.7 s), with the same iterations and convergence ([details](./docs/performance-log.md#2026-12-06--opensees-with-umfpack-as-a-stronger-mega-tall-baseline)). [Benchmark runner](./benchmark/README.md#runner) · [Full benchmark report](./docs/benchmark-opensees-examples.md) · [Benchmark history on `main`](https://nathanaelrea.github.io/Strut/)

## Quick start

```bash
uv tool install strut-fea
strut Example_1.tcl
```

Recorder output goes to `Example_1/`. Use `--output` to choose another directory. Positional Tcl scripts and `--interactive-tcl` run live, so analysis results are available as the script runs. Use `--input-tcl` for staged evaluation.

Run JSON cases with `strut model.json` and binary input caches with `strut model.bin`. Both default to a `model/` output directory next to the input file.

Needs Linux x86_64 (or WSL2) and an AVX2 CPU. A standalone build is on [Releases](https://github.com/nathanaelrea/strut/releases). To build from source, run `uv sync` and `uv run python scripts/build_mojo_solver.py`.

### Optional numerical libraries

The standalone CLI and Python wheel can use system OpenBLAS for RockingBC
contact solves, system UMFPACK for RockingBC models using `system UmfPack`,
and system ARPACK for the default generalized RockingBC eigenproblem.
On Ubuntu 24.04 or 26.04, install `libopenblas0-pthread`, `libumfpack6`, and
`libarpack2t64`. On Ubuntu 22.04, install `libopenblas0-pthread`,
`libumfpack5`, and `libarpack2`. Strut uses its native solvers when a
system library is unavailable. The pinned OpenSees reference's RockingBC
force and contact histories are sensitive to the numerical library and
its selected BLAS kernel.

## Python

Strut is also a drop-in for OpenSeesPy. `pip install strut-fea`, then change one import:

```diff
- import openseespy.opensees as ops
+ import strut.opensees as ops
```

Unsupported commands raise `ops.OpenSeesError`. See the [Python parity harness](docs/harness.md#openseespy-drop-in-parity).

## Why Strut

- **Keep your OpenSees and OpenSeesPy files** Strut can read the input files of both natively.
- **Multithreaded without the hassle.** OpenSeesMP needs the script partitioned by hand and OpenSeesSP needs MPI. Strut threads the element loops efficiently and automatically.
- **Same answers.** At a tight tolerance the mega-tall building and both 3D frames match OpenSees to within 10 parts per million. See [how that is checked](./benchmark/README.md#do-the-large-models-match-opensees).

> [!NOTE]
> Strut is new and has not been used on a real design or research project. Validate it for your own use before relying on it.

## What it supports

Strut implements every element, material and section in OpenSees and OpenSeesPy 3.8.0, and parity tests check its results against OpenSees. The most used commands:

| | |
| --- | --- |
| Beam-columns | `elasticBeamColumn`, `forceBeamColumn`, `dispBeamColumn`, `mixedBeamColumn`, `beamWithHinges` in 2D and 3D |
| Other elements | `truss`, `twoNodeLink`, `zeroLength`, MVLEM walls, `ShellMITC4`, `ASDShellQ4`, `quad`, `SSPquad`, `stdBrick`, u-p soil elements, isolation bearings |
| Sections | elastic, fiber (2D and 3D), aggregator, layered shell |
| Uniaxial materials | `Elastic`, `ElasticPP`, `Steel01`, `Steel02`, `Concrete01`, `Concrete02`, `Hysteretic`, `Pinching4`, `IMKBilin`, `ModIMKPeakOriented`, `ViscousDamper`, `PySimple1`, `TzSimple1`, `QzSimple1` |
| nD materials | `ElasticIsotropic`, `J2Plasticity`, `DruckerPrager`, `PressureIndependMultiYield`, `PressureDependMultiYield`, `PM4Sand`, `PM4Silt`, `ManzariDafalias` |
| Analysis | static and transient, linear and nonlinear, staged, modal eigen, Rayleigh and modal damping, uniform and multiple-support excitation |
| Integrators | `LoadControl`, `DisplacementControl`, `ArcLength`, `Newmark`, `HHT`, `GeneralizedAlpha`, `CentralDifference` |
| Algorithms | `Linear`, `Newton`, `ModifiedNewton`, `NewtonLineSearch`, `KrylovNewton`, `BFGS`, `Broyden` |

The [full list](docs/supported-commands.md) has every supported command and coverage by category. Strut stops with a clear error on an unsupported command instead of skipping it.

## GPU

A GPU backend is a work in progress. It is faster for some analyses, such as large regular plane-strain grids and batched material updates, and slower for others. See [GPU backend](docs/gpu.md).

## Performance work

[docs/performance-log.md](./docs/performance-log.md) records what has been tried to make Strut faster, what it measured, and whether it was kept. Read it before starting performance work, and add an entry for every experiment, including the ones that fail.

## Examples


[Engine comparisons](docs/engine-comparisons.md) runs six models on OpenSees and Strut, from a two-story steel frame to a 3D fiber frame, a saturated soil column and a shell strip. Each has recorder overlays, demand tables and timings.

<table>
  <tr>
    <td width="25%"><a href="docs/engine-comparisons.md#3d-rc-frame"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/examples/teaser-frame3d-dark.png"><img alt="3D RC fiber frame" src="docs/images/examples/teaser-frame3d.png"></picture></a></td>
    <td width="25%"><a href="docs/engine-comparisons.md#rw2-concrete-wall"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/examples/teaser-wall-dark.png"><img alt="RW2 wall force-drift loops" src="docs/images/examples/teaser-wall.png"></picture></a></td>
    <td width="25%"><a href="docs/engine-comparisons.md#shell-strip-rolled-into-a-ring"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/examples/teaser-shell-dark.png"><img alt="Shell strip rolled into a ring" src="docs/images/examples/teaser-shell.png"></picture></a></td>
    <td width="25%"><a href="docs/engine-comparisons.md#one-dimensional-consolidation"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/examples/teaser-consolidation-dark.png"><img alt="Pore pressure isochrones in a consolidating clay column" src="docs/images/examples/teaser-consolidation.png"></picture></a></td>
  </tr>
  <tr>
    <td align="center"><a href="docs/engine-comparisons.md#3d-rc-frame">3D RC frame</a></td>
    <td align="center"><a href="docs/engine-comparisons.md#rw2-concrete-wall">RC wall, cyclic</a></td>
    <td align="center"><a href="docs/engine-comparisons.md#shell-strip-rolled-into-a-ring">Shell, large rotation</a></td>
    <td align="center"><a href="docs/engine-comparisons.md#one-dimensional-consolidation">Soil consolidation</a></td>
  </tr>
</table>
