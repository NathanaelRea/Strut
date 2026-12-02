# 🔥 Strut 🔥

**Nonlinear structural analysis, 35x faster than OpenSees.**

Strut is a finite element engine for static, transient and modal analysis of frames, walls, shells and soil, written in [Mojo](https://www.modular.com/mojo). It runs OpenSees Tcl scripts unchanged and is a drop-in replacement for OpenSeesPy. A 162,624-DOF tall building under earthquake loading takes 4.9 hours in OpenSees and 8.4 minutes in Strut on eight threads.

<!-- Regenerate after editing the table below: uv run scripts/docs/plot_readme_benchmark.py -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme-benchmark-dark.svg">
  <img alt="Mega-tall building, 162,624 DOFs: OpenSees 17,620.5 s, Strut on 1 thread 1,066.1 s (16.5x faster), Strut on 8 threads 502.3 s (35.1x faster)" src="docs/images/readme-benchmark-light.svg">
</picture>

| Model | opensees | strut (1 thread) | strut-8 (8 threads) |
| --- | ---: | ---: | ---: |
| Mega-tall building, 162,624 DOFs | 17,620.5 s | 1,066.1 s (**16.5x**) | 502.3 s (**35.1x**) |
| 3D fiber frame, force-based, 1,728 DOFs | 5.406 s | 0.821 s (**6.6x**) | 0.379 s (**14.3x**) |
| 3D fiber frame, displacement-based with P-Delta, 1,728 DOFs | 5.701 s | 0.797 s (**7.2x**) | 0.488 s (**11.7x**) |
| 14 OpenSees example and validation scripts taking at least 1 s, total | 59.1 s | 14.2 s (**4.2x**) | 5.85 s (**10.1x**) |

See the [full benchmarks](./docs/benchmark-opensees-examples.md) for every case and end-to-end times.

## Quick start

```bash
uv sync
uv run python scripts/build_mojo_solver.py
build/strut/strut Example_1.tcl
```

Recorder output goes to `Example_1/`. Use `--output` to choose another directory. For scripts that call `analyze` in a loop and query results between steps, add `--interactive-tcl`.

## Python

Strut is a drop-in for OpenSeesPy 3.8.0. Build the CPython 3.12 extension:

```sh
uv run python scripts/build_mojo_solver.py --python
```

Then change one import:

```python
import strut.opensees as ops  # was: import openseespy.opensees as ops
```

Run with `uv run python your_model.py`, or `uv run --project /path/to/strut python your_model.py` from another directory. Unsupported commands raise `ops.OpenSeesError`. See the [Python parity harness](docs/harness.md#openseespy-drop-in-parity).

## Why Strut

- **Your OpenSees models run as written.** Strut embeds Tcl 9 and builds the model in the solver process. It also accepts JSON models.
- **Parallel without splitting the model.** OpenSeesMP needs the script partitioned by hand and OpenSeesSP needs MPI. Strut threads the element loops and the sparse factorization on the same script.
- **Same answers.** At a tight tolerance the mega-tall building and both 3D frames match OpenSees to within 10 parts per million. See [how that is checked](./benchmark/README.md#do-the-large-models-match-opensees).
- **Compiled for your CPU.** Mojo builds the solver for your processor, so it uses AVX2 or AVX-512 when available.

> [!NOTE]
> Strut is new and has not been used on a real design or research project. Validate it for your own use before relying on it.

## What it supports

Strut targets OpenSees 3.8.0. The most used commands:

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
