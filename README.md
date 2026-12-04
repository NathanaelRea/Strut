# 🔥 Strut 🔥

**Nonlinear structural analysis, 60x faster than OpenSees.**

Strut is a finite element engine for static, transient and modal analysis of frames, walls, shells and soil, written in [Mojo](https://www.modular.com/mojo). It runs OpenSees Tcl scripts unchanged and is a drop-in replacement for OpenSeesPy. A 162,624-DOF tall building under earthquake loading takes 5 hours in OpenSees and 4.7 minutes in Strut.

<!-- Regenerate in Strut on eight threads. after editing the table below: uv run scripts/docs/plot_readme_benchmark.py -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nathanaelrea/strut/main/docs/images/readme-benchmark-dark.svg">
  <img alt="Mega-tall building, 162,624 DOFs: OpenSees 17,620.5 s, Strut on 1 thread 710.4 s (24.8x faster), Strut on 8 threads 282.9 s (62.3x faster)" src="https://raw.githubusercontent.com/nathanaelrea/strut/main/docs/images/readme-benchmark-light.svg">
</picture>

| Model | opensees | strut (1 thread) | strut-8 (8 threads) |
| --- | ---: | ---: | ---: |
| Mega-tall building, 162,624 DOFs | 17,620.5 s | 710.4 s (**24.8x**) | 282.9 s (**62.3x**) |
| 3D fiber frame, force-based, 1,728 DOFs | 5.406 s | 0.824 s (**6.6x**) | 0.274 s (**19.7x**) |
| 3D fiber frame, displacement-based with P-Delta, 1,728 DOFs | 5.701 s | 0.758 s (**7.5x**) | 0.272 s (**21.0x**) |
| 14 OpenSees example and validation scripts taking at least 1 s, total | 59.1 s | 14.7 s (**4.0x**) | 6.25 s (**9.4x**) |

See the [full benchmarks](https://github.com/nathanaelrea/strut/blob/main/docs/benchmark-opensees-examples.md) for every case and end-to-end times.

## Install

### Command line

```sh
uv tool install strut-fea
strut Example1.tcl
```

Upgrade with `uv tool upgrade strut-fea` and uninstall with `uv tool uninstall strut-fea`.
`pipx install strut-fea` also works.

Recorder output goes to `Example1/`. Use `--output` to choose another directory. For scripts that call `analyze` in a loop and query results between steps, add `--interactive-tcl`.

### Python

Install with `uv add strut-fea` or `pip install strut-fea` and change one import.

```diff
- import openseespy.opensees as ops
+ import strut.opensees as ops
```

For `ASDCoupledHinge3D`, use numeric properties in Python and the Tcl CLI for expressions.

### Standalone download

Download the tarball from [GitHub Releases](https://github.com/nathanaelrea/strut/releases). It runs without Python. Replace `<version>` with the release version.

```sh
tar xf strut-<version>-linux-x86_64.tar.gz
./strut-<version>-linux-x86_64/bin/strut Example1.tcl
```

To run `strut` from anywhere, symlink the launcher into `~/.local/bin`.

```sh
mkdir -p ~/.local/bin
ln -s "$PWD/strut-<version>-linux-x86_64/bin/strut" ~/.local/bin/strut
```

Delete the extracted folder and any symlink to uninstall.

### Requirements

Linux x86_64 with glibc 2.35 or newer (Ubuntu 22.04+, Debian 12+, RHEL 10+)
and an x86-64-v3 CPU with AVX2. The wheel requires CPython 3.11 or newer.
On Windows, install in WSL2. Keep models under `~` to avoid the filesystem overhead of `/mnt/c`.

### Build from source

```sh
uv sync --managed-python
uv run python scripts/build_mojo_solver.py
build/strut/strut Example1.tcl
```

For Python, run `uv run python scripts/build_mojo_solver.py --python`
and `uv run python your_model.py`. From another directory, use
`uv run --project /path/to/strut python your_model.py`. Unsupported commands
raise `ops.OpenSeesError`. See the [Python parity harness](https://github.com/nathanaelrea/strut/blob/main/docs/harness.md#openseespy-drop-in-parity).

## Why Strut

- **Keep your OpenSees and OpenSeesPy files** Strut can read the input files of both natively.
- **Multithreaded without the hassle.** OpenSeesMP needs the script partitioned by hand and OpenSeesSP needs MPI. Strut threads the element loops efficiently and automatically.
- **Same answers.** At a tight tolerance the mega-tall building and both 3D frames match OpenSees to within 10 parts per million. See [how that is checked](https://github.com/nathanaelrea/strut/blob/main/benchmark/README.md#do-the-large-models-match-opensees).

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

The [full list](https://github.com/nathanaelrea/strut/blob/main/docs/supported-commands.md) has every supported command and coverage by category. Strut stops with a clear error on an unsupported command instead of skipping it.

## GPU

A GPU backend is a work in progress. It is faster for some analyses, such as large regular plane-strain grids and batched material updates, and slower for others. See [GPU backend](https://github.com/nathanaelrea/strut/blob/main/docs/gpu.md).

## Performance work

[docs/performance-log.md](https://github.com/nathanaelrea/strut/blob/main/docs/performance-log.md) records what has been tried to make Strut faster, what it measured, and whether it was kept. Read it before starting performance work, and add an entry for every experiment, including the ones that fail.

## Examples


[Engine comparisons](https://github.com/nathanaelrea/strut/blob/main/docs/engine-comparisons.md) runs six models on OpenSees and Strut, from a two-story steel frame to a 3D fiber frame, a saturated soil column and a shell strip. Each has recorder overlays, demand tables and timings.

<table>
  <tr>
    <td width="25%"><a href="https://github.com/nathanaelrea/strut/blob/main/docs/engine-comparisons.md#3d-rc-frame"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nathanaelrea/strut/main/docs/images/examples/teaser-frame3d-dark.png"><img alt="3D RC fiber frame" src="https://raw.githubusercontent.com/nathanaelrea/strut/main/docs/images/examples/teaser-frame3d.png"></picture></a></td>
    <td width="25%"><a href="https://github.com/nathanaelrea/strut/blob/main/docs/engine-comparisons.md#rw2-concrete-wall"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nathanaelrea/strut/main/docs/images/examples/teaser-wall-dark.png"><img alt="RW2 wall force-drift loops" src="https://raw.githubusercontent.com/nathanaelrea/strut/main/docs/images/examples/teaser-wall.png"></picture></a></td>
    <td width="25%"><a href="https://github.com/nathanaelrea/strut/blob/main/docs/engine-comparisons.md#shell-strip-rolled-into-a-ring"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nathanaelrea/strut/main/docs/images/examples/teaser-shell-dark.png"><img alt="Shell strip rolled into a ring" src="https://raw.githubusercontent.com/nathanaelrea/strut/main/docs/images/examples/teaser-shell.png"></picture></a></td>
    <td width="25%"><a href="https://github.com/nathanaelrea/strut/blob/main/docs/engine-comparisons.md#one-dimensional-consolidation"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nathanaelrea/strut/main/docs/images/examples/teaser-consolidation-dark.png"><img alt="Pore pressure isochrones in a consolidating clay column" src="https://raw.githubusercontent.com/nathanaelrea/strut/main/docs/images/examples/teaser-consolidation.png"></picture></a></td>
  </tr>
  <tr>
    <td align="center"><a href="https://github.com/nathanaelrea/strut/blob/main/docs/engine-comparisons.md#3d-rc-frame">3D RC frame</a></td>
    <td align="center"><a href="https://github.com/nathanaelrea/strut/blob/main/docs/engine-comparisons.md#rw2-concrete-wall">RC wall, cyclic</a></td>
    <td align="center"><a href="https://github.com/nathanaelrea/strut/blob/main/docs/engine-comparisons.md#shell-strip-rolled-into-a-ring">Shell, large rotation</a></td>
    <td align="center"><a href="https://github.com/nathanaelrea/strut/blob/main/docs/engine-comparisons.md#one-dimensional-consolidation">Soil consolidation</a></td>
  </tr>
</table>
