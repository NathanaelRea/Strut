# 🔥 Strut 🔥

<!-- readme-benchmark-intro:start -->
**Up to 21× faster than OpenSees on one core.**

On the [MegaTall benchmark](#performance) over 10 gravity and 400 earthquake steps, Strut was 21.1× faster than OpenSees on one core and 9.2× faster than patched OpenSeesSP on eight cores. Speedups vary by model.
<!-- readme-benchmark-intro:end -->

Run nonlinear structural analyses from the command line or Python. The optional GUI shows forces, drift and displacement as the analysis runs.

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

[Supported commands](docs/supported-commands.md) · [Python parity tests](docs/harness.md#openseespy-drop-in-parity) · [Six worked comparisons](docs/engine-comparisons.md) · [GPU backend](docs/gpu.md)

Strut is experimental. Validate results against a known solution before relying on them for design or research.

## Performance

Run `strut optimize --show` to inspect CPU detection and cached settings. The [tuning guide](src/mojo/tuning/README.md) explains calibration, local builds and solver defaults.

<!-- readme-benchmark-performance:start -->
On the 162,624-DOF MegaTall tower, Strut took **45.7 seconds** on eight CPU threads and OpenSeesSP took **419.0 seconds** on eight MPI ranks for 10 gravity steps and 400 earthquake steps (8 s of shaking). Strut kept SparseSYM and RCM. We used UmfPack + Plain in standard OpenSees 3.8.0 on one core and Mumps + RCM in [patched OpenSeesSP 3.8.0](benchmark/README.md#openseessp-on-megatall). SP timing includes reconstructing displacements and drifts. [Hybrid](docs/gpu.md) uses eight-core SP as its baseline.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme-benchmark-dark.svg">
  <img alt="Mega-tall building, 162,624 DOFs, wall time with recorders for 10 gravity and 400 earthquake steps. OpenSees (1 core) 2928.9 s, Strut (1 core) 138.9 s (21.1x faster), OpenSeesSP (8 cores, patched) 419.0 s, Strut (8 cores) 45.7 s (9.2x faster), Strut Hybrid (8 cores + GPU, experimental) 81.1 s (5.2x faster)" src="docs/images/readme-benchmark-light.svg">
</picture>

| Model | OpenSees (1 core) | Strut (1 core) | OpenSeesSP (8 cores, patched) | Strut (8 cores) | Strut Hybrid (8 cores + GPU, experimental) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mega-tall building, 162,624 DOFs, 400 earthquake steps | 2928.9 s | 138.9 s (**21.1x**) | 419.0 s | 45.7 s (**9.2x**) | 81.1 s (**5.2x**) |
| 3D fiber frame, force-based, 1,728 DOFs | 5.59 s | 0.668 s (**8.4x**) | — | 0.282 s | — |
| 3D fiber frame, displacement-based with P-Delta, 1,728 DOFs | 6.22 s | 0.631 s (**9.9x**) | — | 0.318 s | — |
| Validation suite, 57 cases taking at least 1 s, total | 603.0 s | 247.2 s (**2.4x**) | — | 198.2 s | — |

MegaTall and validation results use wall time from one run per configuration. Each frame result uses median wall time over 3 runs. Times include startup, model construction, analysis and recorder output. Benchmark checkout [`49e670e0`](https://github.com/NathanaelRea/Strut/commit/49e670e09ba85bd433a7389aea69610a19ef413e), tower measured 2026-12-18 UTC. MegaTall used benchmark revision [`ac589854`](https://github.com/NathanaelRea/Strut/commit/ac5898548e257d98d93337bf8a4bff411e61a700).
<!-- readme-benchmark-performance:end -->

This exploratory run used a Ryzen 7 9800X3D. The frames and validation suite used Strut binaries from [`cb49b400`](https://github.com/NathanaelRea/Strut/commit/cb49b400aad5d846981d211dd9c4aaa591292741). The tower's one-core and eight-core Strut CPU times were measured again on 2026-12-20 at [`ac589854`](https://github.com/NathanaelRea/Strut/commit/ac5898548e257d98d93337bf8a4bff411e61a700) using adaptive `Int16` stale-factor GMRES (exact direct FP64 on eight cores via `STRUT_LDLT_FP32_REUSE=0` took 73.7 s; the one-core run had background desktop load). Hybrid (`81.1 s` on a Radeon RX 9070 XT after an untimed warmup) remains from [`c54e6fa0`](https://github.com/NathanaelRea/Strut/commit/c54e6fa05c6b376b31d180d53604fda9cbb37baa). Other jobs overlapped part of validation. Both tower inputs group all 116 base reactions in one recorder.

**[Why 400 steps for timing and 1,000 for accuracy?](docs/research/megatall-benchmark.md)** The timing runs used the model’s `0.05` tolerance. At [`ac589854`](https://github.com/NathanaelRea/Strut/commit/ac5898548e257d98d93337bf8a4bff411e61a700), adaptive stale-factor GMRES stayed within 0.23 ppm of OpenSees UmfPack over 400 steps and 0.13 ppm over 1,000 steps (20 s), and auto-tightened to 0.0001 ppm against the `1e-7` reference at `NormDispIncr 1e-7`. In the longer check, tightening tolerance from `0.05` to `1e-6` reduced the largest drift difference from 388 to 5.3 parts per million of peak drift for both Strut and UmfPack + Plain.

[Why Strut is fast](docs/why-strut-is-fast.md) · [Run the benchmarks](benchmark/README.md#large-models) · [Full report](docs/benchmark-opensees-examples.md) · [History](https://nathanaelrea.github.io/Strut/) · [Performance log](docs/performance-log.md)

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
Tcl parity also loads ARPACK from the locked reference environment. The
[Ex3 cantilever sweep](docs/research/synthetic-cantilever-parity.md) shows
how eigenvalue roundoff affects damping and nonlinear force histories.

</details>

## License

The [GUI](gui/) is [MIT licensed](gui/LICENSE). See the [engine terms](COPYRIGHT.md) and [third-party notices](THIRD_PARTY_NOTICES.md).
