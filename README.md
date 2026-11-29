# 🔥 Strut 🔥

**30× faster on the 40-step mega-tall benchmark.**

In a 40-step benchmark of a 160,000-DOF tall building under earthquake loading, OpenSees took 14 minutes and Strut took 26 seconds. Strut reads OpenSees Tcl scripts directly, so your existing models run unchanged.

Strut is a finite element engine for static, transient, and modal analysis of frames, walls, shells, and soil, written in [Mojo](https://www.modular.com/mojo). It gets faster relative to OpenSees as models get larger.

<!-- Regenerate after editing the table below: uv run scripts/plot_readme_benchmark.py -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme-benchmark-dark.svg">
  <img alt="Mega-tall building, 162,624 DOFs: OpenSees 845 s, Strut on 1 thread 55.7 s (15x faster), Strut on 8 threads 26.0 s (32x faster)" src="docs/images/readme-benchmark-light.svg">
</picture>

| Model | opensees | strut (1 thread) | strut-8 (8 threads) |
| --- | ---: | ---: | ---: |
| Mega-tall building, 162,624 DOFs | 845.0 s | 55.7 s (**15x**) | 26.0 s (**32x**) |
| 3D fiber frame, force-based, 1,728 DOFs | 5.38 s | 1.22 s (**4.4x**) | 0.54 s (**10x**) |
| 3D fiber frame, displacement-based with P-Delta, 1,728 DOFs | 5.65 s | 1.30 s (**4.3x**) | 0.82 s (**6.9x**) |
| 233 OpenSees example and validation scripts, total | 127.0 s | 48.2 s (**2.6x**) | 16.8 s (**7.6x**) |

The chart and table show a historical OpenSees comparison. The [full benchmarks](./docs/benchmark-opensees-examples.md) also time each script end to end.

## Easy as 1, 2, 3

```bash
uv sync
uv run python scripts/build_mojo_solver.py
uv run scripts/run_tcl.py Example_1.tcl
```

## Why Strut

- **Bring your OpenSees models.** The Tcl reader runs OpenSees scripts as written, including staged analyses and recorders. A script that calls `analyze` in a loop and reads results between steps drives one solver process that keeps its state. Strut also has its own JSON model format.
- **Parallel without rewriting the model.** OpenSeesMP needs the script split up by hand and OpenSeesSP needs MPI. Strut runs the same script on every core: it threads the element loops and the sparse factorization.
- **Same answers.** Solved to a tight tolerance, the mega-tall and both 3D frames match OpenSees to within 10 parts per million. See [how that is checked](./benchmark/README.md#do-the-large-models-match-opensees).
- **Compiled for your CPU.** Mojo builds the solver on your machine for your processor's instruction set, so a newer CPU gets wider SIMD (AVX2, AVX-512) automatically instead of a lowest-common-denominator binary.

> [!NOTE]
> Strut is new and has not yet been used on a real design or research project. As with any structural analysis software, validate it for your own use before relying on it. What it has today is close agreement with OpenSees on everything in the test suite.

## What it supports

| | Supported |
| --- | --- |
| Beam-columns | `elasticBeamColumn`, `forceBeamColumn`, `dispBeamColumn`, `beamWithHinges`, `forceBeamColumnCBDI`, `dispBeamColumnThermal` in 2D and 3D |
| Seismic isolation bearings | `elastomericBearingPlasticity`, `elastomericBearingBoucWen`, `flatSliderBearing`, `singleFPBearing`, and `RJWatsonEqsBearing` in 2D and 3D. `MultiFP2d` in 2D. `TripleFrictionPendulum`, `ElastomericX`, `LeadRubberX`, and `HDR` in 3D. Friction models include `Coulomb`, `VelDependent`, `VelPressureDep`, `VelNormalFrcDep`, and `VelDepMultiLinear`. |
| Trusses, links, and springs | `truss`, `corotTruss`, `twoNodeLink`, `zeroLength`, `zeroLengthSection`, `CoupledZeroLength`, `CatenaryCable`, `BeamContact2D` |
| Walls | `MVLEM`, `SFI_MVLEM` |
| Shells | `ShellMITC4`, `ShellDKGQ`, `ShellDKGT`, `ShellNLDKGQ`, `ASDShellQ4` |
| Solids | `quad`, `tri31`, `SSPquad`, `bbarQuad`, `enhancedQuad`, `quad8n`, `quad9n`, `stdBrick`, `bbarBrick`, `SSPbrick`; `block2D`, `block3D` |
| Soil (u-p coupled) | `quadUP`, `9_4_QuadUP`, `SSPbrickUP` |
| Sections | elastic, fiber (2D and 3D, `rect`/`quad`/`circ` patches and layers), `FiberThermal`, aggregator, elastic membrane-plate, layered shell, plate fiber |
| Uniaxial materials | `Elastic` (including `eta` and `Eneg`), `ElasticPP`, `ElasticBilin` (also `ElasticBilinear`), `ENT`, `Steel01`, `Steel01Thermal`, `Steel02`, `SteelMPF`, `Concrete01`, `Concrete02`, `ConcreteCM`, `Hysteretic`, `Bilin`, `ModIMKPeakOriented`, `Ratchet`, `Hardening`, `Viscous`, `ViscousDamper`, `PySimple1`, `TzSimple1`, `QzSimple1`, `Parallel`, `MinMax`, `Fatigue`, `Series`, `TensionOnly`, `InitStrainMaterial`, `InitStressMaterial`, `ElasticMultiLinear`, `MultiLinear`, `ElasticPPGap`, `Pinching4`, `ReinforcingSteel`, `Concrete04`, `Concrete06`, `Steel4`, `BoucWen`, `SelfCentering`, `HystereticSM`, `IMKBilin`, `IMKPinching` |
| nD materials | `ElasticIsotropic`, `ElasticCrossAnisotropic`, `DruckerPrager`, `PressureIndependMultiYield`, `PressureDependMultiYield`, `PressureDependMultiYield02`, `InitialStateAnalysisWrapper`, `ConcreteS`, `FSAM`, `ContactMaterial2D`, `PlateFiber`, `PlateFromPlaneStress`, `PlateRebar` |
| Geometric transformations | `Linear`, `PDelta`, `Corotational` |
| Analyses | static and transient, linear and nonlinear; staged; modal eigen; Rayleigh and modal damping; uniform and multiple-support excitation |
| Integrators | `LoadControl`, `DisplacementControl`, `HSConstraint`, `ArcLength`, `ArcLength1`, `MinUnbalDispNorm`, `EQPath`, `Newmark` (D, V, A), `HHT`, `GeneralizedAlpha`, `TRBDF2` / `Bathe`, `BackwardEuler`, `Houbolt`, `WilsonTheta`, `Collocation`, `CentralDifference`, `ExplicitDifference`, `NewmarkExplicit`, `HHTExplicit`, `KRAlphaExplicit`, `AlphaOS`, `AlphaOSGeneralized` |
| Algorithms | `Linear`, `Newton`, `ModifiedNewton` (also `-initial`), `NewtonLineSearch` (InitialInterpolated, Bisection, Secant, RegulaFalsi), `Broyden`, `BFGS` (also `-initial`, `-count`, and `-secant` with DisplacementControl or transient integrators), `KrylovNewton`, `SecantNewton`, `RaphsonNewton`, `PeriodicNewton`, `ExpressNewton`, `NewtonHallM` |
| Convergence tests | `NormDispIncr`, `NormUnbalance`, `EnergyIncr`, `RelativeNormDispIncr`, `RelativeNormUnbalance`, `RelativeEnergyIncr`, `RelativeTotalNormDispIncr`, `FixedNumIter`, `NormDispAndUnbalance`, `NormDispOrUnbalance`, `MaxDispIncr` (JSON) |
| Linear systems | `BandGeneral`, `BandSPD`, `ProfileSPD`, `SuperLU`, `UmfPack`, `FullGeneral`, `SparseSYM`, `Diagonal` (single-update transient analyses) |
| Constraints | `Plain`, `Transformation`, `Lagrange`, `Penalty`; `equalDOF`, `rigidDiaphragm` |
| Numberers | `RCM`, `Plain` |
| Live Tcl recorders | Tcl `open` and `read` can publish and read committed recorder rows between `analyze` calls, including the successful steps of a partially failed call. |

Hand-derived strain histories verify `TensionOnly` because the pinned OpenSees 3.8.0 Tcl executable rejects the command.

Not yet: `BFGS -secant` with LoadControl, `TripleFrictionPendulumX` (the pinned OpenSees 3.8.0 binary crashes), `elastomericBearingUFRP` (the 3.8.0 factory rejects its documented arguments), `FPBearingPTV`, `DistributedDisplacementControl` and `LoadPath` (the 3.8.0 Tcl parser rejects them), variants such as `CentralDifferenceAlternative`, `CentralDifferenceNoDamping`, `AlphaOS_TP`, and `AlphaOSGeneralized_TP`, and `HystereticSM` limit-state recorders. OpenSees has many more element and material types than this list. Strut reports an unsupported command with a clear error instead of skipping it.

## Choosing a backend

Start with the CPU for general analyses. The default, `--backend cpu`, and `--backend auto` both select the CPU. The experimental `--backend gpu` runs symmetric sparse LDLᵀ factorization on the GPU; assembly and triangular solves stay on the CPU. It needs at least 256 free DOFs and `SparseSYM`, `SuperLU`, or `UmfPack` with a symmetric matrix, and fails with a backend error rather than falling back. `--explain-backend` reports the selection and the number of GPU factorizations.

```bash
uv sync --group gpu                                   # MAX GPU APIs (opt-in)
uv run python scripts/build_mojo_solver.py --gpu      # builds build/strut/strut_gpu
uv run python scripts/run_strut_case.py --input model.json --output out-gpu \
    --backend gpu --explain-backend
```

Try it when sparse factorization dominates your CPU run, and time both backends: on the RX 9070 XT the mega-tall analysis is still faster on eight CPU threads. Regular plane-strain grids and batched material updates are where the GPU wins. See [When the GPU helps](./benchmark/README.md#when-the-gpu-helps). Mojo builds the kernels for the AMD or NVIDIA GPU it detects; set `HIP_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` before building and running.

If the GPU also drives your display, run GPU jobs through `scripts/gpu_guard.py` (`run_strut_case.py --backend gpu` does this already). Unguarded, MAX reserves 90% of free VRAM and can crash the desktop.

## Performance work

With recorders enabled and one CPU thread, the combined element sweep and recorder changes reduced median analysis time from 4.226 s to 3.064 s on Ex8 pushover and from 5.584 s to 3.316 s on the soil column. Recorder output matched the previous solver byte for byte. See the [paired results against `5c6fc05`](./docs/performance-log.md#element-sweeps-and-recorders-on-5c6fc05).

[docs/performance-log.md](./docs/performance-log.md) records what has been tried to make Strut faster, what it measured, and whether it was kept. Read it before starting performance work, and add an entry for every experiment, including the ones that fail.
