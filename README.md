# 🔥 Strut 🔥

**Nonlinear structural analysis, 35x faster than OpenSees.**

A 160,000-DOF tall building under earthquake loading: 5 hours in OpenSees, 8.5 minutes in Strut. Strut reads OpenSees Tcl scripts directly, so your existing models run unchanged.

Strut is a finite element engine for static, transient, and modal analysis of frames, walls, shells, and soil, written in [Mojo](https://www.modular.com/mojo). It gets faster relative to OpenSees as models get larger.

<!-- Regenerate after editing the table below: uv run scripts/plot_readme_benchmark.py -->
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

The [full benchmarks](./docs/benchmark-opensees-examples.md) list every case that takes at least 1 s and also time each script end to end.

## Easy as 1, 2, 3

```bash
uv sync
uv run python scripts/build_mojo_solver.py
build/strut/strut Example_1.tcl
```

Recorder outputs go to `Example_1/`. Use `--output` to choose another directory.

## Python (OpenSeesPy drop-in)

Build the CPython 3.12 extension from the checkout.

```sh
uv run python scripts/build_mojo_solver.py --python
```

Replace `import openseespy.opensees as ops` with this import in your script.

```python
import strut.opensees as ops
```

Run it with `uv run python your_model.py`. From a different working directory,
use `uv run --project /path/to/strut python your_model.py`. Relative input and
recorder paths resolve from the working directory. Strut flushes recorder files
on removal, `wipe()`, and normal process exit.

The Python extension runs on the CPU and requires the Mojo runtime. It
exposes the OpenSeesPy 3.8.0.0 command names. Unsupported commands write a
diagnostic to stderr and raise `ops.OpenSeesError`. Strut omits OpenSeesPy's
routine `Process 0 Terminating` stderr message at exit. See the
[Python parity harness](docs/harness.md#openseespy-drop-in-parity).

## Why Strut

- **Bring your OpenSees models.** Strut embeds Tcl 9 and builds the model in the solver process. For scripts that call `analyze` in a loop and query results between steps, use `build/strut/strut --interactive-tcl model.tcl --output results`. Strut also accepts JSON model inputs.
- **Parallel without rewriting the model.** OpenSeesMP needs the script split up by hand and OpenSeesSP needs MPI. Strut runs the same script on every core: it threads the element loops and the sparse factorization.
- **Same answers.** Solved to a tight tolerance, the mega-tall and both 3D frames match OpenSees to within 10 parts per million. See [how that is checked](./benchmark/README.md#do-the-large-models-match-opensees).
- **Compiled for your CPU.** Mojo builds the solver on your machine for your processor's instruction set, so a newer CPU gets wider SIMD (AVX2, AVX-512) automatically instead of a lowest-common-denominator binary.

> [!NOTE]
> Strut is new and has not yet been used on a real design or research project. As with any structural analysis software, validate it for your own use before relying on it. What it has today is close agreement with OpenSees on everything in the test suite.

## What it supports

Strut tracks released OpenSees, currently 3.8.0. It implements commands that work in that release and does not recreate legacy, withdrawn or restricted code that remains only in the OpenSees source tree. The chart shows the share of the commands the OpenSees 3.8.0 Tcl interpreter accepts that Strut also runs, counted per OpenSees factory with aliases grouped together. The denominator includes niche factories such as hybrid-simulation adapters, PFEM and fluid elements, and sensitivity variants:

<!-- Regenerate: uv run scripts/command_coverage.py -->
```mermaid
xychart-beta
    title "OpenSees 3.8.0 Tcl commands that Strut supports (%)"
    x-axis ["Elements (75/156)", "Uniaxial materials (62/152)", "nD materials (34/88)", "Sections (13/35)"]
    y-axis "Supported (%)" 0 --> 100
    bar [48, 41, 39, 37]
```

| | Supported |
| --- | --- |
| Beam-columns | `elasticBeamColumn`, `ElasticTimoshenkoBeam`, `forceBeamColumn`, `dispBeamColumn`, `elasticForceBeamColumn`, `mixedBeamColumn`, `beamWithHinges`, `forceBeamColumnCBDI`, `dispBeamColumnThermal` in 2D and 3D |
| Joints | `beamColumnJoint` in 2D and 3D, `Joint2D` |
| Seismic isolation bearings | `elastomericBearingPlasticity`, `elastomericBearingBoucWen`, `flatSliderBearing`, `singleFPBearing`, and `RJWatsonEqsBearing` in 2D and 3D. `MultiFP2d` in 2D. `TripleFrictionPendulum`, `ElastomericX`, `LeadRubberX`, and `HDR` in 3D. Friction models include `Coulomb`, `VelDependent`, `VelPressureDep`, `VelNormalFrcDep`, and `VelDepMultiLinear`. |
| Trusses, links, and springs | `truss`, `corotTruss`, `twoNodeLink`, `zeroLength`, `zeroLengthSection`, `zeroLengthND`, `CoupledZeroLength`, `CatenaryCable` |
| Contact, interfaces, and embedment | `BeamContact2D`, `zeroLengthContact2D`, `zeroLengthContact3D`, `zeroLengthContactNTS2D`, `zeroLengthContactASDimplex`, `zeroLengthInterface2D`, `ASDEmbeddedNodeElement` |
| Walls | `MVLEM`, `SFI_MVLEM`, `MVLEM_3D`, `SFI_MVLEM_3D` |
| Shells | `ShellMITC4`, `ShellMITC9`, `ShellDKGQ`, `ShellDKGT`, `ShellNLDKGQ`, `ShellNLDKGT`, `ASDShellQ4`, `ASDShellT3` |
| Solids | `quad`, `tri31`, `tri6n`, `SSPquad`, `bbarQuad`, `enhancedQuad`, `quad8n`, `quad9n`, `quad3d`, `stdBrick`, `bbarBrick`, `SSPbrick`, `FourNodeTetrahedron`, `TenNodeTetrahedron`; `block2D`, `block3D` |
| Soil (u-p coupled) | `quadUP`, `9_4_QuadUP`, `bbarQuadUP`, `SSPquadUP`, `brickUP`, `bbarBrickUP`, `20_8_BrickUP`, `SSPbrickUP` |
| Site-response boundaries | `LysmerTriangle`, `ASDAbsorbingBoundary2D`, `ASDAbsorbingBoundary3D`, `PML` (`PML2D`, `PML2D_3`, `PML2D_5`, `PML2D_12`, `PMLVISCOUS`, and the 3D form) |
| Piles and soil springs | `PileToe3D`; uniaxial `PySimple1`, `PySimple2`, `PySimple3`, `TzSimple1`, `QzSimple1`, `PyLiq1`, `TzLiq1`, `QbSandCPT`, `TzSandCPT` |
| Sections | elastic, fiber (2D and 3D, `rect`/`quad`/`circ` patches and layers), `NDFiber` (2D and 3D), `FiberThermal`, `WFSection2d`, `RCSection2d`, `Elliptical2`, `Iso2spring`, `Uniaxial`/`Generic1D`, aggregator, elastic membrane-plate, layered shell, plate fiber |
| Uniaxial materials | `Elastic` (including `eta` and `Eneg`), `ElasticPP`, `ElasticPPGap`, `ElasticBilin` (also `ElasticBilinear`), `ElasticMultiLinear`, `MultiLinear`, `ENT`, `Steel01`, `Steel01Thermal`, `Steel02`, `Steel02Fatigue`, `Steel4`, `SteelMP`, `SteelMPF`, `SteelBRB`, `ReinforcingSteel`, `Concrete01`, `Concrete02`, `Concrete04`, `Concrete06`, `Concrete07`, `ConfinedConcrete01`, `ConcreteCM`, `Hysteretic`, `HystereticSM`, `HystereticSmooth`, `HystereticAsym`, `Pinching4`, `Bilin`, `Bilin02`, `IMKBilin`, `IMKPinching`, `ModIMKPeakOriented`, `ModIMKPinching`, `BarSlip`, `BoucWen`, `SelfCentering`, `Ratchet`, `Hardening`, `Viscous`, `ViscousDamper`, `BilinearOilDamper`, `Damper`, `CoulombDamper`, `Maxwell`, `Hertzdamp`, `ViscoelasticGap`, `Parallel`, `Series`, `MinMax`, `Fatigue`, `TensionOnly`, `InitStrainMaterial`, `InitStressMaterial` |
| nD materials | `ElasticIsotropic`, `ElasticOrthotropic`, `J2Plasticity`, `DruckerPrager`, `PlasticDamageConcrete`, `PlasticDamageConcretePlaneStress`, `ASDConcrete3D`, `ConcreteS`, `FSAM`, `ContactMaterial2D`, `InitialStateAnalysisWrapper`; wrappers `PlaneStress`, `PlateFiber`, `PlateFromPlaneStress`, `PlateRebar`, `BeamFiber`, `BeamFiber2d` |
| Soil constitutive models | `PressureIndependMultiYield`, `PressureDependMultiYield`, `PressureDependMultiYield02`, `PressureDependMultiYield03`, `MultiYieldSurfaceClay`, `PM4Sand`, `PM4Silt`, `ManzariDafalias`, `SAniSandMS`, `stressDensity`, `BoundingCamClay`, `J2CyclicBoundingSurface`, `CycLiqCP`, `CycLiqCPSP`, `PressureDependentElastic3D`, `FluidSolidPorous` |
| Geometric transformations | `Linear`, `PDelta`, `Corotational` |
| Analyses | static and transient, linear and nonlinear; staged, including `updateMaterialStage` and `setParameter`; modal eigen; Rayleigh and modal damping; uniform and multiple-support excitation |
| Integrators | `LoadControl`, `DisplacementControl`, `HSConstraint`, `ArcLength`, `ArcLength1`, `MinUnbalDispNorm`, `EQPath`, `Newmark` (D, V, A), `HHT`, `GeneralizedAlpha`, `TRBDF2` / `Bathe`, `BackwardEuler`, `Houbolt`, `WilsonTheta`, `Collocation`, `CentralDifference`, `ExplicitDifference`, `NewmarkExplicit`, `HHTExplicit`, `KRAlphaExplicit`, `AlphaOS`, `AlphaOSGeneralized` |
| Algorithms | `Linear`, `Newton`, `ModifiedNewton` (also `-initial`), `NewtonLineSearch` (InitialInterpolated, Bisection, Secant, RegulaFalsi), `Broyden`, `BFGS` (also `-initial`, `-count`, and `-secant` with DisplacementControl or transient integrators), `KrylovNewton`, `SecantNewton`, `RaphsonNewton`, `PeriodicNewton`, `ExpressNewton`, `NewtonHallM` |
| Convergence tests | `NormDispIncr`, `NormUnbalance`, `EnergyIncr`, `RelativeNormDispIncr`, `RelativeNormUnbalance`, `RelativeEnergyIncr`, `RelativeTotalNormDispIncr`, `FixedNumIter`, `NormDispAndUnbalance`, `NormDispOrUnbalance`, `MaxDispIncr` (JSON) |
| Linear systems | `BandGeneral`, `BandSPD`, `ProfileSPD`, `SuperLU`, `UmfPack`, `FullGeneral`, `SparseSYM`, `Diagonal` (single-update transient analyses) |
| Constraints | `Plain`, `Transformation`, `Lagrange`, `Penalty`; `equalDOF`, `rigidDiaphragm` |
| Numberers | `RCM`, `Plain` |
| Live Tcl recorders | Tcl `open` and `read` can publish and read committed recorder rows between `analyze` calls, including the successful steps of a partially failed call. |

The OpenSees 3.8.0 Tcl interpreter does not register `TensionOnly` (OpenSeesPy does), so hand-derived strain histories verify it.

Not yet: `BFGS -secant` with LoadControl, `TripleFrictionPendulumX` (the pinned OpenSees 3.8.0 binary crashes), `elastomericBearingUFRP` (the 3.8.0 factory rejects its documented arguments), `FPBearingPTV`, `DistributedDisplacementControl` and `LoadPath` (the 3.8.0 Tcl parser rejects them), variants such as `CentralDifferenceAlternative`, `CentralDifferenceNoDamping`, `AlphaOS_TP`, and `AlphaOSGeneralized_TP`, and `HystereticSM` limit-state recorders. The chart above shows how much of OpenSees remains. Strut reports an unsupported command with a clear error instead of skipping it.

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
