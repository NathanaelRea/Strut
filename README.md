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

Strut tracks released OpenSees, currently 3.8.0. It implements commands that work in that release and does not recreate legacy, withdrawn or restricted code that remains only in the OpenSees source tree. The audit found 465 registered factory families. The chart counts 462 eligible families using short command probes against Strut and OpenSees Tcl 3.8.0. It includes verified OpenSeesPy 3.8.0 factories where the Tcl factory is unavailable. Each family counts when Strut recognizes at least one accepted spelling. A family can have additional argument forms or solver paths still to implement. The numerical parity suite checks model responses and load histories. The denominator includes niche factories such as hybrid-simulation adapters, PFEM and fluid elements, and sensitivity variants.

<!-- Regenerate: uv run scripts/command_coverage.py -->
```mermaid
xychart-beta
    title "Eligible OpenSees 3.8.0 factory families recognized by Strut (%)"
    x-axis ["Elements (178/178)", "Uniaxial materials (160/160)", "nD materials (81/81)", "Sections (43/43)"]
    y-axis "Supported (%)" 0 --> 100
    bar [100, 100, 100, 100]
```

| | Supported |
| --- | --- |
| Beam-columns | `ModElasticBeam2d`, `ModElasticBeam3d`, `elasticBeamColumn`, `ElasticTimoshenkoBeam`, `forceBeamColumn`, `dispBeamColumn`, `elasticForceBeamColumn`, `mixedBeamColumn`, `beamWithHinges`, planar `forceBeamColumnCBDI` and `forceBeamColumnCSBDI` for uniform elastic sections, planar and spatial `dispBeamColumnThermal`, `componentElement2d`, `elastic2dGNL`, and planar `dispBeamColumnInt` with `LinearInt` |
| Joints | `beamColumnJoint` in 2D and 3D, `Joint2D`, `Joint3D`, `Inno3DPnPJoint`, `elasticTubularJoint`, `LehighJoint2D` (OpenSeesPy reference) |
| Seismic isolation bearings | `elastomericBearingPlasticity`, `elastomericBearingBoucWen`, `flatSliderBearing`, `singleFPBearing`, and `RJWatsonEqsBearing` in 2D and 3D. `MultiFP2d` and `TPB1D` in planar models. `TripleFrictionPendulum`, `TripleFrictionPendulumX` (prescribed sliding partition), `KikuchiBearing`, `elastomericBearingBoucWenMod`, `ElastomericX`, `LeadRubberX`, `HDR`, `YamamotoBiaxialHDR`, `TFPbearing`, and `FPBearingPTV` in 3D. Friction models include `Coulomb`, `VelDependent`, `VelPressureDep`, `VelNormalFrcDep`, and `VelDepMultiLinear`. |
| Trusses, links, and springs | `truss`, `corotTruss`, `N4BiaxialTruss`, `Truss2` and `CorotTruss2` (including transverse-strain coupling with `ConcretewBeta`), `trussSection` and `corotTrussSection` with elastic or axial uniaxial sections, `InertiaTruss`, `linearElasticSpring`, `inerter`, `twoNodeLink`, `twoNodeLinkSection` (elastic, fiber and aggregated section responses), `multipleShearSpring`, `multipleNormalSpring` (OpenSeesPy), `zeroLengthRocking`, `zeroLength`, `zeroLengthSection`, `zeroLengthND`, `CoupledZeroLength`, `CatenaryCable` |
| Contact, interfaces, and embedment | `SimpleContact2D`, `SimpleContact3D`, `BeamContact2D`, `BeamContact2Dp`, `BeamContact3D` and `BeamContact3Dp` (OpenSeesPy reference), `BeamEndContact3D`, `BeamEndContact3Dp`, `zeroLengthImpact3D`, `zeroLengthContact2D`, `zeroLengthContact3D`, `zeroLengthContactNTS2D`, `zeroLengthContactASDimplex`, `zeroLengthInterface2D`, `ASDEmbeddedNodeElement` |
| Walls | `MEFI`, `MVLEM`, `SFI_MVLEM`, `E_SFI`, `MVLEM_3D`, `SFI_MVLEM_3D`, `E_SFI_MVLEM_3D` |
| Shells | `ShellMITC4Thermal` with direct two-point and nine-point loads or nine-temperature file histories, `ShellMITC4`, `ShellMITC9`, `ShellDKGQ`, `ShellDKGT`, `ShellNLDKGQ`, `ShellNLDKGT`, `ShellNLDKGQThermal` and `ShellNLDKGTThermal` with direct thermal loads, `ASDShellQ4`, `ASDShellT3` |
| Fluid–structure interaction | `FSIFluidElement2D`, `FSIFluidBoundaryElement2D`, `FSIInterfaceElement2D`, `AC3D8`, `ASI3D8`, `AV3D4`, `VS3D4`, and the planar PFEM triangle, bubble and MINI formulations |
| Solids | `quad`, `tri31`, `tri6n`, `SSPquad`, `bbarQuad`, `enhancedQuad`, `quad8n`, `quad9n`, `nineNodeMixedQuad`, `quad3d`, `stdBrick`, `bbarBrick`, `SSPbrick`, `20NodeBrick`, `Quad4FiberOverlay`, `Brick8FiberOverlay`, `FourNodeTetrahedron`, `TenNodeTetrahedron`; `block2D`, `block3D` |
| Soil (u-p coupled) | `quadUP`, `9_4_QuadUP`, `bbarQuadUP`, `SSPquadUP`, `brickUP`, `bbarBrickUP`, `20_8_BrickUP`, `SSPbrickUP` |
| Surface pressure | `SurfaceLoad`, `TriSurfaceLoad` |
| Site-response boundaries | `LysmerTriangle`, `ASDAbsorbingBoundary2D`, `ASDAbsorbingBoundary3D`, `PML` (`PML2D`, `PML2D_3`, `PML2D_5`, `PML2D_12`, `PMLVISCOUS`, and the 3D form) |
| Piles and soil springs | `PileToe3D`; `pyMacro2D` and uniaxial `pyUCLA`, `PySimple1`, `PySimple2`, `PySimple3`, `TzSimple1`, `TzSimple2`, `QzSimple1`, `QzSimple2`, `PyLiq1`, `TzLiq1`, `QzLiq1`, `QbSandCPT`, `TzSandCPT` |
| Sections | elastic, fiber (2D and 3D, `rect`/`quad`/`circ` patches and layers), `NDFiber` (2D and 3D), `FiberThermal`, `FiberInt`, `YS_Section2D01` and `YS_Section2D02` (Orbison surface), `SoilFootingSection2d` (section tester and planar zero-length elements), `WFSection2d`, `RCSection2d`, `RCTBeamSection2d`, `RCTBeamSectionUniMat2d`, `HSS`, `Tube`, `RCCircularSection`, `RCTunnelSection`, `ElasticTube`, `ElasticBD`, `NDFiberWarping`, `FiberAsym`, `ASDCoupledHinge3D` (section tester and 3D zero-length hinges), `PlateFiberThermal`, `LayeredShellThermal`, `Parallel` (elastic frame and axial uniaxial components), `ElasticWarpingShear`, `ElasticPlateSection` (section tester), `ElasticMembraneSection`, `LayeredMembraneSection`, `ReinforcedConcreteLayeredMembraneSection`, `DoublePlateFiber`, `Bidirectional`, `Elliptical2`, `Iso2spring`, `Uniaxial`/`Generic1D`, aggregator, elastic membrane-plate, layered shell, plate fiber |
| Uniaxial materials | `Elastic` (including `eta` and `Eneg`), `ElasticPP`, `ElasticPPGap`, `ElasticBilin` (also `ElasticBilinear`), `ElasticMultiLinear`, `MultiLinear`, `ENT`, `Steel01`, `Steel01Thermal`, `Steel02Thermal`, `SteelECThermal`, `StainlessECThermal`, `Steel02`, `Steel2`, `Steel02Fatigue`, `Steel03`, `Steel4`, `SteelMP`, `SteelMPF`, `SteelBRB`, `SteelFractureDI`, `Dodd_Restrepo`, `DoddRestr`, `SteelDRC`, `SteelZ01`, `TendonL01`, `UVCuniaxial`, `ReinforcingSteel`, `Concrete01`, `Concrete01WithSITC`, `Concrete02`, `Concrete02Thermal`, `Concrete02IS`, `ConcreteECThermal`, `ConcreteZ01`, `ConcreteL01`, `ECC01`, `FRCC`, `SmoothPSConcrete`, `Concrete04`, `Concrete06`, `Concrete07`, `ConfinedConcrete01`, `ConcreteCM`, `ConcreteD`, `ConcreteZBH_original`, `ConcreteZBH_fitted`, `ConcreteZBH_smoothed`, `TDConcrete`, `TDConcreteEXP`, `TDConcreteNL`, `TDConcreteMC10`, `TDConcreteMC10NL`, `ConcretewBeta`, `Hysteretic`, `HystereticSM`, `HystereticSmooth`, `HystereticAsym`, `Pinching4`, `Bilin`, `Bilin02`, `IMKBilin`, `IMKPinching`, `IMKPeakOriented`, `ModIMKPeakOriented`, `ModIMKPinching`, `BarSlip`, `Bond_SP01`, `Cast`, `SPSW02`, `SAWS`, `KikuchiAikenHDR`, `KikuchiAikenLRB`, `BoucWen`, `BoucWenOriginal`, `BoucWenInfill`, `BWBN`, `DegradingPinchedBW`, `Trilinwp`, `Trilinwp2`, `AxialSp`, `AxialSpHD`, `Backbone`, `UniaxialJ2Plasticity`, `HystereticPoly`, `SelfCentering`, `SMA`, `ASD_SMA_3K`, `ResilienceLow`, `ResilienceMaterialHR`, `Ratchet`, `Hardening`, `Hardening02`, SNAP `Bilinear`, `Clough`, `CloughHenry`, `CloughDamage`, `Pinching`, `PinchingDamage`, `Viscous`, `ViscousDamper`, `BilinearOilDamper`, `Damper`, `CoulombDamper`, `Maxwell`, `Hertzdamp`, `GNG`, `HookGap`, `SimpleFractureMaterial`, `ImpactMaterial`, `JankowskiImpact`, `HyperbolicGapMaterial`, `ElasticPowerFunc`, `Elastic2`, `Cable`, `OriginCentered`, `FlagShape`, `ElasticThermal`, `PathIndependent`, `Multiplier`, `ViscoelasticGap`, `Parallel`, `Series`, `MinMax`, `Fatigue`, `TensionOnly`, `InitStrainMaterial`, `InitStressMaterial`, `DuctileFracture`, `Continuum` (elastic and J2 solids) |
| nD materials | `AcousticMedium`, `TruncatedDP`, `UVCplanestress`, `UVCmultiaxial`, `CapPlasticity`, `ConcreteMcftNonLinear5`, `ConcreteMcftNonLinear7`, `InitStrain`, `InitStress`, `Orthotropic`, `Parallel3D`, `Series3D`, `MinMax` (OpenSeesPy), `ElasticIsotropicThermal`, `PlateFiberMaterialThermal`, `PlateFromPlaneStressThermal`, `PlateRebarThermal`, `IncrementalElasticIsotropic3D`, `LinearElasticGGmax`, `Simplified3DJ2`, `PlaneStressSimplifiedJ2`, `J2BeamFiber`, `J2PlateFibre`, `SmearedSteelDoubleLayerT2DMaterial01`, `OrthotropicRotatingAngleConcreteT2DMaterial01`, `PlaneStressLayeredMaterial`, `PlaneStressRebarMaterial`, `ElasticIsotropic`, `ElasticOrthotropic`, `J2Plasticity`, `J2PlasticityThermal`, `DruckerPrager`, `DruckerPragerThermal`, `PlasticDamageConcrete`, `PlasticDamageConcretePlaneStress`, `ASDConcrete3D`, `ASDPlasticMaterial3D` (von Mises and Drucker–Prager solid materials), `ConcreteS`, `VonPapaDamage` (OpenSeesPy reference), `FSAM`, `ContactMaterial2D`, `ContactMaterial3D`, `InitialStateAnalysisWrapper`; wrappers `PlaneStrain`, `BeamFiber2dPS`, `PlaneStress`, `PlateFiber`, `PlateFromPlaneStress`, `PlateRebar`, `BeamFiber`, `BeamFiber2d` |
| Soil constitutive models | `PressureIndependMultiYield`, `PressureDependMultiYield`, `PressureDependMultiYield02`, `PressureDependMultiYield03`, `MultiYieldSurfaceClay`, `MultiaxialCyclicPlasticity`, `PM4Sand`, `PM4Silt`, `ManzariDafalias`, `ManzariDafaliasRO`, `SAniSandMS`, `stressDensity`, `BoundingCamClay`, `J2CyclicBoundingSurface`, `CycLiqCP`, `CycLiqCPSP`, `PressureDependentElastic3D`, `FluidSolidPorous` |
| Geometric transformations | `Linear`, `LinearInt`, `PDelta`, `Corotational` |
| Analyses | static and transient, linear and nonlinear; staged, including `setCreep`, `updateMaterialStage` and `setParameter`; modal eigen; Rayleigh and modal damping; uniform and multiple-support excitation |
| Integrators | `LoadControl`, `DisplacementControl`, `HSConstraint`, `ArcLength`, `ArcLength1`, `MinUnbalDispNorm`, `EQPath`, `Newmark` (D, V, A), `HHT`, `GeneralizedAlpha`, `TRBDF2` / `Bathe`, `BackwardEuler`, `Houbolt`, `WilsonTheta`, `Collocation`, `CentralDifference`, `CentralDifferenceAlternative`, `CentralDifferenceNoDamping`, `ExplicitDifference`, `NewmarkExplicit`, `HHTExplicit`, `KRAlphaExplicit`, `AlphaOS`, `AlphaOSGeneralized`, `AlphaOS_TP`, `AlphaOSGeneralized_TP` |
| Algorithms | `Linear`, `Newton`, `ModifiedNewton` (also `-initial`), `NewtonLineSearch` (InitialInterpolated, Bisection, Secant, RegulaFalsi), `Broyden`, `BFGS` (also `-initial`, `-count`, and `-secant` with LoadControl, DisplacementControl or transient integrators), `KrylovNewton`, `SecantNewton`, `RaphsonNewton`, `PeriodicNewton`, `ExpressNewton`, `NewtonHallM` |
| Convergence tests | `NormDispIncr`, `NormUnbalance`, `EnergyIncr`, `RelativeNormDispIncr`, `RelativeNormUnbalance`, `RelativeEnergyIncr`, `RelativeTotalNormDispIncr`, `FixedNumIter`, `NormDispAndUnbalance`, `NormDispOrUnbalance`, `MaxDispIncr` (JSON) |
| Linear systems | `BandGeneral`, `BandSPD`, `ProfileSPD`, `SuperLU`, `UmfPack`, `FullGeneral`, `SparseSYM`, `Diagonal` (single-update transient analyses) |
| Constraints | `Plain`, `Transformation`, `Lagrange`, `Penalty`; `equalDOF`, `rigidDiaphragm` |
| Numberers | `RCM`, `Plain` |
| Live Tcl recorders | Tcl `open` and `read` can publish and read committed recorder rows between `analyze` calls, including the successful steps of a partially failed call. |

`ASDPlasticMaterial3D` and its Tcl alias `ASDPlasticMaterial` support von Mises and Drucker–Prager yield surfaces and flow potentials with linear isotropic elasticity in 3D solid elements. The supported plastic hardening combines linear isotropic hardening with either tensor-linear or Armstrong–Frederick kinematic hardening. Integration supports Forward Euler or adaptive RK45 and optional one-step yield-surface correction. RK45 also supports the continuum and secant tangent selections.

The Tcl `model testUniaxial` builder and the Python `testUniaxialMaterial` command exercise a single material through prescribed strain histories. The Tcl `model sectionTest` builder can exercise elastic frame, warping, plate and membrane sections, as well as `Bidirectional` and `Elliptical2`. Use `sectionTest` to select a section, `strainSectionTest` to apply deformations, and `stressSectionTest`, `tangSectionTest`, or `responseSectionTest` to read its response.

The 38 section families recognized through Tcl include the file-based 2D `UCFiber` and `FiberInt` in 2D with `Hfiber` strips and in 3D with torsion. The pinned Tcl binary rejects `GenericND`, `Damage2p`, and `flBrick`, so the audit excludes those factories.

The OpenSees 3.8.0 Tcl interpreter does not register `TensionOnly` (OpenSeesPy does), so hand-derived strain histories verify it.

Three registered factories have release-specific limitations. OpenSees directs users of `ModIMKPeakOriented02` and `ModIMKPinching02` to the replacement materials `IMKPeakOriented` and `IMKPinching`. The `elastomericBearingUFRP` parser rejects its documented argument list and leaves ten coefficients uninitialized in the shorter form accepted by OpenSeesPy. The JSON audit records all three registrations and their exclusion reasons. The chart counts the families eligible for implementation. [Pinned bearing behavior](./docs/opensees-bugs.md)

The numerical suite includes 405 steps of biaxial loading and reversal for `TripleFrictionPendulumX` with constant friction. Five additional 96-step histories check pressure-dependent and velocity-dependent friction, half-space and finite-plate heat transfer, and coupled sliding. Interpreter queries, algorithms, integrators, and element response options are outside the four factory counts.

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
