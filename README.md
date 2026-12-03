# 🔥 Strut 🔥

**Nonlinear structural analysis, 35x faster than OpenSees.**

Strut is a finite element engine for static, transient and modal analysis of frames, walls, shells and soil, written in [Mojo](https://www.modular.com/mojo). It runs OpenSees Tcl scripts unchanged and is a drop-in replacement for OpenSeesPy. A 162,624-DOF tall building under earthquake loading takes 5 hours in OpenSees and 8.5 minutes in Strut.

<!-- Regenerate in Strut on eight threads. after editing the table below: uv run scripts/docs/plot_readme_benchmark.py -->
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

Strut is also a drop-in for OpenSeesPy

```sh
uv run python scripts/build_mojo_solver.py --python
```

Then change one import:

```diff
- import openseespy.opensees as ops
+ import strut.opensees as ops
```

Run with `uv run python your_model.py`, or `uv run --project /path/to/strut python your_model.py` from another directory. Unsupported commands raise `ops.OpenSeesError`. See the [Python parity harness](docs/harness.md#openseespy-drop-in-parity).

## Why Strut

- **Keep your OpenSees and OpenSeesPy files** Strut can read the input files of both natively.
- **Multithreaded without the hassle.** OpenSeesMP needs the script partitioned by hand and OpenSeesSP needs MPI. Strut threads the element loops efficiently and automatically.
- **Same answers.** At a tight tolerance the mega-tall building and both 3D frames match OpenSees to within 10 parts per million. See [how that is checked](./benchmark/README.md#do-the-large-models-match-opensees).

> [!NOTE]
> Strut is new and has not been used on a real design or research project. Validate it for your own use before relying on it.

## What it supports

Strut tracks released OpenSees, currently 3.8.0. It implements commands that work in that release and does not recreate legacy, withdrawn or restricted code that remains only in the OpenSees source tree. The audit found 465 registered factory families. The chart counts 462 eligible families using short command probes against Strut and OpenSees Tcl 3.8.0. It includes verified OpenSeesPy 3.8.0 factories where the Tcl factory is unavailable. Each family counts when Strut recognizes at least one accepted spelling. A family can have additional argument forms or solver paths still to implement. The numerical parity suite checks model responses and load histories. The denominator includes niche factories such as hybrid-simulation adapters, PFEM and fluid elements, and sensitivity variants.

<!-- Regenerate: uv run scripts/command_coverage.py --update-readme -->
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
